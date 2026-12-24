"""Check the SPT-3G D1 likelihoods against the collaboration's own reference values. Writes nothing.

    python checks/check_spt3g_d1.py --abcmb /path/to/ABCMB [--model]

spt_candl_data ships a test spectrum and, for each likelihood, nuisance values and the expected
log_like (with candl's internal priors, tau's included). --model also runs the likelihoods on a real
Output from that ABCMB, which needs l_max >= 4095 (use a GPU).
"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--abcmb", required=True, help="path to an ABCMB checkout")
parser.add_argument("--model", action="store_true", help="also run the likelihoods on an ABCMB Output")
args = parser.parse_args()
sys.path.insert(0, args.abcmb)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root
from baishu.likelihoods.base import data_path  # noqa: E402

SPT = data_path("spt_candl_data")
sys.path.insert(0, SPT)   # from likelihoods/paths.yaml; the reference candl likelihood below imports its modules

import candl  # noqa: E402
import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from abcmb.utils.constants import kB  # noqa: E402

from baishu.likelihoods.cmb.SPT.SPT3G_D1 import FILE as D1_FILE, SPT3G_D1  # noqa: E402
from baishu.likelihoods.cmb.SPT.SPT3G_D1_lite import FILE as LITE_FILE, SPT3G_D1_lite  # noqa: E402
from baishu.likelihoods.combination import LikelihoodCombination  # noqa: E402

TCMB0 = 2.34865418e-4   # ABCMB's default, in eV
TAU_PRIOR = (0.051, 0.006)   # candl's internal tau prior, which our classes drop
TESTS = Path(SPT) / "spt_candl_data" / "tests"
failures = 0


class FakeOutput(eqx.Module):
    """The fields the likelihoods read from an ABCMB Output."""
    l: jax.Array
    ClTT: jax.Array
    ClTE: jax.Array
    ClEE: jax.Array
    params: dict


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


# The collaboration's test spectrum: ell, then D_ell in muK^2 for TT, TE, EE, ... from ell = 2.
spec = np.loadtxt(TESTS / "SPT3G_D1_TnE_test_spec.txt")
ell, Dl = spec[:, 0], {"TT": spec[:, 1], "TE": spec[:, 2], "EE": spec[:, 3]}
T_uK = TCMB0 / float(kB) * 1e6
to_cl = lambda d: jnp.asarray(d * 2 * np.pi / (ell * (ell + 1)) / T_uK**2)
out = FakeOutput(jnp.asarray(ell), to_cl(Dl["TT"]), to_cl(Dl["TE"]), to_cl(Dl["EE"]), {"TCMB0": jnp.asarray(TCMB0)})

likes = {}
# Whether the reference log_like includes candl's tau prior. It doesn't for multifreq (its candl value is then
# 0.125 lower, which candl's own run_test still passes at its relative tolerance of 1e-3) but does for lite.
for name, Like, file, test_file, ref_has_tau in (("multifreq", SPT3G_D1, D1_FILE, "SPT3G_D1_TnE_test.yaml", False),
                                                 ("lite", SPT3G_D1_lite, LITE_FILE, "SPT3G_D1_TnE_lite_test.yaml", True)):
    test = yaml.safe_load(open(TESTS / test_file))
    values = test["param_values"]

    # 1. candl, set up as the collaboration ships it (priors included), reproduces their reference.
    tau_term = ((values["tau"] - TAU_PRIOR[0]) / TAU_PRIOR[1]) ** 2
    reference = candl.Like(f"{SPT}/{file}")
    ref_logl = float(reference.log_like({"Dl": {k: jnp.asarray(v) for k, v in Dl.items()}} | values))
    expected_ref = test["test_logl"] - (0.0 if ref_has_tau else 0.5 * tau_term)
    check(abs(ref_logl - expected_ref) < 1e-5, f"{name}: candl gives {ref_logl:.6f}, reference {test['test_logl']} "
          f"({'with' if ref_has_tau else 'without'} the tau prior)")

    # 2. Our chi2 equals the reference, without candl's tau prior (which we drop on purpose).
    like = Like()
    likes[name] = like
    expected = -2.0 * test["test_logl"] - (tau_term if ref_has_tau else 0.0)
    ours = float(LikelihoodCombination(like).penalized_chi2(out, {k: v for k, v in values.items() if k != "tau"}))   # data + priors
    check(abs(ours - expected) < 1e-6 * abs(expected), f"{name}: chi2 {ours:.6f} vs reference without tau prior {expected:.6f}")

    # 3. Our explicit priors equal candl's internal ones, apart from tau.
    ours_prior = sum(((values[k] - m) / s) ** 2 for k, (m, s) in like.nuisance_prior.items())
    candl_prior = 2.0 * float(reference.prior_logl(values)) - tau_term
    check(abs(ours_prior - candl_prior) < 1e-9 * max(1.0, abs(candl_prior)),
          f"{name}: our priors {ours_prior:.8f} vs candl's without tau {candl_prior:.8f}")

    # 4. Forward-mode tangents match finite differences, in each spectrum and in one nuisance.
    for field in ("ClTT", "ClTE", "ClEE"):
        v = getattr(out, field) * (1.0 + 0.5 * jnp.sin(jnp.arange(out.ClTT.size) / 37.0))
        move = lambda eps: eqx.tree_at(lambda o: getattr(o, field), out, getattr(out, field) + eps * v)
        tangent = eqx.tree_at(lambda o: getattr(o, field), jax.tree.map(jnp.zeros_like, out), v)
        _, jvp = jax.jvp(lambda o: like.unpenalized_chi2(o), (out,), (tangent,))
        fd = (like.unpenalized_chi2(move(1e-5)) - like.unpenalized_chi2(move(-1e-5))) / 2e-5
        check(abs(float(jvp)) > 1e-6 and abs(float(jvp) / float(fd) - 1) < 1e-4,
              f"{name} {field}: jvp {float(jvp):.4f}, finite difference {float(fd):.4f}")
    key = "TT_CIB_220x220" if name == "multifreq" else "Ecal"
    x0, h = like.nuisance_default[key], 1e-4 * max(1.0, abs(like.nuisance_default[key]))
    f = lambda x: like.unpenalized_chi2(out, {key: x})
    _, jvp = jax.jvp(f, (jnp.asarray(x0),), (jnp.asarray(1.0),))
    fd = (f(x0 + h) - f(x0 - h)) / (2 * h)
    check(abs(float(jvp) / float(fd) - 1) < 1e-4, f"{name} d chi2 / d {key}: jvp {float(jvp):.4f}, finite difference {float(fd):.4f}")

# 5. Optional: a real Output from that ABCMB, including a gradient through it.
if args.model:
    from abcmb import species
    from abcmb.main import Model

    model = Model(user_species=(species.MassiveNeutrino,), lensing=True, l_max=4095, delta_l_max=500)
    params = {k: jnp.asarray(float(v)) for k, v in dict(
        h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, A_s=np.exp(3.044) / 1e10, tau_reion=0.0544,
        Neff=3.044, YHe=0.2454, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06).items()}
    real = model.run_one_cosmology(params)
    for name, like in likes.items():
        value = float(like.unpenalized_chi2(real))
        check(np.isfinite(value), f"{name} on the ABCMB Output: {value:.3f}")
    total = lambda p: likes["multifreq"].unpenalized_chi2(model.run_one_cosmology(p))
    _, slope = jax.jvp(lambda ob: total(params | {"omega_b": ob}), (params["omega_b"],), (jnp.asarray(1.0),))
    check(np.isfinite(float(slope)) and float(slope) != 0.0, f"multifreq d chi2 / d omega_b through ABCMB: {float(slope):.2f}")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
