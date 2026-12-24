"""Check the ACT DR6 CMB-only likelihood against candl_data's reference value. Writes nothing.

    python checks/check_act_dr6.py --abcmb /path/to/ABCMB [--model]

candl_data ships a test spectrum, nuisance values and the expected data-only chi2. --model also runs
the likelihood on a real Output from that ABCMB, which has to reach ell_needed (use a GPU).
"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--abcmb", required=True, help="path to an ABCMB checkout")
parser.add_argument("--model", action="store_true", help="also run the likelihood on an ABCMB Output")
args = parser.parse_args()
sys.path.insert(0, args.abcmb)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root
from baishu.likelihoods.base import data_path  # noqa: E402

CANDL_DATA = data_path("candl_data")   # from likelihoods/paths.yaml

import candl  # noqa: E402
import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from abcmb.utils.constants import kB  # noqa: E402

from baishu.likelihoods.cmb.ACT.ACT_DR6_lite import FILE, ACT_DR6_lite  # noqa: E402
from baishu.likelihoods.combination import LikelihoodCombination  # noqa: E402

TCMB0 = 2.34865418e-4   # ABCMB's default, in eV
TESTS = Path(CANDL_DATA) / "candl_data" / "tests"
failures = 0


class FakeOutput(eqx.Module):
    """The fields the likelihood reads from an ABCMB Output."""
    l: jax.Array
    ClTT: jax.Array
    ClTE: jax.Array
    ClEE: jax.Array
    params: dict


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


# The reference test spectrum: ell, then D_ell in muK^2 for TT, TE, EE, ... from ell = 2.
spec = np.loadtxt(TESTS / "ACT_DR6_TTTEEE_test_spec.txt")
ell, Dl = spec[:, 0], {"TT": spec[:, 1], "TE": spec[:, 2], "EE": spec[:, 3]}
T_uK = TCMB0 / float(kB) * 1e6
to_cl = lambda d: jnp.asarray(d * 2 * np.pi / (ell * (ell + 1)) / T_uK**2)
out = FakeOutput(jnp.asarray(ell), to_cl(Dl["TT"]), to_cl(Dl["TE"]), to_cl(Dl["EE"]), {"TCMB0": jnp.asarray(TCMB0)})
test = yaml.safe_load(open(TESTS / "ACT_DR6_TTTEEE_test.yaml"))
values = test["param_values"]

like = ACT_DR6_lite()
print(f"candl theory grid ell = 2..{like.like.ell_max}; windows have weight up to ell_needed = {like.ell_needed}")

# 1. candl as shipped reproduces the reference data-only chi2, and so does our class (data only). With
#    LikelihoodCombination, the A_act prior is added on top.
reference = candl.Like(f"{CANDL_DATA}/{FILE}")
ref = float(reference.chi_square({"Dl": {k: jnp.asarray(v) for k, v in Dl.items()}} | values))
check(abs(ref - test["test_chisq"]) < 1e-6 * test["test_chisq"], f"candl chi_square {ref:.6f} vs reference {test['test_chisq']:.6f}")
prior = ((values["A_act"] - 1.0) / 0.003) ** 2
ours = float(like.unpenalized_chi2(out, values))
check(abs(ours - test["test_chisq"]) < 1e-6 * test["test_chisq"], f"our chi2 {ours:.6f} vs reference {test['test_chisq']:.6f}")
with_prior = float(LikelihoodCombination(like).penalized_chi2(out, values))
check(abs(with_prior - ours - prior) < 1e-9, f"with the A_act prior: {with_prior:.6f} = {ours:.6f} + {prior:.6f}")

# 2. Zero-padding above ell_needed is exact; an Output that stops short raises.
n = like.ell_needed - 1
short = FakeOutput(out.l[:n], out.ClTT[:n], out.ClTE[:n], out.ClEE[:n], out.params)
check(abs(float(like.unpenalized_chi2(short, values)) - ours) < 1e-9 * ours,
      f"an Output ending at ell_needed gives the same chi2 ({float(like.unpenalized_chi2(short, values)):.6f})")
try:
    like.unpenalized_chi2(FakeOutput(out.l[:n - 1], out.ClTT[:n - 1], out.ClTE[:n - 1], out.ClEE[:n - 1], out.params))
    check(False, "an Output that stops short raises")
except ValueError as error:
    check(True, f"an Output that stops short raises: {error}")

# 3. Forward-mode tangents match finite differences, in each spectrum and in both nuisances.
for field in ("ClTT", "ClTE", "ClEE"):
    v = getattr(out, field) * (1.0 + 0.5 * jnp.sin(jnp.arange(out.ClTT.size) / 37.0))
    move = lambda eps: eqx.tree_at(lambda o: getattr(o, field), out, getattr(out, field) + eps * v)
    tangent = eqx.tree_at(lambda o: getattr(o, field), jax.tree.map(jnp.zeros_like, out), v)
    _, jvp = jax.jvp(lambda o: like.unpenalized_chi2(o, values), (out,), (tangent,))
    fd = (like.unpenalized_chi2(move(1e-5), values) - like.unpenalized_chi2(move(-1e-5), values)) / 2e-5
    check(abs(float(jvp)) > 1e-6 and abs(float(jvp) / float(fd) - 1) < 1e-4,
          f"{field}: jvp {float(jvp):.4f}, finite difference {float(fd):.4f}")
for key in ("A_act", "P_act"):
    f = lambda x: like.unpenalized_chi2(out, values | {key: x})
    _, jvp = jax.jvp(f, (jnp.asarray(values[key]),), (jnp.asarray(1.0),))
    fd = (f(values[key] + 1e-6) - f(values[key] - 1e-6)) / 2e-6
    check(abs(float(jvp) / float(fd) - 1) < 1e-4, f"d chi2 / d {key}: jvp {float(jvp):.3f}, finite difference {float(fd):.3f}")

# 4. Optional: a real Output from that ABCMB, reaching ell_needed, and a gradient through it.
if args.model:
    from abcmb import species
    from abcmb.main import Model

    model = Model(user_species=(species.MassiveNeutrino,), lensing=True, l_max=like.ell_needed, delta_l_max=500)
    print(f"ABCMB l_max = {like.ell_needed}, Bessel tables: {model.specs['use_bessel_tables']}", flush=True)
    params = {k: jnp.asarray(float(v)) for k, v in dict(
        h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, A_s=np.exp(3.044) / 1e10, tau_reion=0.0544,
        Neff=3.044, YHe=0.2454, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06).items()}
    real = model.run_one_cosmology(params)
    value = float(like.unpenalized_chi2(real))
    check(np.isfinite(value), f"chi2 on the ABCMB Output: {value:.3f} (from {len(like.like._data_bandpowers)} band powers)")
    _, slope = jax.jvp(lambda ob: like.unpenalized_chi2(model.run_one_cosmology(params | {"omega_b": ob})), (params["omega_b"],), (jnp.asarray(1.0),))
    check(np.isfinite(float(slope)) and float(slope) != 0.0, f"d chi2 / d omega_b through ABCMB: {float(slope):.2f}")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
