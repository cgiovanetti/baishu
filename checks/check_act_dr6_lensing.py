"""Check the ACT DR6 lensing likelihood against candl_data's reference values. Writes nothing.

    python checks/check_act_dr6_lensing.py --abcmb /path/to/ABCMB [--model]

candl_data ships a test spectrum and the expected log_like of the lens-and-CMB variant. --model also
runs it on a real Output from that ABCMB (use a GPU).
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

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from abcmb.utils.constants import kB  # noqa: E402

from baishu.likelihoods.cmb.ACT.ACT_DR6_lensing import ACT_DR6_lensing  # noqa: E402

TCMB0 = 2.34865418e-4   # ABCMB's default, in eV
TESTS = Path(CANDL_DATA) / "candl_data" / "tests"
failures = 0


class FakeOutput(eqx.Module):
    """The fields the likelihood reads from an ABCMB Output."""
    l: jax.Array
    ClTT: jax.Array
    ClTE: jax.Array
    ClEE: jax.Array
    ClBB: jax.Array
    Clpp: jax.Array
    params: dict


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


def output_from_test_spectrum(path):
    """Test spectra: ell, then D_ell in muK^2 for TT, TE, EE, BB, then PP (unused), then C_L^kk, from ell = 2."""
    spec = np.loadtxt(path)
    ell = spec[:, 0]
    T_uK = TCMB0 / float(kB) * 1e6
    cmb = lambda d: jnp.asarray(d * 2 * np.pi / (ell * (ell + 1)) / T_uK**2)
    clpp = jnp.asarray(4 * spec[:, 6] / (ell * (ell + 1)) ** 2)
    return FakeOutput(jnp.asarray(ell), cmb(spec[:, 1]), cmb(spec[:, 2]), cmb(spec[:, 3]), cmb(spec[:, 4]), clpp,
                      {"TCMB0": jnp.asarray(TCMB0)})


test = yaml.safe_load(open(TESTS / "ACT_DR6_Lens_and_CMB_test.yaml"))
out = output_from_test_spectrum(TESTS / test["test_spectrum"])
like = ACT_DR6_lensing()
print(f"reads {like.ell_max}")

# 1. Our chi2 is -2 x the reference log_like (no nuisances, no priors). candl itself, fed the test spectrum
#    directly, differs from the reference by 9.2e-7 relative (its own test harness allows 1e-3); our chi2
#    equals candl's exactly, so the tolerance is 1e-5.
value = float(like.unpenalized_chi2(out))
check(abs(value + 2 * test["test_logl"]) < 1e-5 * abs(test["test_logl"]),
      f"chi2 {value:.10f} vs -2 test_logl {-2 * test['test_logl']:.10f}")

# 2. Forward-mode tangents match finite differences, in every spectrum it reads.
for field in ("Clpp", "ClTT", "ClTE", "ClEE", "ClBB"):
    v = getattr(out, field) * (1.0 + 0.5 * jnp.sin(jnp.arange(out.Clpp.size) / 37.0))
    move = lambda eps: eqx.tree_at(lambda o: getattr(o, field), out, getattr(out, field) + eps * v)
    tangent = eqx.tree_at(lambda o: getattr(o, field), jax.tree.map(jnp.zeros_like, out), v)
    _, jvp = jax.jvp(lambda o: like.unpenalized_chi2(o), (out,), (tangent,))
    fd = (like.unpenalized_chi2(move(1e-5)) - like.unpenalized_chi2(move(-1e-5))) / 2e-5
    check(abs(float(jvp)) > 1e-8 and abs(float(jvp) / float(fd) - 1) < 1e-4,
          f"{field}: jvp {float(jvp):.6f}, finite difference {float(fd):.6f}")

# 3. Optional: a real Output from that ABCMB, and a gradient through it.
if args.model:
    from abcmb import species
    from abcmb.main import Model

    lmax = max(l for _, l in like.ell_max)
    model = Model(user_species=(species.MassiveNeutrino,), lensing=True, l_max=lmax, delta_l_max=500)
    params = {k: jnp.asarray(float(v)) for k, v in dict(
        h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, A_s=np.exp(3.044) / 1e10, tau_reion=0.0544,
        Neff=3.044, YHe=0.2454, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06).items()}
    value = float(like.unpenalized_chi2(model.run_one_cosmology(params)))
    check(np.isfinite(value), f"on the ABCMB Output (l_max {lmax}): {value:.4f}")
    _, slope = jax.jvp(lambda As: like.unpenalized_chi2(model.run_one_cosmology(params | {"A_s": As})), (params["A_s"],), (jnp.asarray(params["A_s"]),))
    check(np.isfinite(float(slope)) and float(slope) != 0.0, f"d chi2 / d ln A_s through ABCMB: {float(slope):.4f}")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
