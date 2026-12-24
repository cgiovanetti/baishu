"""Check LikelihoodCombination. Writes nothing.

    python checks/check_combination.py <lcdm_class.npz> --abcmb /path/to/ABCMB [--model]

The .npz holds CLASS spectra, as in checks/fixtures/lcdm_class.npz. The data folders
come from likelihoods/paths.yaml. With --model, a combination of P-ACT, Planck low-l and lensing, SPT-3G
and DESI runs on a real ABCMB Output (use a GPU).
"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("fixture")
parser.add_argument("--abcmb", required=True)
parser.add_argument("--model", action="store_true")
args = parser.parse_args()
sys.path.insert(0, args.abcmb)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE import highl_TTTEEE  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE_lite import highl_TTTEEE_lite  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lensing import lensing  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lowl_EE import lowl_EE  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lowl_TT import lowl_TT  # noqa: E402
from baishu.likelihoods.base import data_path  # noqa: E402
from baishu.likelihoods.cmb.P_ACT.P_ACT_TTTEEE_lite import P_ACT_TTTEEE_lite  # noqa: E402
from baishu.likelihoods.combination import LikelihoodCombination  # noqa: E402

TCMB0 = 2.34865418e-4
failures = 0


class FakeOutput(eqx.Module):
    """The fields the Planck likelihoods read from an ABCMB Output."""
    l: jax.Array
    ClTT: jax.Array
    ClTE: jax.Array
    ClEE: jax.Array
    Clpp: jax.Array
    params: dict


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


fixture = np.load(args.fixture)
out = FakeOutput(jnp.arange(2.0, 2 + fixture["TT"].size), *(jnp.asarray(fixture[s]) for s in ("TT", "TE", "EE", "pp")),
                 {"TCMB0": jnp.asarray(TCMB0)})
lite, full = highl_TTTEEE_lite(), highl_TTTEEE()
tt, ee, lens = lowl_TT(), lowl_EE(), lensing()

# 1. A_planck, declared by all four Planck likelihoods, is one nuisance with one prior.
planck = LikelihoodCombination(lite, tt, ee, lens)
check(planck.nuisance_default == {"A_planck": 1.0} and planck.nuisance_prior == {"A_planck": (1.0, 0.0025)},
      f"merged nuisances {planck.nuisance_default}, priors {planck.nuisance_prior}")
one_sigma = float(planck.prior_penalty({"A_planck": 1.0025}))
check(abs(one_sigma - 1.0) < 1e-12, f"A_planck at +1 sigma adds {one_sigma:.12f} to chi2 (once, not four times)")

# 2. chi2 is the sum of the data chi2s plus the priors once.
nuis = {"A_planck": 1.0025}
parts = sum(float(like.unpenalized_chi2(out, nuis)) for like in (lite, tt, ee, lens))
total = float(planck.penalized_chi2(out, nuis))
check(abs(total - parts - 1.0) < 1e-9, f"chi2 {total:.6f} = data {parts:.6f} + prior 1")

# 3. A low-l-only combination keeps the A_planck prior.
low = LikelihoodCombination(tt, ee)
check(abs(float(low.prior_penalty({"A_planck": 1.0025})) - 1.0) < 1e-12, "low-l alone still has the A_planck prior")

# 4. Each likelihood's own chi2 includes its priors; a combination counts a shared prior once.
for like in (lite, full, tt, ee, lens):
    alone = float(like.penalized_chi2(out, nuis)) - float(like.unpenalized_chi2(out, nuis))
    check(abs(alone - 1.0) < 1e-9, f"{type(like).__name__}.penalized_chi2 alone = data + the A_planck prior ({alone:.9f} at +1 sigma)")
pair = LikelihoodCombination(full, lens)
together = float(pair.penalized_chi2(out, nuis))
check(abs(together - float(full.unpenalized_chi2(out, nuis)) - float(lens.unpenalized_chi2(out, nuis)) - 1.0) < 1e-9,
      f"LikelihoodCombination(highl_TTTEEE, lensing).penalized_chi2 {together:.6f} = both data + the A_planck prior once")
check(abs(float(full.penalized_chi2(out, nuis)) + float(lens.penalized_chi2(out, nuis)) - together - 1.0) < 1e-9,
      "while highl_TTTEEE.penalized_chi2 + lensing.penalized_chi2 would count it twice")
check(abs(float(LikelihoodCombination(full).penalized_chi2(out, nuis)) - float(full.penalized_chi2(out, nuis))) < 1e-9,
      "LikelihoodCombination of one likelihood = that likelihood's penalized_chi2")

# 5. Full plik's priors: 13 Gaussian, A_planck still once with the others, all centred on the defaults. The
#    joint SZ prior is in full plik's own chi2, so it is not among them.
fullc = LikelihoodCombination(full, tt, ee, lens)
check(len(fullc.nuisance_prior) == 13, f"full plik: {len(fullc.nuisance_prior)} Gaussian priors")
check(float(fullc.prior_penalty()) == 0.0, f"priors at the defaults: {float(fullc.prior_penalty())}")


# 6. Conflicting definitions of one nuisance raise; identical ones merge.
class Stub:
    def __init__(self, default, prior, bounds):
        self.nuisance_default, self.nuisance_prior, self.nuisance_bounds = default, prior, bounds

    def unpenalized_chi2(self, out, nuisance={}):
        return 0.0


for label, a, b in (("prior", Stub({"x": 1.0}, {"x": (1.0, 0.1)}, {}), Stub({"x": 1.0}, {"x": (1.0, 0.2)}, {})),
                    ("default", Stub({"x": 1.0}, {}, {}), Stub({"x": 2.0}, {}, {})),
                    ("bounds", Stub({}, {}, {"x": (0, 1)}), Stub({}, {}, {"x": (0, 2)}))):
    try:
        LikelihoodCombination(a, b)
        check(False, f"a conflicting {label} raises")
    except ValueError as error:
        check(True, f"a conflicting {label} raises: {error}")
as_list = LikelihoodCombination(Stub({"x": 1.0}, {"x": [1.0, 0.1]}, {"x": [0, 2]}), Stub({"x": 1.0}, {"x": (1.0, 0.1)}, {"x": (0, 2)}))
check(as_list.nuisance_prior == {"x": (1.0, 0.1)} and as_list.nuisance_bounds == {"x": (0, 2)},
      "a prior and bounds given as a list (from YAML) and as a tuple are the same declaration")

# 7. Forward-mode tangents through the combination: in a spectrum, and in the shared A_planck.
v = out.ClTT * (1.0 + 0.5 * jnp.sin(jnp.arange(out.ClTT.size) / 37.0))
move = lambda eps: eqx.tree_at(lambda o: o.ClTT, out, out.ClTT + eps * v)
_, jvp = jax.jvp(lambda o: planck.penalized_chi2(o), (out,), (eqx.tree_at(lambda o: o.ClTT, jax.tree.map(jnp.zeros_like, out), v),))
fd = (planck.penalized_chi2(move(1e-5)) - planck.penalized_chi2(move(-1e-5))) / 2e-5
check(abs(float(jvp) / float(fd) - 1) < 1e-4, f"d chi2 along ClTT: jvp {float(jvp):.4f}, finite difference {float(fd):.4f}")
f = lambda a: planck.penalized_chi2(out, {"A_planck": a})
_, jvp = jax.jvp(f, (jnp.asarray(1.001),), (jnp.asarray(1.0),))
fd = (f(1.001 + 1e-6) - f(1.001 - 1e-6)) / 2e-6
check(abs(float(jvp) / float(fd) - 1) < 1e-4, f"d chi2 / d A_planck: jvp {float(jvp):.3f}, finite difference {float(fd):.3f}")

# 8. An unset data path raises, pointing at paths.yaml.
try:
    data_path("no_such_folder")
    check(False, "an unset data path raises")
except FileNotFoundError as error:
    check("paths.yaml" in str(error), f"an unset data path raises: {error}")

# 9. Optional: P-ACT + Planck low-l and lensing + SPT-3G + DESI on one real ABCMB Output. P-ACT, not
#    plik_lite and ACT-lite separately, which overlap on the sky.
if args.model:
    from abcmb import species
    from abcmb.main import Model

    from baishu.likelihoods.bao.DESI.DR2_BAO import DR2_BAO
    from baishu.likelihoods.cmb.SPT.SPT3G_D1 import SPT3G_D1

    pact, spt, desi = P_ACT_TTTEEE_lite(), SPT3G_D1(), DR2_BAO()
    everything = LikelihoodCombination(pact, tt, ee, lens, spt, desi)
    print(f"{len(everything.nuisance_default)} nuisances, {len(everything.nuisance_prior)} Gaussian priors", flush=True)
    model = Model(user_species=(species.MassiveNeutrino,), lensing=True, l_max=pact.act_ell_needed, delta_l_max=500)
    params = {k: jnp.asarray(float(v)) for k, v in dict(
        h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, A_s=np.exp(3.044) / 1e10, tau_reion=0.0544,
        Neff=3.044, YHe=0.2454, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06).items()}
    real = model.run_one_cosmology(params)
    terms = {type(like).__module__.split(".")[-1] + "." + type(like).__name__: float(like.unpenalized_chi2(real))
             for like in everything.likelihoods}
    print("     " + ", ".join(f"{k} {v:.2f}" for k, v in terms.items()), flush=True)
    total = float(everything.penalized_chi2(real))
    prior = float(everything.prior_penalty())
    check(abs(total - sum(terms.values()) - prior) < 1e-6 * total, f"total {total:.4f} = data {sum(terms.values()):.4f} + priors {prior:.4f}")
    _, slope = jax.jvp(lambda ob: everything.penalized_chi2(model.run_one_cosmology(params | {"omega_b": ob})), (params["omega_b"],), (jnp.asarray(1.0),))
    check(np.isfinite(float(slope)) and float(slope) != 0.0, f"d chi2 / d omega_b through ABCMB: {float(slope):.2f}")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
