"""Check the BBN likelihoods, Cooke_DH and LBT_Yp. Writes nothing.

    python checks/check_bbn.py --abcmb /path/to/ABCMB [--model]

They read out.params["DH"] and out.params["Yp_BBN"], which come from a separate (batched) LINX run and
are passed in to ABCMB as parameters. With --model, they go through a real ABCMB run, which should
hand them back unchanged in out.params, tangents included; a CPU node is enough.
"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--abcmb", required=True, help="path to an ABCMB checkout")
parser.add_argument("--model", action="store_true", help="also pass them through a real ABCMB run")
args = parser.parse_args()
sys.path.insert(0, args.abcmb)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from baishu.likelihoods.bbn.Cooke_DH import Cooke_DH  # noqa: E402
from baishu.likelihoods.bbn.LBT_Yp import LBT_Yp  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE_lite import highl_TTTEEE_lite  # noqa: E402
from baishu.likelihoods.combination import LikelihoodCombination  # noqa: E402

failures = 0


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


class FakeOutput(eqx.Module):
    params: dict


dh, yp = Cooke_DH(), LBT_Yp()
combo = LikelihoodCombination(dh, yp)

# 1. The data, and the LINX nuisances as in ABCMB-k's config (lcdm_dneff_linx_bbnlike_plikfull.py): tau_n_fac's
#    sigma, N(0, 1) on each of the 12 rate shifts, bounds at +-5 sigma (ABCMB-k's optimizer box). Both
#    likelihoods declare the same 13, so the combination has 13 priors, not 26.
names = ["tau_n_fac"] + [f"q{i}" for i in range(12)]
check(dh.DH == (2.527, 0.030) and yp.Yp == (0.2458, 0.0013), f"data: 1e5 D/H {dh.DH} (Cooke), Yp {yp.Yp} (LBT)")
check(dh.nuisance_default == yp.nuisance_default and dh.nuisance_prior == yp.nuisance_prior
      and dh.nuisance_bounds == yp.nuisance_bounds, "both declare the same nuisances")
check(list(combo.nuisance_default) == names and list(combo.nuisance_prior) == names,
      f"combined: 13 nuisances, each with one prior: {list(combo.nuisance_prior)}")
check(combo.nuisance_prior["tau_n_fac"] == (1.0, 0.000682)
      and all(combo.nuisance_prior[f"q{i}"] == (0.0, 1.0) for i in range(12)), "priors N(1, 0.000682) and N(0, 1)")
check(all(abs(lo - (m - 5 * s)) < 1e-5 and abs(hi - (m + 5 * s)) < 1e-5
          for (m, s), (lo, hi) in zip(combo.nuisance_prior.values(), combo.nuisance_bounds.values())), "bounds at +-5 sigma")

# 2. Each chi2 is its Gaussian term, with D/H read as the plain ratio and compared in units of 1e-5.
Yp, DH = 0.2470, 2.45e-5
out = FakeOutput({"Yp_BBN": jnp.asarray(Yp), "DH": jnp.asarray(DH)})
term_dh, term_yp = ((2.45 - 2.527) / 0.030) ** 2, ((Yp - 0.2458) / 0.0013) ** 2
check(abs(float(dh.unpenalized_chi2(out)) - term_dh) < 1e-10, f"Cooke_DH chi2 {float(dh.unpenalized_chi2(out)):.10f} vs by hand {term_dh:.10f}")
check(abs(float(yp.unpenalized_chi2(out)) - term_yp) < 1e-10, f"LBT_Yp chi2 {float(yp.unpenalized_chi2(out)):.10f} vs by hand {term_yp:.10f}")

# 3. Together, with the nuisances, LikelihoodCombination gives ABCMB-k's _bbn_chi2 with LBT's Y_p: both data
#    terms plus ((theta - ref) / sigma)^2 for each nuisance once, here at ABCMB-k's joint best fit for the
#    nuisances. (ABCMB-k centres these priors on its config's warm start; here on the reference values 1 and 0.)
kfit = {"tau_n_fac": 0.99999, "q0": -0.018861, "q1": -0.67931, "q2": -0.72647, "q3": -0.52094, "q4": -0.0095582,
        "q5": -0.00017559, "q6": -1.5935e-05, "q7": 0.032914, "q8": -0.01188, "q9": 5.0377e-06, "q10": -6.2813e-06,
        "q11": -9.457e-10}
theirs = term_dh + term_yp + ((kfit["tau_n_fac"] - 1) / 0.000682) ** 2 + sum(kfit[f"q{i}"] ** 2 for i in range(12))
ours = float(combo.penalized_chi2(out, kfit))
check(abs(ours - theirs) < 1e-10, f"both, nuisances at ABCMB-k's best fit: {ours:.10f} vs ABCMB-k's formula {theirs:.10f}")

# 4. Forward-mode tangents in Yp_BBN and DH: analytic and finite differences.
for like, key, x, slope in ((yp, "Yp_BBN", Yp, 2 * (Yp - 0.2458) / 0.0013 ** 2),
                            (dh, "DH", DH, 2 * (1e5 * DH - 2.527) / 0.030 ** 2 * 1e5)):
    f = lambda t: like.unpenalized_chi2(FakeOutput(out.params | {key: t}))
    _, jvp = jax.jvp(f, (jnp.asarray(x),), (jnp.asarray(1.0),))
    h = 1e-6 * x
    fd = (f(x + h) - f(x - h)) / (2 * h)
    check(abs(float(jvp) / slope - 1) < 1e-12 and abs(float(fd) / slope - 1) < 1e-6,
          f"d chi2 / d {key}: jvp {float(jvp):.6e}, analytic {slope:.6e}, finite difference {float(fd):.6e}")

# 5. An Output without the BBN values raises, rather than failing with a bare KeyError.
for like, key in ((dh, "DH"), (yp, "Yp_BBN")):
    try:
        like.unpenalized_chi2(FakeOutput({k: v for k, v in out.params.items() if k != key}))
        check(False, f"{type(like).__name__} without {key} raises")
    except AssertionError as error:
        check(True, f"{type(like).__name__} without {key} raises: {error}")

# 6. Alongside a Planck likelihood: no shared nuisances, so the priors simply add.
planck = highl_TTTEEE_lite()
both = LikelihoodCombination(planck, dh, yp)
check(list(both.nuisance_prior) == ["A_planck"] + names, f"with plik_lite: {len(both.nuisance_prior)} priors")

# 7. Optional: Yp_BBN and DH, given as ABCMB parameters, come back unchanged in out.params, tangents too.
if args.model:
    from abcmb import species
    from abcmb.main import Model

    model = Model(user_species=(species.MassiveNeutrino,), lensing=False)
    bbn = {"Yp_BBN": jnp.asarray(0.2471), "DH": jnp.asarray(2.55e-5)}   # as a LINX run would give them
    params = {k: jnp.asarray(float(v)) for k, v in dict(
        h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, A_s=np.exp(3.044) / 1e10, tau_reion=0.0544,
        TCMB0=2.34865418e-4, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06).items()} | bbn
    real = model.run_one_cosmology(params)
    value, expected = float(combo.penalized_chi2(real)), float(combo.penalized_chi2(FakeOutput(bbn)))
    check(all(float(real.params[k]) == float(v) for k, v in bbn.items()) and value == expected,
          f"ABCMB hands back Yp_BBN and DH unchanged: chi2 {value:.4f} (directly: {expected:.4f})")
    f = lambda dh: combo.penalized_chi2(model.run_one_cosmology(params | {"DH": dh}))
    _, slope = jax.jvp(f, (bbn["DH"],), (jnp.asarray(1e-7),))
    exact = 2 * (1e5 * float(bbn["DH"]) - Cooke_DH.DH[0]) / Cooke_DH.DH[1] ** 2 * 1e-2
    check(abs(float(slope) / exact - 1) < 1e-10, f"d chi2 along DH through ABCMB {float(slope):.6f}, exact {exact:.6f}")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
