"""Check likelihoods/batched.py against ABCMB's batched calls. Writes nothing.

    python checks/check_batched.py --abcmb /path/to/ABCMB

ABCMB's batched calls must return the Background (ABCMB main, PR #100 on). The likelihoods are Planck PR3 plik_lite, low-l TT and EE,
and lensing, with DESI DR2 BAO and the two BBN measurements. Yp_BBN and DH are passed in as parameters,
standing in for a separate LINX run. Two cosmologies; checks:
  1. a batched Output is refused, and row(out, b) gives the chi2 of a single run_one_cosmology;
  2. run_parallel_cosmologies_jvp's linearized rows give the same chi2 at zero steps;
  3. the gradient along omega_cdm, h, n_s and ln A_s (ABCMB handles A_s and n_s apart from the perturbations,
     PR #103) matches finite differences of batched runs, the one along DH
     the exact value, and the A_planck entries finite differences in A_planck; the Hessian is symmetric.
"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--abcmb", required=True, help="path to an ABCMB checkout")
parser.add_argument("--pe-solver", default=None, help="ABCMB PE_solver (default: ABCMB's)")
args = parser.parse_args()
sys.path.insert(0, args.abcmb)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

import abcmb  # noqa: E402
from abcmb import species  # noqa: E402
from abcmb.main import Model  # noqa: E402
from abcmb.utils.type_helpers import _to_float  # noqa: E402

from baishu.likelihoods.bao.DESI.DR2_BAO import DR2_BAO  # noqa: E402
from baishu.likelihoods.batched import chi2_grad_hessian, linearized_rows, row  # noqa: E402
from baishu.likelihoods.bbn.Cooke_DH import Cooke_DH  # noqa: E402
from baishu.likelihoods.bbn.LBT_Yp import LBT_Yp  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE_lite import highl_TTTEEE_lite  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lensing import lensing  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lowl_EE import lowl_EE  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lowl_TT import lowl_TT  # noqa: E402
from baishu.likelihoods.combination import LikelihoodCombination  # noqa: E402

failures = 0


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


print(f"ABCMB from {Path(abcmb.__file__).parent}", flush=True)
combo = LikelihoodCombination(highl_TTTEEE_lite(), lowl_TT(), lowl_EE(), lensing(), DR2_BAO(), Cooke_DH(), LBT_Yp())
model = Model(user_species=(species.MassiveNeutrino,), lensing=True, l_max=2508,
              **({} if args.pe_solver is None else {"PE_solver": args.pe_solver}))
print(f"PE_solver: {model.specs.get('PE_solver')}", flush=True)
nuisance = {"A_planck": 1.001}

base = dict(h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, A_s=np.exp(3.044) / 1e10, tau_reion=0.0544,
            TCMB0=2.34865418e-4, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06,
            Yp_BBN=0.2471, DH=2.55e-5)
params_list = [{k: jnp.asarray(float(v)) for k, v in base.items()},
               {k: jnp.asarray(float(v)) for k, v in (base | dict(h=0.68, omega_cdm=0.118, DH=2.50e-5)).items()}]
B = len(params_list)

# 1. Values: the batched Output is refused whole, and each row gives the single-cosmology chi2.
out = model.run_parallel_cosmologies(params_list)
try:
    combo.penalized_chi2(out, nuisance)
    check(False, "a batched Output is refused")
except ValueError as error:
    check("row(out, b)" in str(error), f"a batched Output is refused: {error}")
batched = np.array([float(combo.penalized_chi2(row(out, b), nuisance)) for b in range(B)])
single = np.array([float(combo.penalized_chi2(model.run_one_cosmology(p), nuisance)) for p in params_list])
check(np.abs(batched - single).max() < 1e-2,
      f"row(out, b) chi2 {np.round(batched, 4)} vs run_one_cosmology {np.round(single, 4)}: "
      f"max difference {np.abs(batched - single).max():.1e}")

# 2. The linearized rows, at zero steps. Directions: omega_cdm, h, n_s and A_s (input parameters, through
#    add_derived_parameters) and DH (passed through).
# about one sigma each; A_s's is 0.014 in ln(10^10 A_s)
FD_STEP = {"omega_cdm": 0.0013, "h": 0.006, "n_s": 0.0044, "A_s": 0.014 * base["A_s"]}
STEP = FD_STEP | {"DH": 3e-7}
n_dir = len(STEP)
derived = lambda p: _to_float(model.add_derived_parameters(p))
full_params = [derived(p) for p in params_list]
params_dots = []
for name, size in STEP.items():
    dots = [jax.jvp(derived, (p,), ({k: jnp.zeros_like(v) for k, v in p.items()} | {name: jnp.asarray(size)},))[1]
            for p in params_list]
    params_dots.append(jax.tree.map(lambda *xs: jnp.stack(xs), *dots))
jout = model.run_parallel_cosmologies_jvp(full_params, params_dots)
rows = linearized_rows(jout)
evaluate = chi2_grad_hessian(combo, free=("A_planck",))
results = [evaluate(rows[b], nuisance) for b in range(B)]
lin = np.array([float(r[0]) for r in results])
check(np.abs(lin - batched).max() < 1e-2,
      f"linearized rows at zero steps {np.round(lin, 4)} vs row(out, b) {np.round(batched, 4)}: "
      f"max difference {np.abs(lin - batched).max():.1e}")

# 3. Gradients and Hessians. Finite differences: +-0.2 steps, all in one batched call.
h = 0.2
shifted = [p | {name: p[name] + s * h * size} for name, size in FD_STEP.items() for p in params_list for s in (1, -1)]
outs = model.run_parallel_cosmologies(shifted)
chi2s = np.array([float(combo.penalized_chi2(row(outs, i), nuisance)) for i in range(len(shifted))]).reshape(len(FD_STEP), B, 2)
for j, name in enumerate(FD_STEP):
    for b in range(B):
        fd = (chi2s[j, b, 0] - chi2s[j, b, 1]) / (2 * h)
        g = float(results[b][1][j])
        # 2%, plus 0.02 for a gradient near zero (the values' noise, ~2e-4 in chi2, is ~5e-4 here)
        check(abs(g - fd) < 2e-2 * abs(fd) + 2e-2,
              f"cosmology {b}, d chi2 along {name}: jvp {g:.4f}, finite difference {fd:.4f} "
              f"(ratio {g / fd:.4f})")
for b in range(B):
    dh = float(full_params[b]["DH"])
    exact = 2 * (1e5 * dh - Cooke_DH.DH[0]) / Cooke_DH.DH[1] ** 2 * 1e5 * STEP["DH"]
    g = float(results[b][1][list(STEP).index("DH")])
    check(abs(g / exact - 1) < 1e-8, f"cosmology {b}, d chi2 along DH: {g:.6f}, exact {exact:.6f}")

    f = lambda a: float(combo.penalized_chi2(row(out, b), nuisance | {"A_planck": a}))
    a, da = nuisance["A_planck"], 1e-4
    fd1 = (f(a + da) - f(a - da)) / (2 * da)
    fd2 = (f(a + da) - 2 * f(a) + f(a - da)) / da**2
    g, H = float(results[b][1][n_dir]), np.asarray(results[b][2])     # A_planck: the first variable after the directions
    check(abs(g / fd1 - 1) < 1e-3 and abs(H[n_dir, n_dir] / fd2 - 1) < 1e-2,
          f"cosmology {b}, A_planck: gradient {g:.3f} (finite difference {fd1:.3f}), "
          f"curvature {H[n_dir, n_dir]:.1f} (finite difference {fd2:.1f})")
    check(np.allclose(H, H.T, rtol=1e-8, atol=1e-8 * np.abs(H).max()) and np.all(np.isfinite(H)),
          f"cosmology {b}, Hessian symmetric and finite; diagonal {np.round(np.diag(H), 3)}")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
