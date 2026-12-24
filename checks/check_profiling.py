"""Check baishu/nuisance.py (NuisanceProfiler) and configs/data on real ABCMB output. Writes nothing. Use a GPU.

    python checks/check_profiling.py --abcmb /path/to/ABCMB [--combos planck_desi spa_desi]

ABCMB must have the BAO outputs. For each combination (configs/data/<name>.yaml, on the ABCMB settings
it gives), at two cosmologies (YHe from the BBN table, standing in for LINX):
  1. the nuisance fits with and without vmap agree, and are below the chi2 at the defaults;
  2. a second fit, warm-started from the first, lowers chi2 by < 1e-2, SPA < 5e-2 (the first converged);
  gauss_newton gives the profiled chi2, also when it fits its own nuisances;
  3. the profiled gradient along omega_cdm and h equals central differences of the re-profiled chi2 (< 2%);
     the profiled curvature is printed next to the second differences, for information (it is Gauss-Newton).
"""
import argparse
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--abcmb", required=True, help="path to an ABCMB checkout")
parser.add_argument("--combos", nargs="+", default=["planck_desi", "spa_desi"])
parser.add_argument("--maxit", type=int, default=40, help="Levenberg-Marquardt iterations per nuisance fit")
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

from baishu.likelihoods.batched import row  # noqa: E402
import yaml  # noqa: E402

from baishu.input import merge  # noqa: E402
from baishu.likelihoods.combination import LikelihoodCombination  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "data"


def combination(name):
    """The likelihood combination and ABCMB settings of configs/data/<name>.yaml; <name>_desi adds desi.yaml."""
    info = {}
    for part in [name.removesuffix("_desi")] + ["desi"] * name.endswith("_desi"):
        info = merge(info, yaml.safe_load((CONFIGS / f"{part}.yaml").read_text()))
    combo = LikelihoodCombination.from_info(info["likelihood"])
    return combo, dict(info["theory"]["abcmb"], l_max=combo.l_max)
from baishu.nuisance import NuisanceProfiler as Profiler  # noqa: E402

failures = 0


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


print(f"ABCMB from {Path(abcmb.__file__).parent}", flush=True)
base = dict(h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, A_s=np.exp(3.044) / 1e10, tau_reion=0.0544,
            TCMB0=2.34865418e-4, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06)
params_list = [{k: jnp.asarray(float(v)) for k, v in base.items()},
               {k: jnp.asarray(float(v)) for k, v in (base | dict(h=0.68, omega_cdm=0.118)).items()}]
STEP = {"omega_cdm": 0.0013, "h": 0.006}      # about one Planck sigma
B = len(params_list)

# How closely two nuisance fits from different starts (vmap vs a loop, or a warm restart) agree. Tolerances set for the
# earlier 3000-step projected-gradient (SPG) fit: Planck's 21 nuisances fit to ~1e-4 in chi2, SPA's 25 (several weakly
# constrained by the data) stopped ~0.02 apart, moving the profiled gradient by up to ~5% of its largest component (seen:
# vmap vs loop 0.021 and 0.024, a warm restart 0.024, gradients 4.5%). The Levenberg-Marquardt fit (2026-12-21) converges
# to ~1e-11 (profiling.py), so these are loose upper bounds now. The gradients match differences of the re-profiled chi2
# to < 1% (step 3 below, which keeps its 2%).
FIT = {"planck": dict(chi2=1e-3, restart=1e-2, self_chi2=1e-2, grad=2e-2),
       "spa": dict(chi2=5e-2, restart=5e-2, self_chi2=5e-2, grad=5e-2)}

for name in args.combos:
    print(f"\n==== {name}", flush=True)
    combo, settings = combination(name)
    print(f"engine: {settings}", flush=True)
    model = Model(user_species=(species.MassiveNeutrino,), bbn_type="table", **settings)
    prof = Profiler(combo, maxit=args.maxit)
    tol = FIT["spa" if name.startswith("spa") else "planck"]
    print(f"{len(prof.names)} nuisances", flush=True)

    t0 = time.perf_counter()
    out = model.run_parallel_cosmologies(params_list)
    print(f"values, {B} cosmologies: {time.perf_counter() - t0:.0f} s (with compilation)", flush=True)

    # 1. vmap and loop agree, and the fit improves on the defaults
    t0 = time.perf_counter()
    chi2, nu = (np.asarray(a) for a in prof.values(out))
    t_vmap = time.perf_counter() - t0
    t0 = time.perf_counter()
    chi2_loop, nu_loop = Profiler(combo, maxit=args.maxit, vmap=False).values(out)
    t_loop = time.perf_counter() - t0
    at_default = np.array([float(combo.penalized_chi2(row(out, b))) for b in range(B)])
    check(np.abs(chi2 - chi2_loop).max() < tol["chi2"] and np.all(chi2 < at_default),
          f"nuisance fits: vmap {np.round(chi2, 4)} ({t_vmap:.0f} s with compilation), loop {np.round(chi2_loop, 4)} (difference {np.abs(chi2 - chi2_loop).max():.1e}) "
          f"({t_loop:.0f} s); at the defaults {np.round(at_default, 3)}")

    # 2. converged: a warm restart gains little
    chi2_again, nu_again = (np.asarray(a) for a in prof.values(out, nu))
    check(np.all(chi2 - chi2_again < tol["restart"]) and np.all(chi2_again <= chi2 + 1e-8),
          f"warm restart lowers chi2 by {np.round(chi2 - chi2_again, 5)}")
    on_bound = [prof.names[i] for i in np.flatnonzero((np.abs(nu[0] - prof.lo) < 1e-6 * prof.scale)
                                                       | (np.abs(prof.hi - nu[0]) < 1e-6 * prof.scale))]
    print(f"nuisances on a bound at cosmology 0: {on_bound}", flush=True)

    # 3. profiled gradient and curvature against differences of the re-profiled chi2
    derived = lambda p: _to_float(model.add_derived_parameters(p))
    full_params = [derived(p) for p in params_list]
    params_dots = []
    for key, size in STEP.items():
        dots = [jax.jvp(derived, (p,), ({k: jnp.zeros_like(v) for k, v in p.items()} | {key: jnp.asarray(size)},))[1]
                for p in params_list]
        params_dots.append(jax.tree.map(lambda *xs: jnp.stack(xs), *dots))
    t0 = time.perf_counter()
    jout = model.run_parallel_cosmologies_jvp(full_params, params_dots)
    print(f"jvp, {B} cosmologies x {len(STEP)} directions: {time.perf_counter() - t0:.0f} s (with compilation)", flush=True)
    c, G, H = (np.asarray(a) for a in prof.gauss_newton(jout, nu_again))
    check(np.abs(c - chi2_again).max() < 1e-2, f"gauss_newton chi2 {np.round(c, 4)} = profiled {np.round(chi2_again, 4)}")
    c_self, G_self, _ = (np.asarray(a) for a in prof.gauss_newton(jout))   # fits its own nuisances
    check(np.abs(c_self - chi2).max() < tol["self_chi2"]
          and np.all(np.abs(G_self - G) <= tol["grad"] * np.abs(G).max(axis=1, keepdims=True) + 1e-2),
          f"gauss_newton fitting its own nuisances: chi2 {np.round(c_self, 4)}, gradients {np.round(G_self, 3)} "
          f"(with values()' nuisances: {np.round(G, 3)})")

    d = 0.2
    shifted = [p | {key: p[key] + s * d * size} for key, size in STEP.items() for p in params_list for s in (1, -1)]
    outs = model.run_parallel_cosmologies(shifted)
    nu_start = np.concatenate([np.repeat(nu_again, 2, axis=0)] * len(STEP))
    chi2_s = np.asarray(prof.values(outs, nu_start)[0])
    chi2_s = chi2_s.reshape(len(STEP), B, 2)
    for j, key in enumerate(STEP):
        for b in range(B):
            fd = (chi2_s[j, b, 0] - chi2_s[j, b, 1]) / (2 * d)
            fd2 = (chi2_s[j, b, 0] - 2 * chi2_again[b] + chi2_s[j, b, 1]) / d**2
            check(abs(G[b, j] / fd - 1) < 2e-2,
                  f"cosmology {b}, profiled d chi2 along {key}: {G[b, j]:.4f}, re-profiled difference {fd:.4f} "
                  f"(ratio {G[b, j] / fd:.4f}); curvature {H[b, j, j]:.3f}, second difference {fd2:.3f}")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
