"""ABCMB engine checks for a profile run, at a combination's settings (configs/data). Writes nothing. GPU.

    python checks/check_engine.py --abcmb /path/to/ABCMB --combo spa_desi [--batch 2]

The cosmologies take YHe, Neff and T_nu_massless as inputs (bbn_type ""), as in a profile run with LINX,
and the jvp is along the 9 inputs a LINX run pushes the engine along (h, omega_b, omega_cdm, n_s, ln10As,
tau_reion, YHe, Neff, T_nu_massless). Reports, and checks:
  1. a second value call at new parameter values recompiles nothing that costs time (JAX's compile log,
     jax_log_compiles: < 5 s of compilation in all; small eager helpers like jit(_linspace) may recompile when
     JAX's in-memory cache evicts them, which costs milliseconds);
  2. the chi2 of one cosmology (nuisances at their defaults) hardly depends on the batch it is computed in:
     alone, among 4, among 8; spread < 0.02;
  3. the jvp's time and peak GPU memory for --batch cosmologies x 9 directions.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--abcmb", required=True, help="path to an ABCMB checkout")
parser.add_argument("--combo", default="spa_desi")
parser.add_argument("--batch", type=int, default=2, help="cosmologies in the jvp call")
parser.add_argument("--spectra-chunk", type=int, default=None, help="run_parallel_cosmologies_jvp spectra_chunk")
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

from baishu.likelihoods.batched import DOTS, row  # noqa: E402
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

failures = 0


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


class CompileLog(logging.Handler):
    """While attached to JAX's logger, with jax_log_compiles on: the names of the functions JAX compiles, and
    the seconds each XLA compilation took. Its other messages pass through to stderr."""
    PREFIXES = ("Compiling ", "Finished XLA compilation of ")

    def __init__(self):
        super().__init__()
        self.names = []
        self.seconds = 0.0

    def emit(self, record):
        message = record.getMessage()
        for prefix in self.PREFIXES:
            if message.startswith(prefix):
                words = message[len(prefix):].split()
                self.names.append(words[0])
                if prefix.startswith("Finished") and len(words) >= 3 and words[1] == "in":
                    self.seconds += float(words[2])     # "Finished XLA compilation of <name> in <t> sec"
                return
        if not message.startswith(("Finished ", "Persistent compilation cache", "Not writing persistent cache",
                                   "Writing ")) and record.levelno >= logging.WARNING:
            print(message, file=sys.stderr, flush=True)


def compiled_names(f):
    """Call f(); return its result, the names of the functions JAX compiled during it, and the seconds of XLA
    compilation."""
    log, jax_logger = CompileLog(), logging.getLogger("jax")
    jax_logger.addHandler(log)
    propagate, jax_logger.propagate = jax_logger.propagate, False
    jax.config.update("jax_log_compiles", True)
    try:
        result = jax.block_until_ready(f())
    finally:
        jax.config.update("jax_log_compiles", False)
        jax_logger.removeHandler(log)
        jax_logger.propagate = propagate
    return result, sorted(set(log.names)), log.seconds


def peak_gb():
    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("peak_bytes_in_use", float("nan")) / 1e9


print(f"ABCMB from {Path(abcmb.__file__).parent}; device {jax.devices()[0]}", flush=True)
combo, settings = combination(args.combo)
model = Model(user_species=(species.MassiveNeutrino,), **settings)
print(f"{args.combo}: {settings}; PE_solver {model.specs.get('PE_solver')}", flush=True)

base = dict(h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, ln10As=3.044, tau_reion=0.0544,
            YHe=0.2454, Neff=3.044, T_nu_massless=0.71636856)
FIXED = dict(TCMB0=2.34865418e-4, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06)
SIG = dict(h=0.006, omega_b=0.00015, omega_cdm=0.0013, n_s=0.0044, ln10As=0.014, tau_reion=0.0073,
           YHe=0.01, Neff=0.2, T_nu_massless=0.01)


def user(u):
    p = dict(FIXED) | {k: v for k, v in u.items() if k != "ln10As"}
    p["A_s"] = jnp.exp(u["ln10As"]) / 1e10
    return {k: jnp.asarray(v, float) for k, v in p.items()}


def cosmology(i):
    """the i-th test cosmology: base (i = 0) or base moved by a random half sigma in every input"""
    rng = np.random.default_rng(i)
    return {k: v + (0.0 if i == 0 else 0.5 * SIG[k] * rng.standard_normal()) for k, v in base.items()}


# 1. no recompilation at new values. The times are for information: for SPA the second call's own run time
#    (~130 s) is more than its compilation (~85 s), so a recompile can't be told from the times.
_, probe, probe_seconds = compiled_names(lambda: jax.jit(lambda x: x * 3.0 + 1.0)(jnp.arange(5.0)))
check(len(probe) > 0 and probe_seconds > 0, f"the compile log sees a new jitted function and its compile time: "
                                            f"{probe}, {probe_seconds:.3f} s")
t0 = time.perf_counter()
out = jax.block_until_ready(model.run_parallel_cosmologies([user(cosmology(i)) for i in range(4)]))
t1 = time.perf_counter() - t0
t0 = time.perf_counter()
out, recompiled, seconds = compiled_names(lambda: model.run_parallel_cosmologies([user(cosmology(i)) for i in range(4, 8)]))
t2 = time.perf_counter() - t0
check(seconds < 5.0, f"values, 4 cosmologies, second call (new values): {seconds:.2f} s of compilation, of "
                     f"{recompiled or 'nothing'} (first call {t1:.0f} s, second {t2:.0f} s; peak {peak_gb():.1f} GB)")

# 2. batch composition
chi2 = lambda o, b: float(combo.penalized_chi2(row(o, b)))
alone = chi2(model.run_parallel_cosmologies([user(cosmology(0))]), 0)
among4 = chi2(model.run_parallel_cosmologies([user(cosmology(i)) for i in range(4)]), 0)
among8 = chi2(model.run_parallel_cosmologies([user(cosmology(i)) for i in (5, 6, 0, 7, 1, 2, 3, 4)]), 2)
spread = max(alone, among4, among8) - min(alone, among4, among8)
check(spread < 0.02, f"chi2 of one cosmology alone {alone:.4f}, among 4 {among4:.4f}, among 8 {among8:.4f}: "
                     f"spread {spread:.2e}")

# 3. the jvp at production size: 9 directions
derived = lambda u: _to_float(model.add_derived_parameters(user(u)))
us = [{k: jnp.asarray(v, float) for k, v in cosmology(i).items()} for i in range(args.batch)]
full = [derived(u) for u in us]
params_dots = []
for k in base:
    dots = [jax.jvp(derived, (u,), ({q: jnp.zeros(()) for q in u} | {k: jnp.asarray(SIG[k])},))[1] for u in us]
    params_dots.append(jax.tree.map(lambda *xs: jnp.stack(xs), *dots))
for attempt in ("first (with compilation)", "second"):
    t0 = time.perf_counter()
    out = model.run_parallel_cosmologies_jvp(full, params_dots, spectra_chunk=args.spectra_chunk)
    jax.block_until_ready(out)
    print(f"jvp, {args.batch} cosmologies x {len(params_dots)} directions, {attempt}: "
          f"{time.perf_counter() - t0:.0f} s; peak {peak_gb():.1f} GB", flush=True)
tangents = [getattr(out, name) for name in DOTS if getattr(out, name) is not None]
check(all(np.all(np.isfinite(np.asarray(d))) for d in jax.tree.leaves(tangents)),
      "every tangent finite (Cls, Background, parameters)")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
