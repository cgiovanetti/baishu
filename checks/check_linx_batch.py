"""Check baishu/theory/linx.py (LINX batched ahead of ABCMB) against ABCMB's own bbn_type="linx". CPU.

    python checks/check_linx_batch.py --abcmb /path/to/ABCMB

At a few (omega_b, Delta_Neff_init, tau_n_fac, q0..q11), network key_recommended, one row with LINX's
nuisances moved:
  1. LinxBatch's outputs do not depend on how the batch is cut into chunks, or on whether the Jacobian is
     computed with them (< 1e-6 relative); YHe, Neff and T_nu_massless agree with ABCMB's bbn_type="linx"
     given the same nuisances, whose network is solved at LINX's default tolerance (< 1e-4); Yp_BBN is
     consistent with YHe, and Yp_BBN and D/H are in range;
  2. ABCMB with bbn_type="" and ABCMB's own LINX values as inputs gives exactly the derived parameters of
     bbn_type="linx" (N_nu_massless, omega_r, R_nu, omega_Lambda; < 1e-10 relative);
  3. LinxBatch's Jacobian equals central differences of its values in each of the 15 inputs (< 1e-3, plus the
     differences' noise where an output barely moves), and
     ABCMB's LINX's forward-mode Jacobian along omega_b and Delta_Neff_init (< 1e-2: default tolerance);
  4. the chain rule profile_1d.py uses (forward-mode through ABCMB with bbn_type="", a LINX Jacobian for its
     three inputs), with ABCMB's own LINX Jacobian, gives exactly the derivatives of the derived parameters
     along omega_b and Delta_Neff_init that forward-mode through bbn_type="linx" gives (< 1e-8 relative).
"""
import argparse
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--abcmb", required=True, help="path to an ABCMB checkout")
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
from abcmb.utils import constants as cnst  # noqa: E402
from abcmb.utils.type_helpers import _to_float  # noqa: E402

from baishu.theory.linx import LinxStage as LinxBatch  # noqa: E402

OUT = ("YHe", "Neff", "T_nu_massless", "Yp_BBN", "DH")

failures = 0


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


def rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(np.abs(np.asarray(b)), 1e-300)))


print(f"ABCMB from {Path(abcmb.__file__).parent}; devices {jax.devices()}", flush=True)
# (omega_b, Delta_Neff_init, tau_n_fac, q0..q11); the last row moves LINX's nuisances too
NUIS0 = [1.0] + [0.0] * 12
X = np.array([[0.02237, 0.0] + NUIS0, [0.0225, 0.0] + NUIS0, [0.0222, 0.5] + NUIS0,
              [0.0224, -0.5, 1.0003] + [0.3 * (-1) ** i for i in range(12)]])
NET = "key_recommended"
BASE = {"h": 0.6736, "omega_cdm": 0.12, "n_s": 0.9649, "A_s": 2.1e-9, "tau_reion": 0.0544, "TCMB0": 2.34865418e-4,
        "N_nu_massive": 1, "T_nu_massive": 0.71611, "m_nu_massive": 0.06}
DERIVED = ("YHe", "Neff", "T_nu_massless", "N_nu_massless", "omega_r", "R_nu", "omega_Lambda")

with_linx = Model(user_species=(species.MassiveNeutrino,), bbn_type="linx", linx_reaction_net=NET)
without = Model(user_species=(species.MassiveNeutrino,), bbn_type="")


def derived_linx(omega_b, dneff, nuis=NUIS0):
    p = {k: jnp.asarray(float(v)) for k, v in BASE.items()} | {"omega_b": omega_b, "Delta_Neff_init": dneff,
         "tau_n_fac": jnp.asarray(float(nuis[0])), "nuclear_rates_q": jnp.asarray(nuis[1:], float)}
    return _to_float(with_linx.add_derived_parameters(p))


def derived_injected(omega_b, bbn):
    p = {k: jnp.asarray(float(v)) for k, v in BASE.items()} | {"omega_b": omega_b}
    p |= {name: bbn[i] for i, name in enumerate(OUT[:3])}
    return _to_float(without.add_derived_parameters(p))


linx = LinxBatch(reaction_net=NET, chunk=4)
t0 = time.perf_counter()
y = linx.values(X)
print(f"values, {len(X)} rows: {time.perf_counter() - t0:.0f} s (with compilation)", flush=True)
t0 = time.perf_counter()
y_again, J = linx.values_and_jac(X)
print(f"values and Jacobian, {len(X)} rows: {time.perf_counter() - t0:.0f} s (with compilation)", flush=True)
print(f"{OUT}:\n", np.round(y, 8), flush=True)

# 1. the values, against ABCMB's LINX, and chunking
ref = np.array([[float(derived_linx(jnp.asarray(x[0]), jnp.asarray(x[1]), x[2:])[k]) for k in OUT[:3]]
                for x in X])
check(rel(y[:, :3], ref) < 1e-4, f"LinxBatch = ABCMB bbn_type='linx' ({NET}, LINX's nuisances passed on): largest "
                                 f"relative difference {rel(y[:, :3], ref):.1e}")
Yp_from_YHe = 1.0 / (1 + (1 / y[:, 0] - 1) * cnst.mHe / (4 * cnst.mH))
check(rel(y[:, 3], Yp_from_YHe) < 1e-12, f"Yp_BBN = 4 Y_He4, consistent with YHe: {rel(y[:, 3], Yp_from_YHe):.1e}")
check(np.all((y[:, 4] > 2.0e-5) & (y[:, 4] < 3.2e-5)) and np.all((y[:, 3] > 0.23) & (y[:, 3] < 0.26)),
      f"Yp_BBN {np.round(y[:, 3], 5)} and 1e5 D/H {np.round(1e5 * y[:, 4], 4)} in range")
check(rel(y_again, y) < 1e-6, f"values_and_jac's values = values(): {rel(y_again, y):.1e}")
y3 = LinxBatch(chunk=3).values(X)
check(rel(y3, y) < 1e-6, f"chunks of 3 (padded) = chunks of 4: {rel(y3, y):.1e}")

# 2. ABCMB with the three injected = ABCMB running LINX
for b, x in enumerate(X):
    a = derived_injected(jnp.asarray(x[0]), jnp.asarray(ref[b]))
    r = derived_linx(jnp.asarray(x[0]), jnp.asarray(x[1]), x[2:])
    worst = max(rel(a[k], r[k]) for k in DERIVED)
    check(worst < 1e-10, f"row {b}: derived parameters, ABCMB's LINX values injected vs bbn_type='linx': {worst:.1e}")

# 3. the Jacobian, against central differences
#    in every input. The network's values are noisy (rtol 1e-8; atol 1e-11 on a deuterium abundance ~2e-5), by
#    NOISE relative, per output, measured above as the spread between chunkings. LINX's nuisances move some outputs
#    very little (YHe by ~1e-6 per sigma of q0), so their steps are large (q 0.5 sigma, tau_n_fac 1e-3, where the
#    differences have converged to the jvp). An output is compared where it moves by more than 1e-5 of itself over
#    the step, to 1e-3 plus three times the differences' noise, 3 NOISE |y| / change.
NOISE = np.maximum((np.abs(y3 - y) / np.abs(y)).max(axis=0), 1e-8)
print(f"value noise per output, from the chunkings: {dict(zip(OUT, np.round(NOISE, 10).tolist()))}", flush=True)
for col, name in enumerate(linx.inputs):
    step = {"omega_b": 1e-4, "Delta_Neff_init": 0.05, "tau_n_fac": 1e-3}.get(name, 0.5)
    up, down = X.copy(), X.copy()
    up[:, col] += step
    down[:, col] -= step
    fd = (linx.values(up) - linx.values(down)) / (2 * step)
    change = np.abs(fd).max(axis=0) * step                       # per output, over the step
    moves = change > 1e-5 * np.abs(y).max(axis=0)
    err = (np.abs(J[:, :, col] - fd) / np.maximum(np.abs(fd).max(axis=0), 1e-300)).max(axis=0)
    tol = 1e-3 + 3 * NOISE * np.abs(y).max(axis=0) / np.maximum(change, 1e-300)
    check(np.isfinite(J[:, :, col]).all() and np.all(err[moves] < tol[moves]),
          f"d{tuple(str(o) for o in np.array(OUT)[moves])}/d {name}: Jacobian vs central differences "
          f"{np.round(err[moves], 5).tolist()} (allowed {np.round(tol[moves], 5).tolist()})")


def linx_outputs(omega_b, dneff):
    d = derived_linx(omega_b, dneff)
    return jnp.stack([d[k] for k in OUT[:3]])


# ABCMB's LINX Jacobian, by forward mode (its network at the default tolerance)
J_abcmb = {b: jnp.stack([jax.jvp(linx_outputs, (jnp.asarray(X[b, 0]), jnp.asarray(X[b, 1])),
                                 (jnp.asarray(float(c == 0)), jnp.asarray(float(c == 1))))[1] for c in range(2)], axis=1)
           for b in (0, 2)}
for b in (0, 2):
    err = float(np.max(np.abs(J[b][:3, :2] - J_abcmb[b]) / np.maximum(np.abs(np.asarray(J_abcmb[b])).max(axis=0), 1e-300)))
    check(err < 1e-2, f"row {b}: LinxBatch's Jacobian vs ABCMB's LINX forward mode {err:.1e} "
                      f"(dYHe/dDelta_Neff_init {J[b, 0, 1]:.6g} vs {float(J_abcmb[b][0, 1]):.6g})")

# 4. the chain rule, against forward-mode through ABCMB's LINX
for b in (0, 2):
    ob, dn = jnp.asarray(X[b, 0]), jnp.asarray(X[b, 1])
    primal, push = jax.linearize(derived_injected, ob, jnp.asarray(ref[b]))
    for col, name in enumerate(("omega_b", "Delta_Neff_init")):
        dx = jnp.zeros(2).at[col].set(1.0)
        ours = push(dx[0], J_abcmb[b] @ dx)
        theirs = jax.jvp(derived_linx, (ob, dn), (dx[0], dx[1]))[1]
        worst = max(float(abs(ours[k] - theirs[k]) / max(abs(float(theirs[k])), 1e-12 * abs(float(primal[k])), 1e-300))
                    for k in DERIVED if abs(float(theirs[k])) > 1e-10 * abs(float(primal[k])))
        check(worst < 1e-8, f"row {b}, along {name}: chain rule vs forward-mode through bbn_type='linx': {worst:.1e} "
                            f"(dYHe {float(ours['YHe']):.6g} vs {float(theirs['YHe']):.6g}, "
                            f"dN_nu_massless {float(ours['N_nu_massless']):.6g} vs {float(theirs['N_nu_massless']):.6g})")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
