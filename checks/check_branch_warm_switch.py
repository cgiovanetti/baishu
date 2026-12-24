"""Check the branch seeding of 4nersc/profile_prod.py where the warm rows change basin along the grid (PA_BR_JUMP). CPU.

    source /pscratch/sd/c/carag/emdm_runs/env.sh && python checks/check_branch_warm_switch.py

The toy (CONFIG below, run by the driver's toy mode): POI a, two wells in b at -+BETA, the profile
min((a + DELTA)^2 + DOFF - H_L, (a - DELTA)^2 - H_H(a)) (plus small terms), the b > 0 well (H) lower for a > -0.114. Its
depth H_H(a) fades below a = A_F: there the warm rows, started in it, roll into the other well (L); above A_F they stay in
H, also at a = -0.6 and -0.3, where L is lower by ~2.3 and ~0.8. With no spread starts (PA_MS_K=0) nothing else ever
reaches L at those two points, as in the em_dm Planck emwimp_neff_1d omega_b profile of 2026-12-12 (the warm rows on
the light-chi branch at j <= 8, on the heavy one at j = 9-10, the light minimum there never found).
  1. PA_BR_JUMP=0 (the old seeding): the profile is wrong by > 0.5 at a = -0.6 and -0.3;
  2. PA_BR_JUMP=1 (opt-in; default 0 = off): the warm rows' change of basin seeds both basins, the profile matches the
     exact one at every grid point (< 2e-3);
  3. PA_BR_JUMP=0 still reports the change: ** BASIN CHANGE on the summary line and the npz key basin_change.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.join(HERE, "..", "baishu", "profile_prod.py")

if __name__ != "__main__":                                   # imported by the driver as its config (PA_CONFIG)
    import jax.numpy as jnp

DELTA, H_L, H_H, W, BETA, DOFF, K, A_F, TAU, BC, C0 = 1.1, 1.6, 1.6, 1.0, 3.0, 0.5, 0.02, -0.8, 0.1, 20.0, 0.3


def _chi2_ab(a, b, xp):
    hh = H_H / (1.0 + xp.exp(-(a - A_F) / TAU))
    return (((a - DELTA * xp.tanh(b))) ** 2 - H_L * xp.exp(-(b + BETA) ** 2 / (2 * W ** 2))
            - hh * xp.exp(-(b - BETA) ** 2 / (2 * W ** 2)) + DOFF * (1.0 - xp.tanh(b)) / 2 + K * b ** 2)


def chi2(theta):
    return _chi2_ab(theta[0], theta[1], jnp) + BC * (theta[2] - C0) ** 2


def profile_exact(a, bgrid=np.linspace(-9.0, 9.0, 180001)):
    a = np.atleast_1d(np.asarray(a, float))[:, None]
    return _chi2_ab(a, bgrid[None, :], np).min(1)


CONFIG = {"order": ["a", "b", "c"], "cen": {"a": 0.0, "b": BETA, "c": C0}, "sig": {"a": 1.0, "b": 1.0, "c": 0.3},
          "fixed": {}, "user_species": None, "nsig": 3.0}
if __name__ != "__main__":
    CONFIG["toy"] = {"chi2": chi2}


def run(outdir, **env):
    e = {**os.environ, "PA_CONFIG": os.path.abspath(__file__), "PA_OUTDIR": outdir, "PA_POIS": "a", "PA_TAG": "_toy",
         "PA_XBOX": "10", "PA_NPTS": "21", "PA_MS_K": "0", "PA_RESUME": "0", "PA_CPU_DEVICES": "1",
         "JAX_PLATFORM_NAME": "cpu", "JAX_PLATFORMS": "cpu", **env}
    p = subprocess.run([sys.executable, "-u", DRIVER], env=e, capture_output=True, text=True)
    log = p.stdout + p.stderr
    if p.returncode:
        sys.exit(f"driver failed ({p.returncode}):\n{log[-4000:]}")
    return np.load(os.path.join(outdir, "profile_prod_ad_a_toy.npz")), log


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        old, log_old = run(os.path.join(tmp, "old"), PA_BR_JUMP="0")
        new, log = run(os.path.join(tmp, "new"), PA_BR_JUMP="1")
    g = old["poi_grid"]
    exact = profile_exact(g)
    miss = [np.isclose(g, x).argmax() for x in (-0.6, -0.3)]
    print(" a      exact    old(BR_JUMP=0)  new(BR_JUMP=1)")
    for k in range(len(g)):
        print(f"{g[k]:5.2f}  {exact[k]:8.4f}  {old['chi2'][k]:8.4f}       {new['chi2'][k]:8.4f}")
    print("\n".join(l for l in log.splitlines() if l.startswith("[branches]")))
    e_old = old["chi2"][miss] - exact[miss]
    e_new = np.abs(new["chi2"] - exact).max()
    print(f"1. old seeding, error at a = -0.6, -0.3: {e_old.round(3)} (expected > 0.5): {'PASS' if (e_old > 0.5).all() else 'FAIL'}")
    print(f"2. PA_BR_JUMP=1, max |profile - exact| = {e_new:.2e} (expected < 2e-3): {'PASS' if e_new < 2e-3 else 'FAIL'}")
    flagged = "** BASIN CHANGE" in log_old and len(old["basin_change"]) > 0
    print(f"3. PA_BR_JUMP=0 reports the basin change: {list(old['basin_change'])}: {'PASS' if flagged else 'FAIL'}")
    sys.exit(0 if (e_old > 0.5).all() and e_new < 2e-3 and flagged else 1)
