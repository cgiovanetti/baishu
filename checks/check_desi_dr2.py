"""Check the DESI DR2 BAO likelihood. Writes nothing.

    python checks/check_desi_dr2.py <lcdm_class.npz> [--abcmb /path/to/ABCMB --model]

The .npz holds CLASS's D_M, D_H (Mpc) at the 7 DESI redshifts and r_d, as in
checks/fixtures/lcdm_class.npz. With --model, the likelihood also runs on a real
ABCMB Output at the same cosmology, whose Background gives the distances; they are compared with CLASS's,
and the chi2 gradient through run_parallel_cosmologies_jvp's Background tangents with finite differences
(use a GPU).
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser()
parser.add_argument("fixture")
parser.add_argument("--abcmb", help="path to an ABCMB checkout")
parser.add_argument("--model", action="store_true", help="also run the likelihood on an ABCMB Output")
args = parser.parse_args()
if args.abcmb:
    sys.path.insert(0, args.abcmb)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

from baishu.likelihoods.bao.DESI.DR2_BAO import COV_FILE, MEAN_FILE, DR2_BAO  # noqa: E402

failures = 0


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


fixture = np.load(args.fixture)
like = DR2_BAO()
check(len(like.mean) == 13 and len(like.z_eff) == 7 and np.allclose(like.z_eff, fixture["z"]),
      "13 measurements at 7 effective redshifts, matching the fixture's")
D_M, D_H, r_d = (jnp.asarray(fixture[k]) for k in ("D_M", "D_H", "r_d"))
Z = jnp.asarray(fixture["z"])


class ClassBackground(eqx.Module):
    """Stands in for ABCMB's Background, with CLASS's D_M, D_H and r_d (exact at the 7 redshifts)."""
    D_M: jax.Array
    D_H: jax.Array
    r_d: jax.Array
    tau0 = 0.0

    def tau(self, lna):
        return -jnp.interp(jnp.expm1(-lna), Z, self.D_M)

    def aH(self, lna, params):
        z = jnp.expm1(-lna)
        return 1.0 / ((1.0 + z) * jnp.interp(z, Z, self.D_H))

    def rs_d(self, params):
        return self.r_d


def class_chi2(D_M, D_H, r_d):
    return like.unpenalized_chi2(SimpleNamespace(BG=ClassBackground(D_M, D_H, r_d), params={}))


# 1. The chi2 equals an independent NumPy evaluation, reading the official files directly.
rows = [line.split() for line in open(MEAN_FILE) if not line.startswith("#")]
cov = np.loadtxt(COV_FILE)
delta = []
for z, value, kind in rows:
    i = list(fixture["z"]).index(float(z))
    dm, dh = fixture["D_M"][i] / fixture["r_d"], fixture["D_H"][i] / fixture["r_d"]
    model = {"DM_over_rs": dm, "DH_over_rs": dh, "DV_over_rs": (float(z) * dm**2 * dh) ** (1 / 3)}[kind]
    delta.append(model - float(value))
delta = np.array(delta)
expected = float(delta @ np.linalg.solve(cov, delta))
ours = float(class_chi2(D_M, D_H, r_d))
check(abs(ours - expected) < 1e-10 * expected, f"chi2 from CLASS distances {ours:.8f} vs independent NumPy {expected:.8f}")

# 2. Forward-mode tangents match central finite differences, in D_M, D_H and r_d.
for j, (name, x) in enumerate({"D_M": D_M, "D_H": D_H, "rs_d": r_d}.items()):
    v = x * (1.0 + 0.5 * jnp.sin(jnp.arange(x.size).reshape(x.shape)))
    def f(t):
        args_ = [D_M, D_H, r_d]
        args_[j] = t
        return class_chi2(*args_)
    _, jvp = jax.jvp(f, (x,), (v,))
    fd = (f(x + 1e-6 * v) - f(x - 1e-6 * v)) / 2e-6
    check(abs(float(jvp)) > 1e-6 and abs(float(jvp) / float(fd) - 1) < 1e-5,
          f"d chi2 along {name}: jvp {float(jvp):.4f}, finite difference {float(fd):.4f}")

# 3. Optional: a real ABCMB Output at the fixture's cosmology, and a gradient through it.
if args.model:
    import abcmb
    from abcmb import species
    from abcmb.main import Model

    print(f"\nABCMB from {Path(abcmb.__file__).parent}")
    model = Model(user_species=(species.MassiveNeutrino,), lensing=False)
    params = {k: jnp.asarray(float(v)) for k, v in dict(
        h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, A_s=np.exp(3.044) / 1e10, tau_reion=0.0544,
        Neff=3.044, YHe=0.2454, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06).items()}
    out = model.run_one_cosmology(params)
    # the distances as the likelihood computes them from the Background
    lna = -jnp.log1p(Z)
    dm = out.BG.tau0 - jax.vmap(out.BG.tau)(lna)
    dh = 1.0 / ((1.0 + Z) * jax.vmap(out.BG.aH, in_axes=(0, None))(lna, out.params))
    rd = out.BG.rs_d(out.params)
    worst = max(float(jnp.max(jnp.abs(dm / D_M - 1))), float(jnp.max(jnp.abs(dh / D_H - 1))), abs(float(rd / r_d) - 1))
    check(worst < 1e-4, f"ABCMB D_M, D_H and rs_d vs CLASS: max relative difference {worst:.1e}")
    value = float(like.unpenalized_chi2(out))
    check(abs(value - expected) < 0.05, f"chi2 on the ABCMB Output: {value:.4f}, from CLASS distances: {expected:.4f}")
    # the batched Output's Background gives the same chi2
    from baishu.likelihoods.batched import row
    one = row(model.run_parallel_cosmologies([params]), 0)
    same = abs(float(like.unpenalized_chi2(one)) - value)
    check(same < 1e-6, f"run_parallel_cosmologies' Background: same chi2 to {same:.1e}")

    # The gradient along omega_b, omega_cdm and h, against central differences (all values in one batched call,
    # the tangents in one jvp call). With r_d smooth in the parameters (Hermite interpolation at decoupling),
    # the difference at relative step 3e-3 agrees with the jvp to < 1e-3; before, r_d's slope jumped by ~1% at
    # interpolation nodes. Smaller steps are limited by the values' own noise (~5e-4 in chi2, ~2e-7 in the
    # distances, from the adaptive solves): that is ~1.5e-3 of the omega_cdm difference at step 1e-3 (seen:
    # 1.4e-3, with #98's outputs as now), so that step is held to 3e-3, and the 1e-4 step is for information.
    from abcmb.utils.type_helpers import _to_float

    from baishu.likelihoods.batched import linearized_rows
    names, rel_steps = ("omega_b", "omega_cdm", "h"), (3e-3, 1e-3, 1e-4)
    derived = lambda p: _to_float(model.add_derived_parameters(p))
    full = derived(params)
    dots = [jax.jvp(derived, (params,), ({k: jnp.zeros_like(v) for k, v in params.items()} | {n: params[n]},))[1]
            for n in names]   # direction: a relative change of 1 in each parameter
    jout = model.run_parallel_cosmologies_jvp([full], [jax.tree.map(lambda x: x[None], d) for d in dots])
    lin = linearized_rows(jout)[0]
    jvps = jax.jacfwd(lambda z: like.unpenalized_chi2(lin.output(z)))(jnp.zeros(len(names)))
    shifted = [params | {n: params[n] * (1 + s * e)} for n in names for e in rel_steps for s in (1, -1)]
    outs = model.run_parallel_cosmologies(shifted)
    chi2s = np.array([float(like.unpenalized_chi2(row(outs, i))) for i in range(len(shifted))]).reshape(3, 3, 2)
    for j, n in enumerate(names):
        fds = (chi2s[j, :, 0] - chi2s[j, :, 1]) / (2 * np.array(rel_steps))
        ratios = fds / float(jvps[j])
        check(abs(ratios[0] - 1) < 1e-3 and abs(ratios[1] - 1) < 3e-3,
              f"d chi2 / d ln {n}: jvp {float(jvps[j]):.4f}; central differences at steps {rel_steps}: "
              f"{np.round(fds, 4)} (ratios {np.round(ratios, 5)}; the last for information)")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
