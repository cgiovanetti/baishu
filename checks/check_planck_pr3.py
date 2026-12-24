"""Check the Planck PR3 likelihoods against direct clipy calls, on stored CLASS spectra. Writes nothing.

    python checks/check_planck_pr3.py <lcdm_class.npz> --abcmb /path/to/ABCMB [--model]

The .npz holds dimensionless lensed TT, TE, EE, BB, pp on ell = 2..lmax. --abcmb is the ABCMB checkout
to import (the likelihoods use its kB). With --model, the four likelihoods also run on a real Output
from that ABCMB (use a GPU).
"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("fixture")
parser.add_argument("--abcmb", required=True, help="path to an ABCMB checkout, e.g. /home/zz1994/packages/ABCMB")
parser.add_argument("--model", action="store_true", help="also run the likelihoods on an ABCMB Output")
args = parser.parse_args()
sys.path.insert(0, args.abcmb)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root
from baishu.likelihoods.base import data_path  # noqa: E402

PLC = data_path("planck")   # from likelihoods/paths.yaml

import abcmb  # noqa: E402
import clipy  # noqa: E402
import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from abcmb.utils.constants import kB  # noqa: E402

from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE import FILE as FULL_FILE, highl_TTTEEE  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE_lite import FILE as LITE_FILE, highl_TTTEEE_lite  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lensing import FILE as LENS_FILE, lensing  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lowl_EE import FILE as EE_FILE, lowl_EE  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lowl_TT import FILE as TT_FILE, lowl_TT  # noqa: E402
from baishu.likelihoods.combination import LikelihoodCombination  # noqa: E402


def rows(lkl, cl):
    """Generic clipy input, read from the clik file's own layout: an independent reference for the
    explicit stacks in each likelihood. Rows TT, EE, BB, TE, TB, EB, with pp first for lensing."""
    lmaxs = [int(l) for l in lkl.lmax]
    names = (("pp",) if len(lmaxs) == 7 else ()) + ("TT", "EE", "BB", "TE", "TB", "EB")
    width = max(lmaxs) + 1
    return jnp.stack([cl[n][:width] if l >= 0 else jnp.zeros(width) for n, l in zip(names, lmaxs)])


TCMB0 = 2.34865418e-4   # ABCMB's default, in eV


class FakeOutput(eqx.Module):
    """The fields the likelihoods read from an ABCMB Output."""
    l: jax.Array
    ClTT: jax.Array
    ClTE: jax.Array
    ClEE: jax.Array
    Clpp: jax.Array
    params: dict


fixture = np.load(args.fixture)
out = FakeOutput(jnp.arange(2.0, 2 + fixture["TT"].size), *(jnp.asarray(fixture[s]) for s in ("TT", "TE", "EE", "pp")),
                 {"TCMB0": jnp.asarray(TCMB0)})
T_uK = TCMB0 / float(kB) * 1e6
pad = lambda c: jnp.concatenate([jnp.zeros(2), c])
cl = {s: pad(getattr(out, f"Cl{s}")) * T_uK**2 for s in ("TT", "TE", "EE")} | {"pp": pad(out.Clpp)}
plc = PLC
failures = 0
print(f"ABCMB from {Path(abcmb.__file__).parent}; kB = {float(kB)} eV/K, so TCMB0 -> T = {T_uK / 1e6:.7f} K")


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


def direct(file, nuis):
    """-2 ln L from a fresh clipy object, with only the nuisances it asks for."""
    lkl = clipy.clik(f"{plc}/{file}")
    return -2.0 * float(lkl(rows(lkl, cl), {k: nuis[k] for k in lkl.extra_parameter_names}))


check(Path(abcmb.__file__).resolve().is_relative_to(Path(args.abcmb).resolve()), "imported ABCMB from --abcmb")
lite, full = highl_TTTEEE_lite(), highl_TTTEEE()
tt, ee, lens = lowl_TT(), lowl_EE(), lensing()
nuis_full = full.nuisance_default | full.fixed
expected = {
    "plik_lite": (lite, direct(LITE_FILE, {"A_planck": 1.0})),
    "plik_full": (full, direct(FULL_FILE, nuis_full)),
    "commander": (tt, direct(TT_FILE, {"A_planck": 1.0})),
    "simall": (ee, None),   # not clipy's value: checked against clipy in 4
    "lensing": (lens, direct(LENS_FILE, {"A_planck": 1.0})),
}

# 1. Each class's chi2 equals a direct clipy call; full plik's is that plus the joint SZ prior, which at the
#    defaults is ((3 + 1.6 x 7 - 9.5) / 3)^2 = 2.4544. SimAll is checked against clipy in 4.
SZ = 2.4544444444
for name, (like, ref) in expected.items():
    if ref is None:
        continue
    value = float(like.unpenalized_chi2(out))
    sz = SZ if name == "plik_full" else 0.0
    check(abs(value - ref - sz) < 1e-6, f"{name}: {value:.6f} vs direct {ref:.6f}" + (" + SZ prior 2.4544" if sz else ""))
sz_moved = float(full.unpenalized_chi2(out, {"A_sz": 5.0, "ksz_norm": 2.0})) - direct(FULL_FILE, nuis_full | {"A_sz": 5.0, "ksz_norm": 2.0})
check(abs(sz_moved - ((2.0 + 1.6 * 5.0 - 9.5) / 3.0) ** 2) < 1e-6, f"SZ prior at A_sz 5, ksz_norm 2: {sz_moved:.6f}")

# 2. LikelihoodCombination of the four reproduces the totals verified before priors moved out of the classes
#    (2026-11-08, ABCMB's kB): there, only plik carried priors, so each was counted once then as well.
for label, high, earlier in (("plik_lite", lite, 1013.310842), ("plik_full", full, 2910.772368)):
    total = float(LikelihoodCombination(high, tt, ee, lens).penalized_chi2(out))
    check(abs(total - earlier) < 1e-5, f"LikelihoodCombination({label}, TT, EE, Lensing) = {total:.6f}, earlier {earlier:.6f}")

# 3. Forward-mode tangents match central finite differences, in every spectrum each class reads.
for name, (like, _) in expected.items():
    for field in ("ClTT", "ClTE", "ClEE", "Clpp"):
        v = getattr(out, field) * (1.0 + 0.5 * jnp.sin(jnp.arange(out.ClTT.size) / 37.0))
        move = lambda eps: eqx.tree_at(lambda o: getattr(o, field), out, getattr(out, field) + eps * v)
        tangent = eqx.tree_at(lambda o: getattr(o, field), jax.tree.map(jnp.zeros_like, out), v)
        _, jvp = jax.jvp(lambda o: like.unpenalized_chi2(o), (out,), (tangent,))
        fd = (like.unpenalized_chi2(move(1e-5)) - like.unpenalized_chi2(move(-1e-5))) / 2e-5
        if abs(float(fd)) < 1e-9 and abs(float(jvp)) < 1e-9:
            continue   # a spectrum this likelihood doesn't read
        check(abs(float(jvp) / float(fd) - 1) < 1e-4, f"{name} {field}: jvp {float(jvp):.4f}, finite difference {float(fd):.4f}")

# 4. Low-ell EE: equal to clipy's SimAll on table nodes, close between them, and a nonzero gradient.
clipy_simall = clipy.clik(f"{plc}/{EE_FILE}")
with_ee = lambda cl_ee: eqx.tree_at(lambda o: o.ClEE, out, cl_ee[2:] / T_uK**2)   # an Output with this EE (muK^2, from ell = 0)
x = cl["EE"][ee.ee_lmin: ee.ee_lmax + 1] * ee.ee_llp1 / ee.ee_step
ee_nodes = cl["EE"].at[ee.ee_lmin: ee.ee_lmax + 1].set((jnp.floor(x) + 1e-9) * ee.ee_step / ee.ee_llp1)
for label, cl_ee in (("on nodes", ee_nodes), ("between nodes", cl["EE"])):
    ours = float(ee.unpenalized_chi2(with_ee(cl_ee)))
    theirs = -2.0 * float(clipy_simall(rows(clipy_simall, cl | {"EE": cl_ee}), {"A_planck": 1.0}))
    check(abs(ours - theirs) < (1e-6 if label == "on nodes" else 0.5), f"EE {label}: spline {ours:.6f}, clipy {theirs:.6f}")
_, slope = jax.jvp(lambda e: ee.unpenalized_chi2(with_ee(e)), (cl["EE"],), (cl["EE"],))
_, clipy_slope = jax.jvp(lambda e: -2.0 * clipy_simall(rows(clipy_simall, cl | {"EE": e}), {"A_planck": 1.0}), (cl["EE"],), (cl["EE"],))
check(abs(float(slope)) > 1e-3 and float(clipy_slope) == 0.0, f"EE gradient: spline {float(slope):.4f}, clipy {float(clipy_slope)}")

# 5. Per-call overrides of floated and fixed nuisances.
ref = direct(FULL_FILE, nuis_full | {"A_planck": 1.0025, "A_pol": 1.01})
value = float(full.unpenalized_chi2(out, {"A_planck": 1.0025, "A_pol": 1.01}))
check(abs(value - ref - SZ) < 1e-6, f"overridden chi2 {value:.6f} vs direct {ref:.6f} + SZ prior 2.4544")
with_priors = float(LikelihoodCombination(full).penalized_chi2(out, {"A_planck": 1.0025, "A_pol": 1.01}))
check(abs(with_priors - ref - SZ - 1.0) < 1e-6,   # SZ prior at defaults, + 1 sigma in A_planck
      f"with priors {with_priors:.6f} = direct + 2.4544 (SZ prior at defaults) + 1 (A_planck at 1 sigma)")

# 6. A shifted TCMB0 is the same as rescaling the dimensionless TT, TE, EE by T^2.
s = 1.001**2
shifted = float(lite.unpenalized_chi2(eqx.tree_at(lambda o: o.params, out, {"TCMB0": jnp.asarray(TCMB0 * 1.001)})))
rescaled = float(lite.unpenalized_chi2(eqx.tree_at(lambda o: (o.ClTT, o.ClTE, o.ClEE), out, (out.ClTT * s, out.ClTE * s, out.ClEE * s))))
check(abs(shifted - rescaled) < 1e-8 * abs(rescaled), f"TCMB0 x 1.001: {shifted:.6f} vs spectra x 1.001^2 {rescaled:.6f}")

# 7. Optional: a real Output from that ABCMB, including a gradient through it.
if args.model:
    from abcmb import species
    from abcmb.main import Model

    model = Model(user_species=(species.MassiveNeutrino,), lensing=True, l_max=2508)
    params = {k: jnp.asarray(float(v)) for k, v in dict(
        h=0.6736, omega_b=0.02237, omega_cdm=0.1200, n_s=0.9649, A_s=np.exp(3.044) / 1e10, tau_reion=0.0544,
        Neff=3.044, YHe=0.2454, N_nu_massive=1, T_nu_massive=0.71611, m_nu_massive=0.06).items()}
    real = model.run_one_cosmology(params)
    check(real.Clpp is not None and "TCMB0" in real.params, "the Output has Clpp and params['TCMB0']")
    for name, (like, _) in expected.items():
        value = float(like.unpenalized_chi2(real))
        check(np.isfinite(value), f"{name} on the ABCMB Output: {value:.3f}")
    total = lambda p: (lambda o: lite.unpenalized_chi2(o) + tt.unpenalized_chi2(o) + ee.unpenalized_chi2(o) + lens.unpenalized_chi2(o))(model.run_one_cosmology(p))   # one solve
    _, slope = jax.jvp(lambda ob: total(params | {"omega_b": ob}), (params["omega_b"],), (jnp.asarray(1.0),))
    check(np.isfinite(float(slope)) and float(slope) != 0.0, f"d chi2 / d omega_b through ABCMB: {float(slope):.2f}")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
