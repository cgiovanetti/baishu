"""Check P_ACT_TTTEEE (full plik) and P_ACT_TTTEEE_lite (plik_lite): Planck PR3 high-ell and ACT DR6-lite as
one likelihood, P-ACT as published (Louis et al. 2025, arXiv:2503.14452, Sec. 6.3). Writes nothing.

    python checks/check_p_act.py --abcmb /path/to/ABCMB

Uses ACT's own test spectrum (candl_data tests), which covers both experiments' multipoles.
"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--abcmb", required=True)
args = parser.parse_args()
sys.path.insert(0, args.abcmb)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root
from baishu.likelihoods.base import data_path  # noqa: E402

PLC = data_path("planck")
CANDL_DATA = data_path("candl_data")

import candl  # noqa: E402
import clipy  # noqa: E402
import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from abcmb.utils.constants import kB  # noqa: E402

from baishu.likelihoods.cmb.ACT.ACT_DR6_lite import ACT_DR6_lite  # noqa: E402
from baishu.likelihoods.cmb.P_ACT import P_ACT_TTTEEE as full_module, P_ACT_TTTEEE_lite as lite_module  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE import highl_TTTEEE  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE_lite import highl_TTTEEE_lite  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lowl_EE import lowl_EE  # noqa: E402
from baishu.likelihoods.cmb.Planck.PR3.lowl_TT import lowl_TT  # noqa: E402
from baishu.likelihoods.combination import LikelihoodCombination  # noqa: E402

TCMB0 = 2.34865418e-4
TESTS = Path(CANDL_DATA) / "candl_data" / "tests"
failures = 0


def check(ok, what):
    global failures
    failures += not ok
    print(("PASS " if ok else "FAIL ") + what, flush=True)


class FakeOutput(eqx.Module):
    l: jax.Array
    ClTT: jax.Array
    ClTE: jax.Array
    ClEE: jax.Array
    params: dict


# ACT's test spectrum: ell, then D_ell in muK^2 for TT, TE, EE, ... from ell = 2.
spec = np.loadtxt(TESTS / "ACT_DR6_TTTEEE_test_spec.txt")
ell, Dl = spec[:, 0], {"TT": spec[:, 1], "TE": spec[:, 2], "EE": spec[:, 3]}
T_uK = TCMB0 / float(kB) * 1e6
to_cl = lambda d: jnp.asarray(d * 2 * np.pi / (ell * (ell + 1)) / T_uK**2)
out = FakeOutput(jnp.asarray(ell), to_cl(Dl["TT"]), to_cl(Dl["TE"]), to_cl(Dl["EE"]), {"TCMB0": jnp.asarray(TCMB0)})
values = yaml.safe_load(open(TESTS / "ACT_DR6_TTTEEE_test.yaml"))["param_values"]   # includes A_act, P_act
act_full = ACT_DR6_lite()   # uncut ACT, for the independent ACT reference

# The ACT part's own reference, the same for both classes: the Gaussian on ACT-lite's band powers from its
# data, covariance and windows, at A_act = P_act = 1, where the calibrations do nothing.
L_act = act_full.like
grid = np.arange(2, L_act.ell_max + 1)
model = np.concatenate([Dl[s][:grid.size] @ np.asarray(w) for s, w in zip(L_act.spec_types, L_act.window_functions)])
r_act = np.asarray(L_act.data_bandpowers) - model
act_ref = float(r_act @ np.linalg.solve(np.asarray(L_act.covariance), r_act))
unit = {"A_act": 1.0, "P_act": 1.0}
check(abs(act_ref - float(act_full.unpenalized_chi2(out, unit))) < 1e-6 * act_ref,
      f"ACT-lite: NumPy Gaussian {act_ref:.6f} vs ACT_DR6_lite {float(act_full.unpenalized_chi2(out, unit)):.6f}")


def run(name, module, Cls, planck, counts, n_data):
    """counts: (floated, priors, fixed); n_data: (kept, total) Planck data or bins."""
    config = module.CONFIG
    like = Cls()
    fixed = getattr(like, "fixed", {})
    print(f"\n==== {name} (ACT ell_needed {like.act_ell_needed})", flush=True)

    # The reference Planck part: a cropped clipy object of this script's own, plus full plik's joint SZ
    # prior by hand.
    ref_plik = clipy.clik(f"{PLC}/{config['planck_clik_file']}", crop=config["planck_crop"])

    def planck_part(o, nuisance={}):
        nuis = like.nuisance_default | fixed | nuisance
        L = int(max(ref_plik.lmax)) + 1
        T2 = (o.params["TCMB0"] / kB * 1e6) ** 2
        pad = lambda c: jnp.concatenate([jnp.zeros(2), c])[:L] * T2
        z = jnp.zeros(L)
        block = jnp.stack([pad(o.ClTT), pad(o.ClEE), z, pad(o.ClTE), z, z])
        sz = ((nuis["ksz_norm"] + 1.6 * nuis["A_sz"] - 9.5) / 3.0) ** 2 if "A_sz" in nuis else 0.0
        return -2.0 * ref_plik(block, {k: nuis[k] for k in ref_plik.extra_parameter_names}) + sz

    # 0. The Planck cut reaches the chi2. clipy traces its jitted call in a self-test BEFORE it applies the
    #    crop; called as the class calls it, the value must still be the cut one: equal to clipy with JIT off,
    #    and not the uncut value.
    jitted = float(planck_part(out))
    with jax.disable_jit():
        eager = float(planck_part(out))
    uncut = float(planck.unpenalized_chi2(out))
    check(abs(jitted - eager) < 1e-6 and abs(jitted - uncut) > 100,
          f"cut Planck: {jitted:.6f} jitted = {eager:.6f} with JIT off; uncut {uncut:.3f}")
    full_plik = hasattr(ref_plik._internal, "oo")
    kept = len(ref_plik._internal.oo) if full_plik else ref_plik._internal.bin_no
    total = len(planck.lkl._internal.oo) if full_plik else planck.lkl._internal.bin_no
    check((kept, total) == n_data, f"cut Planck keeps {kept} of {total} " + ("data" if full_plik else "bins"))

    # 1. Declarations: Planck's and ACT's nuisances, no name shared, priors identical to the separate classes.
    check((len(like.nuisance_default), len(like.nuisance_prior), len(fixed)) == counts
          and set(planck.nuisance_default) | set(act_full.nuisance_default) == set(like.nuisance_default)
          and not set(planck.nuisance_default) & set(act_full.nuisance_default),
          f"{len(like.nuisance_default)} floated nuisances, {len(like.nuisance_prior)} priors, {len(fixed)} fixed")
    check(all(tuple(like.nuisance_prior[k]) == tuple(v) for k, v in (planck.nuisance_prior | act_full.nuisance_prior).items()),
          f"priors identical to {type(planck).__name__}'s and ACT_DR6_lite's")

    # 2. ACT as published: every bin kept (act_ell_min 0), from ell = 576.
    lowest = {}
    for spec_type, window in zip(like.act.spec_types, like.act.window_functions):
        g = np.arange(2, like.act.ell_max + 1)
        lowest[spec_type] = g[np.argmax(np.asarray(window) != 0, axis=0)]
    n_bins = {s: len(v) for s, v in lowest.items()}
    check(config["act_ell_min"] == {"TT": 0, "TE": 0, "EE": 0} and n_bins == {"TT": 45, "TE": 45, "EE": 45}
          and all(int(v.min()) == 576 for v in lowest.values()), f"ACT bins kept: {n_bins} of 45 each, from ell 576")

    # 3. The class's Planck part (its chi2 minus ACT_DR6_lite's, ACT being uncut) equals the reference, at the
    #    defaults and with nuisances moved; its ACT part equals the NumPy Gaussian and candl's ACT-lite.
    moved = {"A_planck": 1.0025} | ({"A_pol": 1.01, "A_sz": 5.0} if fixed else {})
    for nuis in ({}, moved):
        total_chi2 = float(like.unpenalized_chi2(out, values | nuis))
        a = float(act_full.unpenalized_chi2(out, values | nuis))
        p = float(planck_part(out, values | nuis))
        check(abs(total_chi2 - a - p) < 1e-6, f"total {total_chi2:.6f} = Planck {total_chi2 - a:.6f} (reference {p:.6f}) "
              f"+ ACT {a:.6f}  ({nuis or 'defaults'})")
    act_unit = float(like.unpenalized_chi2(out, unit)) - float(planck_part(out, unit))
    check(abs(act_unit - act_ref) < 1e-6 * act_ref, f"ACT part at A_act = P_act = 1: {act_unit:.6f} vs NumPy Gaussian {act_ref:.6f}")
    direct = float(candl.Like(f"{CANDL_DATA}/{config['act_likelihood_file']}")
                   .chi_square({"Dl": {k: jnp.asarray(v) for k, v in Dl.items()}} | values))
    act_test = float(like.unpenalized_chi2(out, values)) - float(planck_part(out, values))
    check(abs(direct - act_test) < 1e-6 * direct, f"ACT part at A_act {values['A_act']}, P_act {values['P_act']}: "
          f"{act_test:.6f} vs candl's ACT-lite {direct:.6f}")

    # 4. The overlap P-ACT neglects, and nothing more: the multipoles where the gradients of the Planck part
    #    and of the ACT part, with respect to C_ell, are both nonzero are TT 576-999 and TE, EE 576-594.
    act_part = lambda o: like.unpenalized_chi2(o) - planck_part(o)
    for field in ("ClTT", "ClTE", "ClEE"):
        g_planck = np.asarray(jax.grad(lambda c: planck_part(eqx.tree_at(lambda o: getattr(o, field), out, c)))(getattr(out, field)))
        g_act = np.asarray(jax.grad(lambda c: act_part(eqx.tree_at(lambda o: getattr(o, field), out, c)))(getattr(out, field)))
        act_reads = np.abs(g_act) > 1e-9 * np.abs(g_act).max()
        shared = ell[(g_planck != 0) & act_reads]
        lp, la = ell[g_planck != 0], ell[act_reads]
        expected = (576, 999) if field == "ClTT" else (576, 594)
        contiguous = shared.size > 0 and shared.size == shared[-1] - shared[0] + 1
        check(contiguous and (shared[0], shared[-1]) == expected,
              f"{field[2:]}: Planck reads ell {lp.min():.0f}-{lp.max():.0f}, ACT reads {la.min():.0f}-{la.max():.0f}; "
              f"both read {shared[0]:.0f}-{shared[-1]:.0f} ({shared.size} multipoles)")

    # 5. Forward-mode tangents match finite differences, in each spectrum and in A_planck and A_act.
    for field in ("ClTT", "ClTE", "ClEE"):
        v = getattr(out, field) * (1.0 + 0.5 * jnp.sin(jnp.arange(out.ClTT.size) / 37.0))
        move = lambda eps: eqx.tree_at(lambda o: getattr(o, field), out, getattr(out, field) + eps * v)
        tangent = eqx.tree_at(lambda o: getattr(o, field), jax.tree.map(jnp.zeros_like, out), v)
        _, jvp = jax.jvp(lambda o: like.unpenalized_chi2(o, values), (out,), (tangent,))
        fd = (like.unpenalized_chi2(move(1e-5), values) - like.unpenalized_chi2(move(-1e-5), values)) / 2e-5
        check(abs(float(jvp) / float(fd) - 1) < 1e-4, f"{field}: jvp {float(jvp):.4f}, finite difference {float(fd):.4f}")
    for key in ("A_planck", "A_act"):
        x0 = values.get(key, 1.0)
        f = lambda x: like.unpenalized_chi2(out, values | {key: x})
        _, jvp = jax.jvp(f, (jnp.asarray(x0),), (jnp.asarray(1.0),))
        fd = (f(x0 + 1e-6) - f(x0 - 1e-6)) / 2e-6
        check(abs(float(jvp) / float(fd) - 1) < 1e-4, f"d chi2 / d {key}: jvp {float(jvp):.3f}, finite difference {float(fd):.3f}")

    # 6. Priors: penalized = unpenalized + every nuisance prior; with low-l, A_planck still counted once.
    nuis = {"A_planck": 1.0025, "A_act": 1.003}
    extra = float(like.penalized_chi2(out, nuis)) - float(like.unpenalized_chi2(out, nuis))
    check(abs(extra - 2.0) < 1e-9, f"penalized - unpenalized = {extra:.9f} with A_planck and A_act each at +1 sigma")
    combo = LikelihoodCombination(like, lowl_TT(), lowl_EE())
    check(list(combo.nuisance_prior).count("A_planck") == 1 and abs(float(combo.prior_penalty(nuis)) - 2.0) < 1e-9,
          "with lowl_TT and lowl_EE: A_planck once, priors 2 at the same point")
    return like


run("P_ACT_TTTEEE (full plik)", full_module, full_module.P_ACT_TTTEEE, highl_TTTEEE(), (23, 14, 26), (930, 2289))
lite = run("P_ACT_TTTEEE_lite (plik_lite)", lite_module, lite_module.P_ACT_TTTEEE_lite, highl_TTTEEE_lite(),
           (3, 2, 0), (252, 613))

# 7. plik_lite, independently: the Gaussian on the bins inside the cut, from the UNCUT data vector and
#    covariance (marginalizing a Gaussian = keeping the sub-block of its covariance).
u = clipy.clik(f"{PLC}/{lite_module.CONFIG['planck_clik_file']}")._internal
upper = np.asarray(u.blmax) + u.plmin                                   # each bin's highest ell
keep = np.concatenate([upper[:u.nbintt] <= 999, upper[:u.nbinte] <= 599, upper[:u.nbinee] <= 599])
B = np.asarray(u.bns_0)
c = np.asarray(jnp.stack([jnp.concatenate([jnp.zeros(2), x]) * T_uK**2 for x in (out.ClTT, out.ClEE, out.ClTE)]))[:, :u.plmax + 1]
for A in (1.0, 1.0025):
    model = np.concatenate([B @ c[0, u.plmin:], B[:u.nbinte] @ c[2, u.plmin:], B[:u.nbinee] @ c[1, u.plmin:]]) / A**2
    r = (np.asarray(u.X_data_0) - model)[keep]
    ref = float(r @ np.linalg.solve(np.asarray(u.covmat_0)[np.ix_(keep, keep)], r))
    ours = float(lite.unpenalized_chi2(out, values | {"A_planck": A})) - float(act_full.unpenalized_chi2(out, values))
    check(abs(ours - ref) < 1e-6 * ref, f"plik_lite cut at A_planck {A}: {ours:.6f} vs sub-block Gaussian {ref:.6f} "
          f"({keep.sum()} of {keep.size} bins)")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
