"""The phases of a profile run, as methods of `baishu.profiler.Profiler`: the first lockstep pass and its starting
points, the multimodality flags and the branches, the output of a 1D profile, and the 2D profile.

A row table T is a dict of arrays with one entry per row: the rows themselves (BASE, FREE, XLO, XHI), which profile
and grid point each belongs to (POI, J, PV), what it is (KIND, an index into `baishu.output.KINDS`; START), where it
started (X0), and the result of its fit (X, F, G, H, gnorm, stalled, floor).
"""
import time

import numpy as np

from baishu import lm
from baishu.input import output_path
from baishu.intervals import CL1, CL2, CL95, chi2_threshold, end_kinds, interval_kind, limit_interval, poi_interval, wald_fit
from baishu.multistart import cluster_points, distinct_minima, flag_point
from baishu.output import KINDS, load_npz, log, plot_profile, remove, rss_gb, save_npz

BARRIER_T = (0.25, 0.5, 0.75)     # where along the segment between two minima chi2 is evaluated


def _barriers(self, T, pois, cache):
    """For every pair of distinct converged points at one grid point, the rise of chi2 along the straight
    segment between them above the higher end, from values at BARRIER_T (one batched value call for the
    pairs not yet in `cache`). It tells a flat valley (no rise: one minimum, whatever the distance) from
    minima a barrier separates. Returns barrier(i, j) on row indices."""
    s, conv = self.specs, self.converged(T)[0]
    need = set()
    for p in pois:
        for j in range(s["npts"]):
            r = np.where((T["POI"] == p) & (T["J"] == j) & conv)[0]
            if len(r) > 1:
                _, reps = cluster_points(T["X"][r], T["F"][r], s["ms_dx"])
                need |= {(int(min(r[a], r[b])), int(max(r[a], r[b]))) for k, a in enumerate(reps) for b in reps[k + 1:]}
    need = sorted(need - set(cache))
    if need:
        X = np.array([(1 - t) * T["X"][i] + t * T["X"][k] for i, k in need for t in BARRIER_T])
        rows = np.repeat([i for i, _ in need], len(BARRIER_T))
        f, _ = self.objective.values(self.parameters.theta(T["BASE"][rows], T["FREE"][rows], X))
        for (i, k), fk in zip(need, f.reshape(len(need), len(BARRIER_T))):
            cache[(i, k)] = float(fk.max() - max(T["F"][i], T["F"][k]))
        log(f"[flags] barrier test on {len(need)} pairs of distinct converged points: "
            f"{sum(cache[q] > s['ms_dchi2'] for q in need)} with a rise > ms_dchi2 {s['ms_dchi2']} between them")
    return lambda i, k: cache[(min(i, k), max(i, k))]


def _flags(self, T, pois, cache):
    """{(parameter index, grid index): (flag, reason, minima, rows)} over the grid points: `flag_point` on
    the point's rows; minima = row indices of its distinct converged minima, lowest chi2 first."""
    s, conv = self.specs, self.converged(T)[0]
    barrier = self._barriers(T, pois, cache)
    flags = {}
    for p in pois:
        for j in range(s["npts"]):
            r = np.where((T["POI"] == p) & (T["J"] == j))[0]
            flag, why, reps = flag_point(T["X"][r], T["F"][r], conv[r], T["stalled"][r], s["ms_dx"], s["ms_dchi2"],
                                         barrier=lambda a, b: barrier(int(r[a]), int(r[b])))
            flags[(p, j)] = (flag, why, [int(r[i]) for i in reps], r)
    return flags


# ---------------- 1D profiles ----------------
def profile_1d(self, pois):
    """
    1D profiles of several parameters, all in one lockstep.

    A first pass runs one row per grid point from the centre, and `ms_k` spread starts at `ms_npts` grid
    points per parameter. Grid points whose starts disagree are flagged, and each distinct minimum found
    seeds a branch: a row at every grid point of its parameter, started from it. The profile is the lower
    envelope over all rows. Each phase checkpoints the row table. Writes one npz and one png per parameter.

    Parameters
    ----------
    pois : list of str
        The parameters of interest.
    """
    s, parameters = self.specs, self.parameters
    centre, H_centre, grid_scale = self._centre()
    pois_idx = [parameters.index(p) for p in pois]
    grids = {i: self.grid(parameters.names[i], centre, grid_scale) for i in pois_idx}
    t0, table_path, barriers = time.perf_counter(), self.path("checkpoint.table", per_rank=True), {}
    base = self._base_rows(pois_idx, grids)
    log(f"[profile] {len(base['PV'])} base rows ({len(pois)} parameters x {s['npts']}), {len(parameters) - 1} free "
        f"of {len(parameters)}; centre: {'joint fit' if s['mle_prepass'] else 'reference point'}")
    T = load_npz(table_path, self.signature, s["resume"])
    n = len(base["PV"])
    if T is not None and not (len(T["BASE"]) >= n and np.allclose(T["BASE"][:n], base["BASE"])
                              and np.array_equal(T["FREE"][:n], base["FREE"])):
        log("[resume] row table from a different grid -> fresh start")
        T = None
    if T is None:
        T = self._first_pass(base, centre, H_centre)
        T["stage"] = np.array("lm")
        save_npz(table_path, run_sig=self.signature, **T)
        remove(self.path("checkpoint.lm", per_rank=True))
        self._summary(T, "first pass done", t0)
    else:
        log(f"[resume] row table after stage {T['stage']} matches; continuing ({table_path})")
    jumps = {}
    if str(T["stage"]) == "lm":
        jumps = self._branches(T, pois_idx, grids, barriers)
        T["stage"] = np.array("branch")
        save_npz(table_path, run_sig=self.signature, **T)
    self._summary(T, "all phases done", t0)
    flags = self._flags(T, pois_idx, barriers)
    for i in pois_idx:
        self._write_profile(T, i, grids[i], flags, jumps.get(i, []))
    remove(table_path)                                # the run finished cleanly


def _base_rows(self, pois_idx, grids):
    """The base rows: one per (parameter of interest, grid point), every other parameter free."""
    parameters, D, npts = self.parameters, len(self.parameters), self.specs["npts"]
    poi = np.repeat(pois_idx, npts).astype(int)
    pv = np.concatenate([grids[i] for i in pois_idx])
    free = np.array([[k for k in range(D) if k != i] for i in poi], int)
    base = np.tile(parameters.ref, (len(pv), 1))
    base[np.arange(len(pv)), poi] = pv
    xlo, xhi = parameters.scaled_box(free)
    return dict(BASE=base, FREE=free, XLO=xlo, XHI=xhi, POI=poi, J=np.tile(np.arange(npts), len(pois_idx)), PV=pv)


def _first_pass(self, rows, centre, H_centre):
    """The first lockstep: the base rows from the centre (or a better start), plus the spread starts.
    Returns the row table."""
    s, objective, parameters = self.specs, self.objective, self.parameters
    base, free, xlo, xhi, poi, J, pv = (rows[k] for k in ("BASE", "FREE", "XLO", "XHI", "POI", "J", "PV"))
    N, npts = len(pv), s["npts"]
    kind, start, spread_rows = np.zeros(N, int), np.zeros(N, int), np.zeros(0, int)
    if s["ms_k"] > 0:
        chosen = sorted(set(np.round(np.linspace(0, npts - 1, min(s["ms_npts"], npts))).astype(int).tolist()))
        spread_rows = np.repeat(np.where(np.isin(J, chosen))[0], s["ms_k"])
        kind = np.concatenate([kind, np.ones(len(spread_rows), int)])
        start = np.concatenate([start, np.tile(np.arange(1, s["ms_k"] + 1), len(spread_rows) // s["ms_k"])])
    full = {k: np.concatenate([a, a[spread_rows]]) for k, a in rows.items()}
    checkpoint = self.path("checkpoint.lm", per_rank=True)
    state = load_npz(checkpoint, self.signature, s["resume"])
    if state is not None and not (state["BASE"].shape == full["BASE"].shape and np.allclose(state["BASE"], full["BASE"])
                                  and np.array_equal(state["FREE"], full["FREE"])):
        log("[resume] LM checkpoint from a different grid -> fresh start")
        state = None
    F0 = None
    if state is not None:
        log(f"[resume] LM checkpoint at it{int(state['it'])} matches; continuing ({checkpoint})")
        x0 = np.array(state["X0"], float)
    else:
        hessian = [H_centre]

        def H_at_centre():
            if hessian[0] is None:
                hessian[0] = self.joint_fit(centre, 0)[2]
            return hessian[0]

        xc = (centre - parameters.ref) / parameters.scale
        x0 = np.clip(xc[free], xlo, xhi)
        f_start = None
        if s["warm_lr"]:
            # Linear response: each row starts at the Gaussian conditional optimum of the centre's Gauss-Newton
            # matrix, so that rows far along a degeneracy need not walk there at step_max per iteration.
            H = H_at_centre()
            x_lr = x0.copy()
            for b in range(N):
                i, f = poi[b], free[b]
                shift = np.linalg.lstsq(H[np.ix_(f, f)], H[f, i] * (pv[b] - centre[i]) / parameters.scale[i], rcond=None)[0]
                x_lr[b] = np.clip(xc[f] - shift, xlo[b], xhi[b])
            candidates, labels = [x0, x_lr], ["centre", "linear response"]
            if objective.nonlinear_stage and s["warm_surrogate"]:
                captured = self.joint_fit(centre, 0, capture=True)[3]
                x_sur = self._surrogate(captured, base, free, xlo, xhi, x_lr, "[start]")
                if x_sur is not None:
                    candidates, labels = candidates + [x_sur], labels + ["surrogate"]
            x0, F0, f_all = self._best_start(base, free, candidates, labels, "[start]")
            f_start = f_all.min(axis=0)
        if len(spread_rows):
            # Spread starts: +-ms_spread profile sigmas along the softest directions of the centre's Gauss-Newton
            # matrix on the row's free coordinates, pulled back where chi2 says the quadratic was wrong.
            H = H_at_centre()
            r = spread_rows[::s["ms_k"]]
            x_spread = np.asarray(lm.spread_starts_rows(x0[r], H[free[r][:, :, None], free[r][:, None, :]], xlo[r], xhi[r],
                                                        s["ms_k"], s["ms_spread"])).reshape(len(spread_rows), -1)
            x_spread, f_spread = self._cap_spread(base[spread_rows], free[spread_rows], x0[spread_rows], x_spread,
                                                  None if f_start is None else f_start[spread_rows])
            log(f"[multistart] {len(spread_rows)} spread starts: {s['ms_k']} per row at {len(chosen)} grid points "
                f"per parameter (indices {chosen}), +-{s['ms_spread']} profile sigma along the softest directions "
                f"of the centre's Gauss-Newton matrix; mean max|dx| {np.abs(x_spread - x0[spread_rows]).max(1).mean():.2f}")
            x0 = np.concatenate([x0, x_spread])
            F0 = None if F0 is None else np.concatenate([F0, f_spread])
    fit = self.lm_rows(full["BASE"], full["FREE"], full["XLO"], full["XHI"], x0, poi=full["POI"], pv=full["PV"],
                       extra=(kind == 1), tag="[lock]", checkpoint=checkpoint, resume_state=state, F0=F0)
    return dict(full, KIND=kind, START=start, X0=x0, X=fit["X"], F=fit["F"], G=fit["G"], H=fit["H"],
                gnorm=fit["gnorm"], stalled=fit["stalled"], floor=fit["floor"], lock_stop=np.array(fit["stop"]))


def _cap_spread(self, base, free, x0, x_spread, f0=None):
    """Spread starts whose chi2 lies more than `ms_start_dchi2` above their row's start x0 (chi2 f0) are
    pulled back toward it, halving the displacement up to 8 times. The quadratic model puts a start
    ms_spread^2 above; along a direction where it underestimates the curvature by orders of magnitude the
    start otherwise lands on the box face, far up the likelihood. Returns the starts and their chi2."""
    s, values = self.specs, lambda r, x: self.objective.values(self.parameters.theta(base[r], free[r], x))[0]
    every = slice(None)
    f0 = values(every, x0) if f0 is None else f0
    x, f, t = x_spread.copy(), values(every, x_spread), np.ones(len(x_spread))
    for _ in range(8):
        bad = np.where(f - f0 > s["ms_start_dchi2"])[0]
        if not len(bad):
            break
        t[bad] *= 0.5
        x[bad] = x0[bad] + t[bad, None] * (x_spread[bad] - x0[bad])
        f[bad] = values(bad, x[bad])
    if (t < 1).any():
        log(f"[multistart] {int((t < 1).sum())} of {len(x)} spread starts more than {s['ms_start_dchi2']:g} above "
            f"their row's start pulled back toward it (to {t.min():.3g} of the spread at most); now at most "
            f"{np.max(f - f0):.1f} above")
    return x, f


def _summary(self, T, what, t0):
    conv, at_box = self.converged(T)
    log(f"[profile] {what} {time.perf_counter() - t0:.0f}s RSS={rss_gb():.1f}GB; rows {len(T['PV'])} ("
        + ", ".join(f"{k} {int((T['KIND'] == i).sum())}" for i, k in enumerate(KINDS))
        + f"); converged {int(conv.sum())} (of which on the noise floor {int((conv & T['floor']).sum())}); stalled "
        f"{int(T['stalled'].sum())}; held by the box {int(at_box.sum())}; max projected gradient "
        f"{T['gnorm'].max():.2e}; first pass stopped: {T['lock_stop']}")
    log(self.compile_log.summary())


# ---------------- branches ----------------
def _branch_seeds(self, T, pois_idx, grids, barrier):
    """
    The rows that seed branches, and where the first pass changes basin.

    At each grid point every distinct minimum other than the warm row's that is lower than it by more than
    `ms_dchi2`, or separated from it by a barrier, is a candidate (a higher point with no barrier lies on the
    warm minimum's slope or plateau: nothing to follow). Candidates are clustered across the parameter's
    grid, so that each branch is seeded once, at most `ms_branch_max` per parameter.

    The warm rows' own minimum is left out on the assumption that the warm rows cover their basin at every
    grid point. Where they change basin between neighbouring grid points, each side's basin is missing on the
    other side. A change is a step from one grid point to the next that misses the warm track's straight-line
    extrapolation from both sides (one side at the grid ends) by more than `br_jump` of chi2 in either row's
    quadratic model: the nuisances' steady drift along the grid is not a change, nor is drift along a flat
    direction. With `br_jump` > 0 both rows seed branches; otherwise the change is only reported.

    Returns
    -------
    tuple (list, dict)
        Seeds as (parameter index, row index), and {parameter index: descriptions of its basin changes}.
    """
    s, names = self.specs, self.parameters.names
    conv, X, H, F = self.converged(T)[0], T["X"], T["H"], T["F"]
    tolerance = s["br_jump"] if s["br_jump"] > 0 else 1.0
    seeds, jumps = [], {}
    for p in pois_idx:
        candidates, warm = [], []
        for j in range(s["npts"]):
            r = np.where((T["POI"] == p) & (T["J"] == j))[0]
            w = r[T["KIND"][r] == 0]
            warm.append(int(w[0]) if len(w) and conv[w[0]] else None)
            c = r[conv[r]]
            if not len(c):
                continue
            labels, reps = distinct_minima(X[c], F[c], s["ms_dx"], s["ms_dchi2"], lambda a, b: barrier(int(c[a]), int(c[b])))
            at_warm = np.where(T["KIND"][c] == 0)[0]
            warm_group = labels[at_warm[0]] if len(at_warm) else None      # None: the warm row did not converge
            i_warm = None if warm_group is None else int(c[reps[warm_group]])
            for group, k in enumerate(reps):
                i = int(c[k])
                if group != warm_group and (i_warm is None or F[i] < F[i_warm] - s["ms_dchi2"]
                                            or barrier(i, i_warm) > s["ms_dchi2"]):
                    candidates.append(i)
        if candidates:
            candidates = np.array(candidates, int)
            _, reps = cluster_points(X[candidates], F[candidates], s["ms_dx"])
            seeds += [(p, int(candidates[i])) for i in reps[:s["ms_branch_max"]]]
        switched, where = [], []
        for j in range(s["npts"] - 1):
            a, b = warm[j], warm[j + 1]
            if a is None or b is None:
                continue
            before = warm[j - 1] if j > 0 else None
            after = warm[j + 2] if j + 2 < s["npts"] else None
            miss = [m for m in (None if before is None else X[b] - (2 * X[a] - X[before]),
                                None if after is None else X[a] - (2 * X[b] - X[after])) if m is not None]
            if not miss:
                continue
            q = min(0.5 * max(float(m @ H[a] @ m), float(m @ H[b] @ m)) for m in miss)
            if q > tolerance:
                switched += [a, b]
                where.append(f"{grids[p][j]:.5g}|{grids[p][j + 1]:.5g} ({q:.3g})")
        if not where:
            continue
        jumps[p] = where
        message = (f"[branches] {names[p]}: the warm rows change basin between grid points " + ", ".join(where)
                   + f" (model chi2 > {tolerance:g})")
        if s["br_jump"] <= 0:
            log(message + "; br_jump = 0: not reseeded (** BASIN CHANGE)")
            continue
        switched = np.array(sorted(set(switched)), int)
        _, reps = cluster_points(X[switched], F[switched], s["ms_dx"])
        new = [(p, int(switched[i])) for i in reps[:s["ms_branch_max"]] if (p, int(switched[i])) not in seeds]
        seeds += new
        log(message + f": {len(new)} more seed(s)")
    return seeds, jumps


def _branch_rows(self, T, seeds):
    """
    The branch rows of the seeds and their starting points.

    A seed gives one row at every grid point of its parameter. With `br_lr` each starts at the lowest-chi2 of
    the seed's values, the linear response from the seed (with the curvature at the seed, every parameter
    free: the centre's describes the other basin) and, for a nonlinear stage, the surrogate's fit. A row
    whose start lies within `br_dx` of a lower start of another seed at its grid point, or of a converged
    earlier row there that is no higher, is the same minimum and is not run.

    Returns
    -------
    tuple (dict, numpy.ndarray, numpy.ndarray, numpy.ndarray)
        The rows (as a row table, with X0), their start chi2, the profile before the branches at each row's
        grid point, and the seed number of each row.
    """
    s, objective, parameters = self.specs, self.objective, self.parameters
    D, npts, conv = len(parameters), s["npts"], self.converged(T)[0]
    earlier = T["KIND"] < 2
    theta_seed = parameters.theta(T["BASE"], T["FREE"], T["X"])[[c for _, c in seeds]]
    H_seed, captured = None, [None] * len(seeds)
    if s["br_lr"]:
        try:
            everything = np.arange(D)[None]
            lo, hi = parameters.scaled_box(everything[0])
            x_seed = np.clip((theta_seed - parameters.ref) / parameters.scale, lo, hi)
            H_seed = np.empty((len(seeds), D, D))
            for k in range(len(seeds)):                 # one seed per call: the joint fit's program
                theta = parameters.theta(parameters.ref[None], everything, x_seed[k:k + 1])
                _, _, H_seed[k:k + 1], captured[k] = objective.gauss_newton(theta, everything, capture=True)
        except Exception as error:                       # a start heuristic must not stop the run
            log(f"[branches] curvature at the seeds failed ({error!r}); seed-value starts only")
            H_seed, captured = None, [None] * len(seeds)
    rows, seed, x_seed0, x_lr = [], [], [], []
    for k, (p, c) in enumerate(seeds):
        for j in range(npts):
            b = int(np.where((T["POI"] == p) & (T["J"] == j) & (T["KIND"] == 0))[0][0])
            f, lo, hi = T["FREE"][b], T["XLO"][b], T["XHI"][b]
            rows.append(b)
            seed.append(k)
            x_seed0.append(np.clip(T["X"][c], lo, hi))
            if H_seed is not None and np.isfinite(H_seed[k]).all():
                xs = (theta_seed[k] - parameters.ref) / parameters.scale
                shift = np.linalg.lstsq(H_seed[k][np.ix_(f, f)],
                                        H_seed[k][f, p] * (T["PV"][b] - theta_seed[k][p]) / parameters.scale[p], rcond=None)[0]
                x_lr.append(np.clip(xs[f] - shift, lo, hi))
            else:
                x_lr.append(x_seed0[-1])
    rows, seed, x0, x_lr = np.array(rows), np.array(seed), np.array(x_seed0), np.array(x_lr)
    R = {k: T[k][rows] for k in ("BASE", "FREE", "XLO", "XHI", "POI", "J", "PV")}
    ceiling = np.array([T["F"][(T["POI"] == p) & (T["J"] == j) & earlier].min() for p, j in zip(R["POI"], R["J"])])
    F0 = None
    if H_seed is not None:
        candidates, labels = [x0, x_lr], ["seed values", "linear response from the seed"]
        if objective.nonlinear_stage and s["warm_surrogate"] and any(c is not None for c in captured):
            x_sur = x_lr.copy()
            for k, cap in enumerate(captured):
                r = np.where(seed == k)[0]
                if cap is not None and len(r):
                    fitted = self._surrogate(cap, R["BASE"][r], R["FREE"][r], R["XLO"][r], R["XHI"][r], x_lr[r], "[branches]")
                    x_sur[r] = x_sur[r] if fitted is None else fitted
            candidates, labels = candidates + [x_sur], labels + ["surrogate"]
        x0, F0, _ = self._best_start(R["BASE"], R["FREE"], candidates, labels, "[branches]")
        log(f"[branches] start chi2 above the profile: median {np.median(F0 - ceiling):.2f}")
    if F0 is None:
        F0 = objective.values(parameters.theta(R["BASE"], R["FREE"], x0))[0]
    keep, n_seed, n_earlier = np.ones(len(x0), bool), 0, 0
    for p, j in sorted(set(zip(R["POI"].tolist(), R["J"].tolist()))):
        r = np.where((R["POI"] == p) & (R["J"] == j))[0]
        there = np.where((T["POI"] == p) & (T["J"] == j) & earlier & conv)[0]
        kept = []
        for b in r[np.argsort(F0[r], kind="stable")]:
            if any(np.abs(x0[k] - x0[b]).max() <= s["br_dx"] for k in kept):
                keep[b], n_seed = False, n_seed + 1
            elif any(T["F"][k] <= F0[b] and np.abs(T["X"][k] - x0[b]).max() <= s["br_dx"] for k in there):
                keep[b], n_earlier = False, n_earlier + 1
            else:
                kept.append(b)
    log(f"[branches] {int(keep.sum())} of {len(x0)} rows run ({n_seed} duplicate a lower start of another seed, "
        f"{n_earlier} a converged earlier row that is no higher; br_dx {s['br_dx']:g})")
    R = {k: a[keep] for k, a in R.items()} | {"X0": x0[keep]}
    return R, F0[keep], ceiling[keep], seed[keep]


def _branches(self, T, pois_idx, grids, barriers):
    """Flag the grid points, seed and run the branches, and append their rows to the row table (in place).
    Returns {parameter index: descriptions of its basin changes}."""
    s, names = self.specs, self.parameters.names
    flags = self._flags(T, pois_idx, barriers)
    log(f"[flags] {sum(v[0] for v in flags.values())} flagged grid points of {len(flags)}")
    for (p, j), (flag, why, minima, _) in flags.items():
        if flag:
            log(f"  [{names[p]}@{grids[p][j]:.5g}] {why}; known minima: "
                + (", ".join(f"chi2={T['F'][i]:.3f}" for i in minima) or "none"))
    seeds, jumps = self._branch_seeds(T, pois_idx, grids, self._barriers(T, pois_idx, barriers))
    if not seeds:
        log("[branches] no distinct minimum beyond the warm rows' -> no branches")
        return jumps
    conv, earlier = self.converged(T)[0], T["KIND"] < 2
    R, F0, ceiling, seed = self._branch_rows(T, seeds)
    log(f"[branches] {len(seeds)} seeds -> {len(F0)} rows: "
        + ", ".join(f"{names[p]}@{grids[p][T['J'][c]]:.5g} chi2={T['F'][c]:.3f}" for p, c in seeds))
    reference = np.where(earlier & conv)[0]
    group = T["POI"][reference] * s["npts"] + T["J"][reference]
    rivals = (R["POI"] * s["npts"] + R["J"], {int(g): T["X"][reference[group == g]] for g in np.unique(group)},
              {int(g): T["F"][reference[group == g]] for g in np.unique(group)})
    fit = self.lm_rows(R["BASE"], R["FREE"], R["XLO"], R["XHI"], R["X0"], poi=R["POI"], pv=R["PV"], maxit=s["br_maxit"],
                       tag="[branch]", ceiling=ceiling if s["br_drop"] > 0 else None, F0=F0, rivals=rivals)
    new = dict(R, KIND=np.full(len(F0), 2, int), START=seed, X=fit["X"], F=fit["F"], G=fit["G"], H=fit["H"],
               gnorm=fit["gnorm"], stalled=fit["stalled"], floor=fit["floor"])
    n_before = len(T["PV"])
    for k, v in new.items():
        T[k] = np.concatenate([T[k], np.asarray(v, dtype=T[k].dtype)])
    conv = self.converged(T)[0]
    for k, (p, c) in enumerate(seeds):
        r = n_before + np.where(seed == k)[0]
        below = T["F"][r] < ceiling[seed == k] - s["ms_dchi2"]
        log(f"  branch {k} ({names[p]}): converged {int(conv[r].sum())}/{len(r)}, dropped "
            f"{int(fit['dropped'][seed == k].sum())}, below the earlier profile at {int(below.sum())} grid points"
            + (f" (by up to {float((ceiling[seed == k] - T['F'][r]).max()):.3f})" if below.any() else ""))
    return jumps


# ---------------- output ----------------
def _write_profile(self, T, i, grid, flags, jumps):
    """Write the npz and png of one parameter's profile, and log its summary."""
    s, parameters, objective = self.specs, self.parameters, self.objective
    poi, npts = parameters.names[i], s["npts"]
    conv, at_box = self.converged(T)
    decrement = np.asarray(lm.newton_decrement_rows(T["G"], T["H"], T["X"], T["XLO"], T["XHI"]))
    rows = np.where(T["POI"] == i)[0]
    e = np.array([r[np.argmin(T["F"][r])] for r in (rows[T["J"][rows] == j] for j in range(npts))], int)   # the envelope
    chi2, bound = T["F"][e], (parameters.lo[i], parameters.hi[i])
    levels = {"1": CL1, "2": CL2, "95": CL95}
    interval, threshold = {}, {}
    for key, cl in levels.items():
        if poi in parameters.limits:                 # always a limit: the one-sided reading on that side
            lo, hi, regions, threshold[key] = limit_interval(grid, chi2, bound, cl, parameters.limits[poi])
        else:
            lo, _, hi, regions = poi_interval(grid, chi2, cl, bound)
            threshold[key] = chi2_threshold(cl)
        interval[key] = (lo, hi, regions, end_kinds(lo, hi, bound, regions))
    best = poi_interval(grid, chi2, CL1, bound)[1]
    (lo1, hi1, regions1, ends1), (lo95, hi95, _, ends95) = interval["1"], interval["95"]
    sigma_wald, vertex, misfit = wald_fit(grid, chi2)
    extra = {"basin_change": np.array(jumps, dtype="U64")}
    y = objective.stage_outputs(parameters.theta(T["BASE"][e], T["FREE"][e], T["X"][e]))
    if y is not None:                                # the stage's outputs along the profile
        outputs = objective.stage.outputs
        extra.update(stage_outputs=y, stage_names=np.array(outputs))
        log(f"[{poi}] at the best fit: " + ", ".join(f"{n} {np.interp(best, grid, y[:, k]):.6g}" for k, n in enumerate(outputs)))
        if poi in s["report_as"]:                    # the profile mapped to an output that is monotone in the parameter
            name = s["report_as"][poi]
            derived = y[:, outputs.index(name)]
            to = lambda v: float(np.interp(v, grid, derived)) if np.isfinite(v) else np.nan
            extra.update({f"derived_{name}": derived, f"sigma1_{name}": np.array([to(lo1), to(best), to(hi1)]),
                          f"cl95_{name}": np.array([to(lo95), to(hi95)])})
            log(f"[{poi}] as {name}: best {to(best):.4f}; 68% [{to(lo1):.4f},{to(hi1):.4f}]; "
                f"95% [{to(lo95):.4f},{to(hi95):.4f}]")
    minima = [flags[(i, j)][2] for j in range(npts)]
    n_minima = max(1, max(len(m) for m in minima))
    minima_x = np.full((npts, n_minima, T["X"].shape[1]), np.nan)
    minima_chi2, minima_kind = np.full((npts, n_minima), np.nan), np.full((npts, n_minima), "", dtype="U12")
    for j, found in enumerate(minima):
        for m, r in enumerate(found):
            minima_x[j, m], minima_chi2[j, m], minima_kind[j, m] = T["X"][r], T["F"][r], KINDS[T["KIND"][r]]
    flag = np.array([flags[(i, j)][0] for j in range(npts)], bool)
    eigenvalues = np.linalg.eigvalsh(T["H"][e])
    path = output_path(self.info, f"{poi}.npz")
    save_npz(path, poi=poi, run_sig=self.signature, done=True, poi_grid=grid, chi2=chi2, xstar=T["X"][e],
             theta=parameters.theta(T["BASE"][e], T["FREE"][e], T["X"][e]), names=np.array(parameters.names),
             free=np.array([n for n in parameters.names if n != poi]),
             gnorm=T["gnorm"][e], converged=conv[e], stalled=T["stalled"][e], floor=T["floor"][e], dec=decrement[e],
             at_box=at_box[e], gn_eig=eigenvalues, hess_pd=eigenvalues.min(1) > 0,
             sigma1=np.array([lo1, best, hi1]), sigma2=np.array(interval["2"][:2]), cl95=np.array([lo95, hi95]),
             thr1=threshold["1"], thr2=threshold["2"], thr95=threshold["95"],
             bound=np.array([b if np.isfinite(b) else np.nan for b in bound]),     # NaN = open
             ends1=np.array(ends1), ends2=np.array(interval["2"][3]), ends95=np.array(ends95),
             kind1=interval_kind(ends1), kind95=interval_kind(ends95), stop_reason=str(T["lock_stop"]),
             **{f"regions{key}": np.array(interval[key][2], float).reshape(-1, 2) for key in levels},
             sigma_wald=sigma_wald, wald_vertex=vertex, wald_misfit=misfit,
             n_starts=np.array([int((T["J"][rows] == j).sum()) for j in range(npts)]),
             n_minima=np.array([len(m) for m in minima]), flag=flag,
             flag_reason=np.array([flags[(i, j)][1] for j in range(npts)], dtype="U96"),
             minima_x=minima_x, minima_chi2=minima_chi2, minima_kind=minima_kind,
             rows_j=T["J"][rows], rows_kind=T["KIND"][rows], rows_start=T["START"][rows], rows_x0=T["X0"][rows],
             rows_x=T["X"][rows], rows_chi2=T["F"][rows], rows_gnorm=T["gnorm"][rows], rows_converged=conv[rows],
             rows_stalled=T["stalled"][rows], rows_floor=T["floor"][rows], rows_dec=decrement[rows],
             rows_at_box=at_box[rows], kinds=np.array(KINDS), gtol=s["gtol"], dtol=s["dtol"], **extra)
    j = int(np.nanargmin(chi2))
    warn = ""
    if (j <= 1 and grid[0] != bound[0]) or (j >= npts - 2 and grid[-1] != bound[1]):
        warn = (f"  ** CENTERING: minimum at grid index {j}, not a physical bound (raise nsig or the parameter's "
                f"grid_scale, or use mle_prepass)")
    for side, kind, end in (("lower", ends1[0], grid[0]), ("upper", ends1[1], grid[-1])):
        if kind == "open":
            warn += (f"  ** OPEN {side} 68% end: below threshold up to the grid end {end:.5g} (the data leave "
                     f"{poi} open there, or the grid is too narrow)")
    if jumps:
        warn += (f"  ** BASIN CHANGE between grid points {', '.join(jumps)}: "
                 + ("both basins reseeded (br_jump)" if s["br_jump"] > 0 else
                    "the rows on one side may be stuck in the higher basin; rerun with br_jump: 1"))

    def show(lo, hi, ends):
        end = lambda v, kind, g, sign: (f"{sign}{g:.5f} (open)" if kind == "open" else
                                        f"{v:.5f}" + (" (bound)" if kind == "bound" else ""))
        return f"[{end(lo, ends[0], grid[0], '<')}, {end(hi, ends[1], grid[-1], '>')}]"

    count = lambda mask: ", ".join(f"{k} {int((T['KIND'][mask] == n).sum())}" for n, k in enumerate(KINDS)
                                   if (T["KIND"][mask] == n).any())
    log(f"[{poi}] min chi2 {chi2[j]:.2f} at {poi}={grid[j]:.5f}; 68% {show(lo1, hi1, ends1)} ({interval_kind(ends1)}, "
        f"best {best:.5f}, at Delta chi2 {threshold['1']:.2f}); 95% {show(lo95, hi95, ends95)} "
        f"({interval_kind(ends95)}, at Delta chi2 {threshold['95']:.2f}); Wald sigma {sigma_wald:.5f} (misfit "
        f"{misfit:.2f}); converged {int(conv[e].sum())}/{int(np.isfinite(chi2).sum())} "
        f"({int((conv[e] & T['floor'][e]).sum())} on the noise floor), stalled {int(T['stalled'][e].sum())}; max "
        f"projected gradient {np.nanmax(T['gnorm'][e]):.2e}; {len(rows)} rows ({count(rows)}); flagged "
        f"{int(flag.sum())}/{npts} points; envelope from {count(e)}"
        + (f"; 68% UNION of {len(regions1)} regions {[(round(a, 5), round(b, 5)) for a, b in regions1]}"
           if len(regions1) > 1 else "") + f" -> {path}{warn}")
    plot_profile(path.replace(".npz", ".png"), poi, grid, chi2, parameters.ref[i], f"profile of {poi}",
                 rows=(T["PV"][rows], T["F"][rows], T["KIND"][rows]), regions=regions1, bound=bound, ends=ends1)


# ---------------- 2D profile ----------------
def profile_2d(self, pa, pb):
    """
    chi2 profiled over every other parameter on a 2D grid of two parameters.

    One row per grid point, started at the reference point (with `warm_lr`, at the best of it, its linear
    response and the surrogate's fit). No spread starts or branches. With `poi_slice` each task takes every
    nproc-th value of the first parameter and writes its own part; the parts together are the grid.

    Parameters
    ----------
    pa, pb : str
        The two parameters.
    """
    s, objective, parameters = self.specs, self.objective, self.parameters
    ia, ib = parameters.index(pa), parameters.index(pb)
    ga, gb = self.grid_2d(pa), self.grid_2d(pb)
    ja = np.arange(len(ga))[self.rank::self.nproc] if self._sliced else np.arange(len(ga))
    A, B = np.meshgrid(ga[ja], gb, indexing="ij")
    N, shape = A.size, A.shape
    free = np.tile([k for k in range(len(parameters)) if k not in (ia, ib)], (N, 1))
    base = np.tile(parameters.ref, (N, 1))
    base[:, ia], base[:, ib] = A.ravel(), B.ravel()
    xlo, xhi = parameters.scaled_box(free)
    log(f"[2d] {pa} x {pb}: {len(ga)} x {len(gb)} grid, this task {len(ja)} x {len(gb)} = {N} rows, "
        f"{free.shape[1]} free")
    checkpoint = self.path(f"checkpoint.lm_2d.{pa}.{pb}", per_rank=True)
    state = load_npz(checkpoint, self.signature, s["resume"])
    if state is not None and not (state["BASE"].shape == base.shape and np.allclose(state["BASE"], base)):
        state = None
    F0 = None
    if state is not None:
        log(f"[resume] 2D LM checkpoint at it{int(state['it'])} matches; continuing")
        x0 = np.array(state["X0"], float)
    else:
        x0 = np.clip(np.zeros(free.shape), xlo, xhi)
        if s["warm_lr"]:
            surrogate = objective.has_surrogate and s["warm_surrogate"]
            _, _, H, *captured = self.joint_fit(parameters.ref, 0, capture=surrogate)
            fixed = [ia, ib]
            offset = (base[:, fixed] - parameters.ref[fixed]) / parameters.scale[fixed]
            response = np.linalg.lstsq(H[np.ix_(free[0], free[0])], H[np.ix_(free[0], fixed)], rcond=None)[0]
            x_lr = np.clip(-(offset @ response.T), xlo, xhi)
            candidates, labels = [x0, x_lr], ["centre", "linear response"]
            if surrogate and captured[0] is not None:
                x_sur = self._surrogate(captured[0], base, free, xlo, xhi, x_lr, "[start]")
                if x_sur is not None:
                    candidates, labels = candidates + [x_sur], labels + ["surrogate"]
            x0, F0, _ = self._best_start(base, free, candidates, labels, "[start]")
    fit = self.lm_rows(base, free, xlo, xhi, x0, tag="[2d]", checkpoint=checkpoint, resume_state=state, F0=F0)
    conv, at_box = self.converged(dict(fit, FREE=free, XLO=xlo, XHI=xhi))
    theta = parameters.theta(base, free, fit["X"])
    on_grid = lambda v: np.asarray(v).reshape(shape + np.shape(v)[1:])
    extra = {}
    y = objective.stage_outputs(theta)
    if y is not None:
        extra.update(stage_outputs=on_grid(y), stage_names=np.array(objective.stage.outputs))
    path = self._path_2d(pa, pb)
    save_npz(path, poi=np.array([pa, pb]), run_sig=self.signature, done=True, grid_a=ga, grid_b=gb, ja=ja,
             chi2=on_grid(fit["F"]), converged=on_grid(conv), at_box=on_grid(at_box), stalled=on_grid(fit["stalled"]),
             floor=on_grid(fit["floor"]), gnorm=on_grid(fit["gnorm"]), xstar=on_grid(fit["X"]), theta=on_grid(theta),
             names=np.array(parameters.names), free=np.array([parameters.names[k] for k in free[0]]),
             bound=np.array([[b if np.isfinite(b) else np.nan for b in (parameters.lo[i], parameters.hi[i])]
                             for i in (ia, ib)]),
             stop_reason=fit["stop"], gtol=s["gtol"], dtol=s["dtol"], **extra)
    k = int(np.argmin(fit["F"]))
    log(f"[2d] {pa} x {pb}: min chi2 {fit['F'][k]:.3f} at {pa}={base[k, ia]:.5g}, {pb}={base[k, ib]:.5g}; converged "
        f"{int(conv.sum())}/{N} ({int((conv & fit['floor']).sum())} on the noise floor), stalled "
        f"{int(fit['stalled'].sum())}, held by the box {int(at_box.sum())} -> {path}")
    log(self.compile_log.summary())
    remove(checkpoint)
