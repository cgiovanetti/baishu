"""Profile likelihoods by Levenberg-Marquardt in lockstep.

A profile fixes each parameter of interest at the points of a grid and fits every other parameter at each point.
Each (parameter of interest, grid point) is a row: one optimisation, with its own free coordinates. All rows move
together: every iteration is one batched value call of the objective for the rows' candidate steps and one batched
derivative call for the rows that moved. Rows leave the batches as they converge.

    profiler = Profiler(objective, specs, output="chains/run")
    profiler.run()

The row set changes size as rows converge, start and branch, and is checkpointed as plain arrays: this bookkeeping
is on the host, in numpy. The steps themselves (`baishu.lm`) and the objective are JAX.

Rows are described by arrays with one entry per row:

    base (N, D)   physical point holding the row's fixed coordinates
    free (N, P)   indices of its free coordinates
    x    (N, P)   its free coordinates, scaled: x = (theta - ref) / scale
"""
import os
import time

import equinox as eqx
import numpy as np

from baishu import lm, profiler_helpers
from baishu.input import output_path, run_signature
from baishu.intervals import CL1, poi_interval
from baishu.objective import FAILED, Objective
from baishu.output import CompileLog, load_npz, log, save_npz

# The options that set the chi2 surface, the grids and the convergence test: two runs that differ in one of them are
# different runs, and one does not resume from the other.
SIGNATURE_KEYS = ("npts", "nsig", "xbox", "gtol", "dtol", "ms_k", "ms_npts", "ms_spread", "nuisance_maxit")


class Profiler(eqx.Module):
    """
    Profile likelihoods of an objective.

    Attributes
    ----------
    objective : Objective
        The chi2 to profile.
    specs : dict
        The options (`baishu.input.load_profile_specs`).
    info : dict
        The input of the run: its `output` prefix names the files, and its signature guards a resume.
    signature : str
        The run's signature.
    rank, nproc : int
        This task and the number of tasks of the job.
    compile_log : CompileLog
        Compile-time accounting.
    """
    objective : Objective
    specs : dict
    info : dict
    signature : str
    rank : int
    nproc : int
    compile_log : CompileLog = eqx.field(static=True)

    def __init__(self, objective, info, rank=0, nproc=1):
        """
        Parameters
        ----------
        objective : Objective
            The chi2 to profile.
        info : dict
            The input of the run, with a `profile` block (`baishu.input.update_info`).
        rank, nproc : int, optional
            This task and the number of tasks of the job, for `poi_slice`. Defaults are 0 and 1.
        """
        self.objective = objective
        self.info = info
        self.specs = specs = info["profile"]
        keys = SIGNATURE_KEYS + (("mle_prepass", "mle_maxit", "mle_sig_clip") if specs["mle_prepass"] else ())
        self.signature = run_signature(info, keys + (("npts_2d",) if specs["poi_2d"] else ()))
        self.rank, self.nproc = int(rank), int(nproc)
        self.compile_log = CompileLog()
        names = self.parameters.names
        for name in list(specs["pois"] or ()) + list(specs["poi_2d"] or ()) + list(specs["report_as"]):
            if name not in names:
                raise ValueError(f"{name!r} is not a fitted parameter; the fitted parameters are {names}")
        if specs["poi_2d"] and (len(specs["poi_2d"]) != 2 or specs["poi_2d"][0] == specs["poi_2d"][1]):
            raise ValueError(f"poi_2d needs two distinct parameters, got {specs['poi_2d']}")

    @property
    def parameters(self):
        """The parameters of the run."""
        return self.objective.parameters

    @property
    def pois(self):
        """The parameters of interest: those of the input, else every fitted parameter but the nuisances."""
        if self.specs["pois"]:
            return list(self.specs["pois"])
        return [n for n in self.parameters.names if n not in self.parameters.nuisances]

    def path(self, name, per_rank=False):
        """Path of an output file; with `per_rank`, one per task when the tasks share the work."""
        rank = f".r{self.rank}" if per_rank and self.specs["poi_slice"] else ""
        return output_path(self.info, f"{name}{rank}.npz")

    # ==================================================================
    # Levenberg-Marquardt over a set of rows
    # ==================================================================
    def lm_rows(self, base, free, xlo, xhi, x0, poi=None, pv=None, maxit=None, tag="", checkpoint=None,
                resume_state=None, extra=None, ceiling=None, F0=None, rivals=None):
        """
        Levenberg-Marquardt over a set of rows, inside each row's box.

        Each iteration tries `lm_k` dampings per active row in one batched value call and keeps the best that
        passes the gain-ratio test. Rows that moved get a new gradient; rows that did not keep theirs and raise
        their damping. A row is converged when its projected gradient is below `gtol`. A row with no accepted
        step for `stall_max` iterations is stalled, unless its Newton decrement is below `dtol`: then it sits on
        the likelihood's noise floor, which counts as converged.

        Parameters
        ----------
        base, free, xlo, xhi : array
            The rows: fixed coordinates (N, D), free coordinates (N, P) and boxes (N, P).
        x0 : array
            (N, P) starting points.
        poi, pv : array, optional
            (N,) parameter of interest and its value for each row. They group the rows into profiles for the
            interval-stability stop (`sigtol`); several rows at one value are starts of the same point, and the
            profile takes their lowest chi2.
        maxit : int, optional
            Largest number of iterations. Default: the `maxit` option.
        tag : str, optional
            Prefix of the log lines; empty for no log.
        checkpoint : str, optional
            File the state is saved to after every iteration.
        resume_state : dict, optional
            A loaded checkpoint to continue from.
        extra : array, optional
            (N,) marks the multistart rows: with `ms_wait` the interval-stability stop waits for them.
        ceiling : array, optional
            (N,) for branch rows, the profile at each row's grid point: with `br_drop`, a row stops once it can
            no longer get below it.
        F0 : array, optional
            (N,) chi2 at x0, when the caller has just computed it.
        rivals : tuple, optional
            For branch rows: (group (N,), {group: points}, {group: chi2}) of the converged rows already at each
            row's grid point. A row within `br_dx` of a lower row of its group, or of a rival that is no higher,
            is the same minimum and stops.

        Returns
        -------
        dict
            Per-row arrays X, F (chi2), G, H (at X), gnorm (largest projected gradient), stalled, floor (stopped
            on the noise floor), lam, dropped; and it, stop ("converged", "sigtol" or "maxit").
        """
        s, objective, parameters = self.specs, self.objective, self.parameters
        maxit = s["maxit"] if maxit is None else maxit
        gtol, N, P = s["gtol"], *x0.shape
        ladder = 10.0 ** (np.arange(s["lm_k"]) - 1)
        raise_lam = ladder[-1] * 10.0
        decrement = lambda r: np.asarray(lm.newton_decrement_rows(G[r], H[r], X[r], xlo[r], xhi[r]))
        if resume_state is not None:
            X, F, G, H, lam, nfail, stalled, floor = (np.array(resume_state[k]) for k in
                                                      ("X", "F", "G", "H", "lam", "nfail", "stalled", "floor"))
            it0 = int(resume_state["it"])
            log(f"  {tag} RESUME from it{it0}: min={F.min():.2f}")
        else:
            X = np.array(x0, float)
            theta = parameters.theta(base, free, X)
            F, aux = objective.values(theta) if F0 is None else (np.where(np.isfinite(F0), F0, FAILED).astype(float), None)
            _, G, H = objective.gauss_newton(theta, free, aux)
            bad = ~(np.isfinite(G).all(1) & np.isfinite(H).all((1, 2)))
            if bad.any():
                log(f"  {tag} non-finite gradient/curvature at the start of rows {np.where(bad)[0].tolist()} -> stalled")
            G, H = np.where(bad[:, None], 0.0, G), np.where(bad[:, None, None], 0.0, H)
            lam, nfail, stalled, floor, it0 = np.full(N, s["lm_lambda0"]), np.zeros(N, int), bad, np.zeros(N, bool), 0
        dropped = np.zeros(N, bool)
        gproj = np.asarray(lm.proj_grad_rows(G, X, xlo, xhi))
        active = lambda: (np.abs(gproj).max(1) > gtol) & ~stalled & ~floor & ~dropped
        groups = {} if poi is None or s["sigtol"] <= 0 else {int(p): np.where(poi == p)[0] for p in np.unique(poi)}

        def ends():                                   # each profile's 68% interval, for the interval-stability stop
            out = {}
            for p, r in groups.items():
                lo, _, hi, regions = poi_interval(*_envelope(pv[r], F[r]), CL1, (parameters.lo[p], parameters.hi[p]))
                out[p] = (lo, hi, len(regions))
            return out

        history, it, stop = [ends()], it0, "maxit"
        for it in range(it0, maxit):
            act = active()
            if not act.any():
                stop = "converged"
                break
            A = np.where(act)[0]
            cand, predicted = (np.asarray(a)[:, A] for a in lm.lm_candidates(G, H, X, xlo, xhi, lam, ladder, s["step_max"]))
            rows = np.tile(A, len(ladder))
            Fc, aux = objective.values(parameters.theta(base[rows], free[rows], cand.reshape(-1, P)))
            Fc = Fc.reshape(len(ladder), len(A))
            gain = F[A][None] - Fc
            ok = np.isfinite(Fc) & (gain > 0) & (gain >= s["lm_eta"] * predicted)
            best = np.where(ok, Fc, np.inf).argmin(0)
            took = ok.any(0)
            ia = np.where(took)[0]
            moved, failed = A[took], A[~took]
            X_old, F_old = X[moved].copy(), F[moved].copy()
            X[moved], F[moved] = cand[best[ia], ia], Fc[best[ia], ia]
            lam[moved] = np.maximum(lam[moved] * ladder[best[ia]], s["lm_lambda_min"])
            lam[failed] *= raise_lam
            nfail[moved] = 0
            nfail[failed] += 1
            if len(moved):
                _, Gm, Hm = objective.gauss_newton(parameters.theta(base[moved], free[moved], X[moved]), free[moved],
                                                   aux.take(best[ia] * len(A) + ia))
                finite = np.isfinite(Gm).all(1) & np.isfinite(Hm).all((1, 2))
                if not finite.all():                       # step back; treat as a failed step
                    back = moved[~finite]
                    log(f"  {tag} non-finite gradient at rows {back.tolist()}: step undone")
                    X[back], F[back] = X_old[~finite], F_old[~finite]
                    lam[back] *= raise_lam
                    nfail[back] += 1
                G[moved[finite]], H[moved[finite]] = Gm[finite], Hm[finite]
            new = ((nfail >= s["stall_max"]) | (lam > s["lm_lambda_max"])) & ~stalled & ~floor
            if new.any():                              # a stall with no gain left to find is on the noise floor
                r = np.where(new)[0]
                low = decrement(r) < s["dtol"]
                floor[r[low]], stalled[r[~low]] = True, True
            gproj = np.asarray(lm.proj_grad_rows(G, X, xlo, xhi))
            if ceiling is not None and s["br_drop"] > 0 and it + 1 >= s["br_drop_after"]:
                live = np.where(active())[0]
                if len(live):
                    dropped[live[F[live] - s["br_drop"] * decrement(live) > ceiling[live]]] = True
            if ceiling is not None and rivals is not None:          # each minimum of a grid point runs once
                group, rival_x, rival_f = rivals
                index = np.arange(N)
                for b in np.where(active())[0]:
                    lower = np.where((group == group[b]) & ((F < F[b]) | ((F == F[b]) & (index < b))))[0]
                    g = int(group[b])
                    near = np.concatenate([X[lower]] + ([rival_x[g][rival_f[g] <= F[b]]] if g in rival_x else []))
                    if len(near) and (np.abs(near - X[b]).max(1) <= s["br_dx"]).any():
                        dropped[b] = True
            if tag:
                log(f"  {tag} it{it}: min={F.min():.2f} ||g||max(active)={np.abs(gproj[act]).max():.2e} "
                    f"active={len(A)} moved={len(moved)} stalled={int(stalled.sum())} floor={int(floor.sum())} "
                    f"lam_med={np.median(lam[A]):.1e} " + (f"dropped={int(dropped.sum())} " if ceiling is not None else "")
                    + f"({time.strftime('%H:%M:%S')})")
            if checkpoint:
                save_npz(checkpoint, BASE=base, FREE=free, X0=x0, X=X, F=F, G=G, H=H, lam=lam, nfail=nfail,
                         stalled=stalled, floor=floor, it=it + 1, run_sig=self.signature)
            if groups and self._intervals_stable(history, ends, groups, act, moved, active() & (extra if extra is not None
                                                 and s["ms_wait"] else False), tag, it):
                stop = "sigtol"
                break
        n_active = int(active().sum())
        if stop == "maxit" and n_active == 0:                 # the last iteration finished the rows
            stop = "converged"
        if tag:
            why = {"converged": "no active row (each one converged, stalled, on the noise floor, held by the box or dropped)",
                   "sigtol": f"68% intervals stable (sigtol {s['sigtol']:.0e}) with {n_active} rows active",
                   "maxit": f"maxit {maxit} reached with {n_active} rows active"}[stop]
            log(f"  {tag} stop at it{it}: {why}")
        return dict(X=X, F=F, G=G, H=H, gnorm=np.abs(gproj).max(1), stalled=stalled, floor=floor, lam=lam, it=it,
                    stop=stop, dropped=dropped)

    def _intervals_stable(self, history, ends, groups, act, moved, waiting, tag, it):
        """The interval-stability stop: True once every profile's 68% interval ends moved by less than `sigtol`
        grid scales over `sigtol_patience` iterations. A profile with active rows that took no step stalled
        rather than converged, which restarts the window. Ends that stay off the grid do not block."""
        s, names = self.specs, self.parameters.names
        stuck = [names[p] for p, r in groups.items() if act[r].any() and not np.isin(r, moved).any()]
        if stuck:
            log(f"  {tag} no accepted step for {stuck} at it{it}; window restarted")
            history[:] = [ends()]
            return False
        history.append(ends())
        if len(history) <= s["sigtol_patience"]:
            return False
        before, now = history[-1 - s["sigtol_patience"]], history[-1]
        worst, ready, n_finite = 0.0, True, 0
        for p in groups:
            ready &= before[p][2] == now[p][2]                  # the number of regions changed
            for a, b in zip(before[p][:2], now[p][:2]):
                if np.isfinite(a) and np.isfinite(b):
                    worst, n_finite = max(worst, abs(b - a) / self.parameters.grid_scale[p]), n_finite + 1
                ready &= np.isfinite(a) == np.isfinite(b)
        if not (ready and n_finite and worst < s["sigtol"]):
            return False
        if np.any(waiting):
            log(f"  {tag} intervals stable (worst move {worst:.2e} grid scales) but {int(np.sum(waiting))} extra "
                f"starts still active -> continuing")
            return False
        log(f"  {tag} intervals stable: worst move {worst:.2e} grid scales < sigtol {s['sigtol']:.0e} over "
            f"{s['sigtol_patience']} iterations -> stop at it{it}")
        return True

    # ==================================================================
    # the joint fit and the starting points
    # ==================================================================
    def joint_fit(self, theta_start, maxit, capture=False):
        """
        Fit all parameters.

        Parameters
        ----------
        theta_start : array
            (D,) starting point.
        maxit : int
            Largest number of iterations; 0 just evaluates the curvature at `theta_start`.
        capture : bool, optional
            With maxit = 0: also return what the objective's `surrogate_start` needs.

        Returns
        -------
        tuple
            (theta, chi2, Gauss-Newton matrix (D, D) in scaled coordinates) at the result; with `capture`, a
            fourth entry.
        """
        s, objective, parameters = self.specs, self.objective, self.parameters
        D = len(parameters)
        base, free = parameters.ref[None], np.arange(D)[None]
        xlo, xhi = (a[None] for a in parameters.scaled_box(free[0]))
        x0 = np.clip((np.asarray(theta_start, float) - parameters.ref) / parameters.scale, xlo, xhi)
        if maxit == 0:
            c, _, H, *captured = objective.gauss_newton(parameters.theta(base, free, x0), free, capture=capture)
            return (parameters.theta(base, free, x0)[0], float(c[0]), H[0], *captured)
        # Start at the surrogate's fit when the true chi2 is lower there: for a best fit away from the start along
        # a direction in which the stage is far from linear.
        F0 = None
        if s["mle_surrogate"] and objective.nonlinear_stage:
            try:
                c0, _, _, captured = objective.gauss_newton(parameters.theta(base, free, x0), free, capture=True)
                xs = np.clip(objective.surrogate_start(captured, base, free, xlo, xhi, x0, nit=200, ftol=1e-4, patience=3),
                             xlo, xhi)
                fs, _ = objective.values(parameters.theta(base, free, xs))
                use = bool(np.isfinite(fs[0]) and fs[0] < c0[0])
                log(f"[mle] chi2 at the start {c0[0]:.3f}, at the surrogate's fit {fs[0]:.3f}: "
                    f"{'taken as the start' if use else 'not taken'}")
                if use:
                    x0, F0 = xs, fs
            except Exception as error:                        # a start heuristic must not stop the run
                log(f"[mle] surrogate start failed ({error!r}); starting at the centre")
        fit = self.lm_rows(base, free, xlo, xhi, x0, maxit=maxit, tag="[mle]", F0=F0)
        return parameters.theta(base, free, fit["X"])[0], float(fit["F"][0]), fit["H"][0]

    def _centre(self):
        """Where the grids are centred and how wide they are: the reference point and the grid scales, or with
        `mle_prepass` the joint fit and its Gauss-Newton errors. Returns (theta (D,), Gauss-Newton matrix there
        or None, grid scales (D,)). The joint fit is checkpointed, so that a resubmitted job places the same
        grids."""
        s, parameters = self.specs, self.parameters
        if not s["mle_prepass"]:
            return parameters.ref.copy(), None, parameters.grid_scale.copy()
        path = self.path("checkpoint.mle", per_rank=True)
        state = load_npz(path, self.signature, s["resume"])
        if state is not None:
            theta, chi2, H = np.array(state["theta"]), float(state["chi2"]), np.array(state["H"])
            log(f"[mle] resume: the joint fit from {path}")
        else:
            theta, chi2, H = self.joint_fit(parameters.ref, s["mle_maxit"])
            save_npz(path, theta=theta, chi2=chi2, H=H, run_sig=self.signature)
        # sigma_i = sqrt(2 (H^-1)_ii) in scaled coordinates, kept within [1 / mle_sig_clip, mle_sig_clip]
        ev, V = np.linalg.eigh(0.5 * (H + H.T))
        sigma = np.sqrt(np.maximum(2.0 * np.diag((V / np.maximum(ev, 1e-6)) @ V.T), 1e-12))
        grid_scale = parameters.scale * np.clip(sigma, 1.0 / s["mle_sig_clip"], s["mle_sig_clip"])
        log(f"[mle] grids centred on the joint fit (chi2 {chi2:.3f}):")
        for i, name in enumerate(parameters.names):
            log(f"[mle]   {name:>10}: ref {parameters.ref[i]:.5g} -> {theta[i]:.5g}; grid scale {grid_scale[i]:.3g}")
        return theta, H, grid_scale

    def grid(self, poi, centre, grid_scale):
        """
        The 1D grid of a parameter of interest.

        Parameters
        ----------
        poi : str
            The parameter.
        centre, grid_scale : array
            (D,) centre and unit of the grids (`_centre`).

        Returns
        -------
        numpy.ndarray
            `npts` points over the parameter's own `grid` span, or else over centre +- nsig grid scales inside
            its physical bounds: a span that crosses a bound is shifted to start on it, keeping its width (the
            points go where a one-sided limit needs them), then clipped if the bounds are narrower.
        """
        s, parameters, i = self.specs, self.parameters, self.parameters.index(poi)
        if poi in parameters.grid:
            return np.linspace(*parameters.grid[poi], s["npts"])
        lo, hi = centre[i] - s["nsig"] * grid_scale[i], centre[i] + s["nsig"] * grid_scale[i]
        if lo < parameters.lo[i]:
            lo, hi = parameters.lo[i], hi + (parameters.lo[i] - lo)
        if hi > parameters.hi[i]:
            lo, hi = lo - (hi - parameters.hi[i]), parameters.hi[i]
        return np.linspace(max(lo, parameters.lo[i]), min(hi, parameters.hi[i]), s["npts"])

    def grid_2d(self, poi):
        """One axis of a 2D grid: the parameter's `grid_2d`, [lo, hi, n] or {values: [...]}, else `npts_2d`
        points over its 1D span."""
        spec = self.parameters.grid_2d.get(poi)
        if isinstance(spec, dict):
            return np.asarray(spec["values"], float)
        if spec is not None:
            return np.linspace(float(spec[0]), float(spec[1]), int(spec[2]))
        full = self.grid(poi, self.parameters.ref, self.parameters.grid_scale)
        return np.linspace(full[0], full[-1], self.specs["npts_2d"])

    def _best_start(self, base, free, candidates, labels, tag):
        """Each row's lowest-chi2 candidate start, from one batched value call. Returns (points, their chi2, the
        chi2 of every candidate (n, N))."""
        n, N = len(candidates), len(base)
        f, _ = self.objective.values(self.parameters.theta(np.tile(base, (n, 1)), np.tile(free, (n, 1)),
                                                           np.concatenate(candidates)))
        f = np.where(np.isfinite(f), f, np.inf).reshape(n, N)
        pick, rows = np.argmin(f, axis=0), np.arange(N)
        log(f"{tag} start per row: " + ", ".join(f"{label} {int((pick == k).sum())}" for k, label in enumerate(labels))
            + f" of {N}; start chi2 median {np.median(f[pick, rows]):.1f} max {f[pick, rows].max():.1f} "
            f"({labels[0]}: median {np.median(f[0]):.1f} max {f[0][np.isfinite(f[0])].max():.1f})")
        return np.stack(candidates)[pick, rows], f[pick, rows], f

    def _surrogate(self, captured, base, free, xlo, xhi, x0, tag):
        """`surrogate_start` of the objective, or None if it fails: a start heuristic must not stop the run."""
        try:
            return np.clip(self.objective.surrogate_start(captured, base, free, xlo, xhi, x0), xlo, xhi)
        except Exception as error:
            log(f"{tag} surrogate start failed ({error!r})")
            return None

    # ==================================================================
    # which rows converged, and to what
    # ==================================================================
    def converged(self, T):
        """
        Which rows of a row table converged, and which the box holds.

        Returns
        -------
        tuple (numpy.ndarray, numpy.ndarray)
            converged: projected gradient below `gtol`, or stopped on the noise floor; not stalled and not held
            by the box. at_box: a free coordinate on a face of the optimizer's box (a physical bound is a real
            limit and never counts) with chi2 still falling outward by more than `gtol`. On a face where chi2 is
            flat outward (a direction the data leave open) the row is converged.
        """
        gtol = self.specs["gtol"]
        plo, phi = self.parameters.physical_box(T["FREE"])
        on_lo = (T["X"] <= T["XLO"] + 1e-9) & (T["XLO"] > plo)
        on_hi = (T["X"] >= T["XHI"] - 1e-9) & (T["XHI"] < phi)
        at_box = (on_lo & (T["G"] > gtol)).any(1) | (on_hi & (-T["G"] > gtol)).any(1)
        return ((T["gnorm"] < gtol) | T["floor"]) & ~at_box & ~T["stalled"], at_box

    # The phases of a run (profiler_helpers.py)
    profile_1d    = profiler_helpers.profile_1d
    profile_2d    = profiler_helpers.profile_2d
    _base_rows    = profiler_helpers._base_rows
    _first_pass   = profiler_helpers._first_pass
    _cap_spread   = profiler_helpers._cap_spread
    _summary      = profiler_helpers._summary
    _barriers     = profiler_helpers._barriers
    _flags        = profiler_helpers._flags
    _branch_seeds = profiler_helpers._branch_seeds
    _branch_rows  = profiler_helpers._branch_rows
    _branches     = profiler_helpers._branches
    _write_profile = profiler_helpers._write_profile

    @property
    def _sliced(self):
        return self.specs["poi_slice"] and self.nproc > 1

    def _path_2d(self, pa, pb):
        part = f".part{self.rank}of{self.nproc}" if self._sliced else ""
        return output_path(self.info, f"2d.{pa}.{pb}{part}.npz")

    # ==================================================================
    # the run
    # ==================================================================
    def _done(self, path):
        """Whether an output of this same run is finished. A finished output of a different setup under this
        prefix stops the run."""
        if not (self.specs["resume"] and os.path.exists(path)):
            return False
        try:
            with np.load(path, allow_pickle=True) as f:
                done, same = bool(f["done"]), str(f["run_sig"]) == self.signature
        except Exception:
            return False
        if done and not same:
            raise SystemExit(f"{path} is a finished run with a different setup (signature here {self.signature}): "
                             f"use another output prefix or move the old file")
        return done

    def run(self):
        """Run the profiles of the input: the 2D profile of `poi_2d`, or else the 1D profiles of `pois`."""
        s = self.specs
        log(f"[profile] task {self.rank}/{self.nproc}; parameters {self.parameters.names}; "
            + ", ".join(f"{k} {v}" for k, v in s.items()))
        if s["poi_2d"]:
            if self._done(self._path_2d(*s["poi_2d"])):
                log(f"[2d] resume: {self._path_2d(*s['poi_2d'])} done, skip")
            elif self._sliced or self.rank == 0:
                self.profile_2d(*s["poi_2d"])
            return
        pois = self.pois[self.rank::self.nproc] if self._sliced else (self.pois if self.rank == 0 else [])
        todo = []
        for poi in pois:
            if self._done(output_path(self.info, f"{poi}.npz")):
                log(f"[{poi}] resume: done, skip")
            else:
                todo.append(poi)
        if todo:
            self.profile_1d(todo)


def _envelope(pv, f):
    """(unique values of the parameter of interest, lowest chi2 at each): the profile of a row set with several
    starts per grid point."""
    values, inverse = np.unique(np.asarray(pv, float), return_inverse=True)
    lowest = np.full(len(values), np.inf)
    np.minimum.at(lowest, inverse, np.asarray(f, float))
    return values, lowest
