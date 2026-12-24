"""Output of a run: checkpoints, the plot of a profile, and the compile-time log."""
import os
import threading
import time

import numpy as np
from jax import monitoring

from baishu.intervals import CL1, CL95, chi2_threshold, t_threshold, wald_fit

KINDS = ("warm", "spread", "branch")      # what a row of a 1D profile is: its `kind` indexes this


def log(message):
    """Print a line of the run log."""
    print(message, flush=True)


def save_npz(path, **arrays):
    """Write an npz in one step, so that a job killed while writing leaves the previous file."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_npz(path, signature, resume=True):
    """
    Load an npz of this run.

    Parameters
    ----------
    path : str
        The file.
    signature : str
        The run's signature (`baishu.input.run_signature`).
    resume : bool, optional
        If False, nothing is loaded.

    Returns
    -------
    dict or None
        The arrays, or None when the file is missing, unreadable or from a run with another signature.
    """
    if not (resume and os.path.exists(path)):
        return None
    try:
        with np.load(path, allow_pickle=True) as f:
            state = {k: f[k] for k in f.files}
    except Exception as error:
        print(f"[resume] could not load {path} ({error}) -> fresh start", flush=True)
        return None
    if str(state.pop("run_sig", "")) != signature:
        print(f"[resume] {path} is from a different setup -> not used", flush=True)
        return None
    return state


def remove(path):
    """Delete a file if it is there."""
    try:
        os.remove(path)
    except OSError:
        pass


def rss_gb():
    """Resident memory of this process in GB (NaN where /proc is not available)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return float("nan")


class CompileLog:
    """
    Compile-time accounting from JAX's monitoring events, summed over all threads of the process.

    `backend_s` covers every XLA compile request, a persistent-cache retrieval included; `retrieval_s` is the
    retrieval part. A compile or trace longer than `log_s` seconds is logged when it happens.
    """

    def __init__(self, log_s=20.0):
        self.log_s = log_s
        self.lock = threading.Lock()
        self.totals = {"backend_s": 0.0, "requests": 0, "retrieval_s": 0.0, "hits": 0, "misses": 0, "trace_s": 0.0,
                       "lower_s": 0.0}
        monitoring.register_event_duration_secs_listener(self._on_duration)
        monitoring.register_event_listener(self._on_event)

    def _on_duration(self, event, duration, **kwargs):
        key = {"/jax/core/compile/backend_compile_duration": "backend_s",
               "/jax/compilation_cache/cache_retrieval_time_sec": "retrieval_s",
               "/jax/core/compile/jaxpr_trace_duration": "trace_s",
               "/jax/core/compile/jaxpr_to_mlir_module_duration": "lower_s"}.get(event)
        if key in ("backend_s", "trace_s") and duration >= self.log_s:
            print(f"[compile] {'XLA' if key == 'backend_s' else 'trace'} {kwargs.get('fun_name', '?')} {duration:.0f}s "
                  f"({time.strftime('%H:%M:%S')})", flush=True)
        if key is not None:
            with self.lock:
                self.totals[key] += float(duration)
                self.totals["requests"] += key == "backend_s"

    def _on_event(self, event, **kwargs):
        key = {"/jax/compilation_cache/cache_hits": "hits", "/jax/compilation_cache/cache_misses": "misses"}.get(event)
        if key is not None:
            with self.lock:
                self.totals[key] += 1

    def summary(self):
        """One line with the totals so far."""
        with self.lock:
            c = dict(self.totals)
        return (f"[compile] {c['requests']} XLA compile requests {c['backend_s']:.0f}s (persistent-cache hits "
                f"{c['hits']}, retrieval {c['retrieval_s']:.0f}s; misses {c['misses']}, so compiling "
                f"~{c['backend_s'] - c['retrieval_s']:.0f}s); tracing {c['trace_s']:.0f}s, lowering {c['lower_s']:.0f}s; "
                f"cache {os.environ.get('JAX_COMPILATION_CACHE_DIR', '-')}")


def plot_profile(path, poi, grid, chi2, ref, title, rows=None, regions=None, bound=(-np.inf, np.inf), ends=None):
    """
    Plot the Delta chi2 of a 1D profile.

    Parameters
    ----------
    path : str
        The png to write.
    poi : str
        The parameter.
    grid, chi2 : array
        The profile.
    ref : float
        The parameter's reference value, drawn as a dotted line.
    title : str
        Title of the plot.
    rows : tuple, optional
        (values, chi2, kind) of every row of the profile: the end points of the starts and branches above the
        profile are drawn too.
    regions : list, optional
        The 68% regions, shaded when there are several.
    bound : tuple, optional
        Physical bounds of the parameter. Next to one the thresholds drawn are the boundary-aware ones.
    ends : tuple, optional
        `end_kinds` of the 68% interval: an open end gets an arrow off the grid.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        lowest = np.nanmin(chi2)
        delta = chi2 - lowest
        fig, ax = plt.subplots(figsize=(6, 4.3))
        if rows is not None:
            pv, f, kind = rows
            envelope = np.interp(pv, grid, chi2)
            for k, (marker, color, label) in enumerate((("s", "0.65", "warm start"), ("^", "0.65", "spread start"),
                                                        ("+", "tab:purple", "branch"))):
                above = (kind == k) & (f > envelope + 1e-9)
                if above.any():
                    ax.scatter(pv[above], f[above] - lowest, s=16, marker=marker, c=color, label=label, zorder=2)
        ax.plot(grid, delta, "o-", label="profile (lower envelope)", zorder=3)
        if regions is not None and len(regions) > 1:
            for a, b in regions:
                ax.axvspan(grid[0] if not np.isfinite(a) else a, grid[-1] if not np.isfinite(b) else b,
                           color="g", alpha=0.08)
        xs = np.linspace(grid.min(), grid.max(), 400)
        sigma = wald_fit(grid, chi2)[0]
        best = grid[int(np.nanargmin(chi2))]
        near = [(abs(best - b), sign * (xs - b)) for b, sign in ((bound[0], 1), (bound[1], -1)) if np.isfinite(b)]
        for cl, color, label in ((CL1, "g", "68%"), (CL95, "orange", "95%")):
            threshold = np.full_like(xs, chi2_threshold(cl))
            if near and np.isfinite(sigma):
                threshold = np.asarray(t_threshold(cl, min(near, key=lambda t: t[0])[1] / sigma))
            ax.plot(xs, threshold, "--", lw=0.8, color=color, label=f"{label} threshold")
        for b in bound:
            if np.isfinite(b):
                ax.axvline(b, color="k", lw=1.0, label="physical bound")
        if ends is not None:
            thr1 = chi2_threshold(CL1)
            for kind, x0, direction in ((ends[0], grid[0], -1), (ends[1], grid[-1], 1)):
                if kind == "open":
                    width = 0.08 * (grid[-1] - grid[0])
                    ax.annotate("", xy=(x0 + direction * width, 0.5 * thr1), xytext=(x0, 0.5 * thr1),
                                arrowprops=dict(arrowstyle="->", color="g", lw=1.2))
                    ax.text(x0, 0.62 * thr1, "68% open", color="g", fontsize=7, ha="right" if direction < 0 else "left")
            ax.set_xlim(grid[0] - 0.1 * (grid[-1] - grid[0]), grid[-1] + 0.1 * (grid[-1] - grid[0]))
        ax.axvline(ref, ls=":", color="gray", lw=0.8, label=f"reference {poi}")
        ax.set_xlabel(poi)
        ax.set_ylabel(r"$\Delta\chi^2$ (profiled)")
        top = max(10, float(np.nanmax(delta)) * 1.05)
        if rows is not None and np.isfinite(rows[1]).any():    # show the other rows too, within reason
            top = max(top, min(float(np.nanmax(rows[1])) - lowest, 30.0) * 1.05)
        ax.set_ylim(0, top)
        ax.legend(fontsize=7)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
    except Exception as error:
        print(f"[{poi}] plot skipped: {error}", flush=True)
