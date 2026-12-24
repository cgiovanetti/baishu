"""Confidence intervals from a profile.

A profile is a few tens of points (x, chi2), and its intervals are a variable number of regions, so they are read
on the host with numpy; only the thresholds are computed with JAX.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtr, ndtri

jax.config.update("jax_enable_x64", True)

CL1, CL2, CL95 = 0.682689492137, 0.954499736104, 0.95


def chi2_threshold(cl, one_sided=False):
    """
    Delta chi2 at confidence level `cl` for one parameter.

    Parameters
    ----------
    cl : float
        Confidence level.
    one_sided : bool, optional
        If True, the threshold of a one-sided limit, Phi^-1(cl)^2 (2.71 at 95%). Default is the two-sided chi2
        quantile with one degree of freedom (1 at 68.27%, 3.84 at 95%).

    Returns
    -------
    float
    """
    return float(ndtri(cl if one_sided else 0.5 * (1.0 + cl)) ** 2)


@jax.jit
def t_threshold(cl, d):
    """
    Asymptotic critical value of the boundary-aware statistic t~ (Cowan, Cranmer, Gross & Vitells 2011,
    arXiv:1007.1727).

    Its distribution is F(t) = 2 Phi(sqrt t) - 1 for t <= d^2 and Phi(sqrt t) + Phi((t + d^2) / (2 d)) - 1 beyond.
    Far from the bound the critical value is the chi2 quantile with one degree of freedom; at the bound, the
    one-sided Phi^-1(cl)^2.

    Parameters
    ----------
    cl : float
        Confidence level.
    d : Array
        Distance of each tested value from the physical bound, in Wald sigmas (>= 0).

    Returns
    -------
    Array
        The critical value at each tested value.
    """
    d = jnp.maximum(jnp.asarray(d, float), 0.0)
    q = ndtri(0.5 * (1.0 + cl)) ** 2

    def bisect(_, bracket):                 # F(d^2) < cl <= F(q): bisect the second branch
        lo, hi = bracket
        t = 0.5 * (lo + hi)
        F = ndtr(jnp.sqrt(t)) + ndtr((t + d ** 2) / jnp.maximum(2 * d, 1e-300)) - 1.0
        return jnp.where(F < cl, t, lo), jnp.where(F < cl, hi, t)

    lo, hi = jax.lax.fori_loop(0, 80, bisect, (d ** 2, jnp.full_like(d, q)))
    return jnp.where(d ** 2 >= q, q, 0.5 * (lo + hi))


def profile_curve(x, y):
    """
    The profile as a curve for reading intervals.

    Parameters
    ----------
    x, y : array
        The grid and the profiled chi2.

    Returns
    -------
    tuple (numpy.ndarray, numpy.ndarray) or None
        The finite points sorted in x, and their Delta chi2 from the lowest one; None with fewer than 4. No
        smoothing: intervals are read by linear interpolation between the points, since a profile can have a kink
        at its best fit that a polynomial would round off.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    finite = np.isfinite(y)
    if finite.sum() < 4:
        return None
    x, y = x[finite], y[finite]
    order = np.argsort(x)
    return x[order], y[order] - y.min()


def wald_fit(x, y):
    """
    Parabola a (x - m)^2 + c through the points of a profile within Delta chi2 <= 4 of its minimum.

    Parameters
    ----------
    x, y : array
        The grid and the profiled chi2.

    Returns
    -------
    tuple (float, float, float)
        The Wald sigma 1 / sqrt(a), the vertex m, and the largest misfit of the parabola on those points (in
        Delta chi2; large means the profile is far from Gaussian). NaNs when no upward parabola fits.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    finite = np.isfinite(y)
    x, y = x[finite], y[finite]
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    d = y - y.min()
    sel = d <= 4.0
    if sel.sum() < 3:
        sel = np.argsort(d)[:3]
    a, b, c = np.polyfit(x[sel], y[sel], 2)
    if not a > 0:
        return np.nan, np.nan, np.nan
    return 1.0 / np.sqrt(a), -b / (2 * a), float(np.max(np.abs(np.polyval([a, b, c], x[sel]) - y[sel])))


def union_regions(xs, ys, thr, bound=(np.nan, np.nan)):
    """
    Connected regions where a curve lies below a threshold.

    Parameters
    ----------
    xs, ys : array
        The curve, xs ascending.
    thr : float or array
        The threshold, a scalar or an array on xs.
    bound : tuple, optional
        Physical bounds (lo, hi) of x.

    Returns
    -------
    list of tuple
        The regions (lo, hi) in increasing x, their ends linearly interpolated at the threshold crossings. An end
        on the curve's edge is NaN (not reached within the curve) unless that edge is the physical bound.
    """
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    thr = np.broadcast_to(np.asarray(thr, float), xs.shape)
    inside = ys <= thr
    if not inside.any():
        return []
    f = ys - thr
    step = np.diff(inside.astype(int))
    starts, ends = np.where(step == 1)[0] + 1, np.where(step == -1)[0]
    if inside[0]:
        starts = np.r_[0, starts]
    if inside[-1]:
        ends = np.r_[ends, len(xs) - 1]
    blo, bhi = (np.nan if b is None else float(b) for b in bound)
    cross = lambda a, b: xs[a] + (xs[b] - xs[a]) * (-f[a]) / (f[b] - f[a] + 1e-300)     # inside at a, outside at b
    on_bound = lambda x, b: np.isfinite(b) and abs(x - b) < 1e-12 * max(1.0, abs(b))
    regions = []
    for a, b in zip(starts, ends):
        lo = cross(a, a - 1) if a > 0 else (xs[0] if on_bound(xs[0], blo) else np.nan)
        hi = cross(b, b + 1) if b < len(xs) - 1 else (xs[-1] if on_bound(xs[-1], bhi) else np.nan)
        regions.append((float(lo), float(hi)))
    return regions


def poi_interval(x, y, cl, bound=(-np.inf, np.inf), one_sided=False):
    """
    Confidence interval of a parameter from its profile.

    With no physical bound the threshold is the chi2 quantile with one degree of freedom. With one, it is
    `t_threshold` at each tested value (sigma from `wald_fit`, distance from the bound nearer the best fit), so
    the interval becomes a one-sided limit by itself when the data sit near the bound.

    Parameters
    ----------
    x, y : array
        The grid and the profiled chi2.
    cl : float
        Confidence level.
    bound : tuple, optional
        Physical bounds (lo, hi) of the parameter; -+inf where open.
    one_sided : bool, optional
        If True, use the flat one-sided threshold, for a result reported as a limit (`limit_interval`).

    Returns
    -------
    tuple (float, float, float, list)
        (lo, best, hi, regions). `regions` is the union of the regions below threshold, as (lo, hi) in increasing
        x (one for a unimodal profile); lo and hi are the outer ends of that union. An end equal to the bound is
        a one-sided limit; NaN means below threshold up to the grid end (`end_kinds`). NaNs and an empty list
        without a profile.
    """
    curve = profile_curve(x, y)
    if curve is None:
        return np.nan, np.nan, np.nan, []
    xs, ys = curve
    best = xs[int(np.argmin(ys))]
    thr = np.full_like(xs, chi2_threshold(cl, one_sided))
    blo, bhi = (float(b) for b in bound)
    sigma = wald_fit(x, y)[0]
    near = [(d, dist) for d, dist in (((best - blo) / sigma, xs - blo), ((bhi - best) / sigma, bhi - xs))
            if np.isfinite(d)]
    if near and not one_sided:
        thr = np.asarray(t_threshold(cl, min(near, key=lambda t: t[0])[1] / sigma))
    regions = union_regions(xs, ys, thr, (blo, bhi))     # non-empty: ys = 0 <= thr at the minimum
    return regions[0][0], best, regions[-1][1], regions


def limit_interval(x, y, bound, cl, side):
    """
    One-sided limit of a parameter that is reported as a limit whatever the data show.

    The one-sided test of Cowan, Cranmer, Gross & Vitells 2011 (arXiv:1007.1727, q_mu): the crossing on `side` at
    the one-sided threshold Phi^-1(cl)^2; the other end is open, whatever the profile does there. The choice must
    be made before looking at the data: switching between one- and two-sided readings afterwards would be
    flip-flopping (Feldman & Cousins 1998, arXiv:physics/9711021).

    Parameters
    ----------
    x, y : array
        The grid and the profiled chi2.
    bound : tuple
        Physical bounds (lo, hi) of the parameter.
    cl : float
        Confidence level.
    side : str
        "lower" or "upper".

    Returns
    -------
    tuple (float, float, list, float)
        (lo, hi, regions, threshold), the open end NaN.
    """
    threshold = chi2_threshold(cl, one_sided=True)
    lo, _, hi, regions = poi_interval(x, y, cl, bound, one_sided=True)
    if not regions:
        return lo, hi, regions, threshold
    if side == "lower":
        return regions[0][0], np.nan, [(regions[0][0], np.nan)], threshold
    return np.nan, regions[-1][1], [(np.nan, regions[-1][1])], threshold


def end_kinds(lo, hi, bound, regions):
    """
    What each end of an interval from `poi_interval` is.

    Returns
    -------
    tuple (str, str)
        'crossing', 'bound' (a one-sided limit at the physical bound) or 'open' (below threshold up to the grid
        end: the data leave the parameter open there, or the grid is too narrow) for each end; ('none', 'none')
        without a profile.
    """
    if not regions:
        return "none", "none"
    kind = lambda v, b: "open" if not np.isfinite(v) else ("bound" if v == b else "crossing")
    return kind(lo, float(bound[0])), kind(hi, float(bound[1]))


def interval_kind(ends):
    """'two-sided', 'upper limit' (no lower crossing), 'lower limit' (no upper crossing), 'unconstrained' or
    'none', from `end_kinds`."""
    lo, hi = ends
    if lo == "none":
        return "none"
    return {(True, True): "two-sided", (False, True): "upper limit", (True, False): "lower limit",
            (False, False): "unconstrained"}[(lo == "crossing", hi == "crossing")]
