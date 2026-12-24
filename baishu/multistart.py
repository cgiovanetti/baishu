"""Telling apart the minima that several starts of one grid point converged to.

The clusters are grown greedily and their number is not known in advance, so this runs on the host with numpy,
on the handful of converged starts of one grid point.
"""
import numpy as np


def cluster_points(X, F, dx):
    """
    Greedy clusters of points by max-norm distance.

    Parameters
    ----------
    X : array
        (n, P) points.
    F : array
        (n,) their chi2. The points are visited in increasing chi2, so each cluster's representative is its
        lowest member.
    dx : float
        Largest max-norm distance from a cluster's representative.

    Returns
    -------
    tuple (numpy.ndarray, list)
        (n,) cluster label of each point, and the row index of each cluster's representative, in increasing chi2.
    """
    X, F = np.asarray(X, float), np.asarray(F, float)
    labels, reps = -np.ones(len(F), int), []
    for i in np.argsort(F, kind="stable"):
        for c, r in enumerate(reps):
            if np.abs(X[i] - X[r]).max() <= dx:
                labels[i] = c
                break
        else:
            labels[i] = len(reps)
            reps.append(int(i))
    return labels, reps


def distinct_minima(X, F, dx, dchi2, barrier=None):
    """
    Group points into distinct minima.

    The points are clustered by distance (`cluster_points`). With `barrier`, clusters are then merged when their
    chi2 agree within `dchi2` and the straight segment between their lowest points rises no more than `dchi2`
    above the higher of the two: one flat valley (a direction the data leave open) is one minimum, however far
    apart its points. Clusters whose chi2 differ by more than `dchi2` stay apart.

    Parameters
    ----------
    X : array
        (n, P) points.
    F : array
        (n,) their chi2.
    dx : float
        Clustering distance, max-norm.
    dchi2 : float
        Tolerance in chi2.
    barrier : callable, optional
        barrier(i, j) -> the rise of chi2 along the segment between points i and j above the higher end.

    Returns
    -------
    tuple (numpy.ndarray, list)
        (n,) group label of each point, and the index of each group's lowest point, groups in increasing chi2.
    """
    labels, reps = cluster_points(X, F, dx)
    if barrier is None or len(reps) < 2:
        return labels, reps
    root = list(range(len(reps)))

    def find(k):
        while root[k] != k:
            k = root[k]
        return k

    for a in range(len(reps)):
        for b in range(a + 1, len(reps)):
            if abs(F[reps[a]] - F[reps[b]]) <= dchi2 and barrier(reps[a], reps[b]) <= dchi2:
                ra, rb = find(a), find(b)
                root[max(ra, rb)] = min(ra, rb)                 # the root stays the group's lowest cluster
    groups = sorted({find(k) for k in range(len(reps))})       # (cluster reps come in increasing F)
    new = {g: n for n, g in enumerate(groups)}
    return np.array([new[find(int(k))] for k in labels]), [reps[g] for g in groups]


def flag_point(X, F, converged, stalled, dx, dchi2, barrier=None):
    """
    The multimodality flags of one grid point, from its starts.

    A point is flagged when a start stalled, when converged starts sit at distinct minima (`distinct_minima`), or
    when converged starts at the same point disagree in chi2 by more than `dchi2`.

    Parameters
    ----------
    X : array
        (n, P) end points of the starts.
    F : array
        (n,) their chi2.
    converged, stalled : array
        (n,) state of each start.
    dx, dchi2 : float
        Tolerances in distance (max-norm) and chi2.
    barrier : callable, optional
        As in `distinct_minima`. Without it every pair of converged starts more than `dx` apart counts as
        distinct.

    Returns
    -------
    tuple (bool, str, list)
        The flag, its reason, and the row indices of the distinct converged minima, lowest chi2 first.
    """
    converged, stalled = np.asarray(converged, bool), np.asarray(stalled, bool)
    X, F = np.asarray(X, float), np.asarray(F, float)
    reasons, reps = [], []
    if stalled.any():
        reasons.append(f"{int(stalled.sum())} stalled")
    c = np.where(converged)[0]
    if len(c):
        clusters, _ = cluster_points(X[c], F[c], dx)
        among_converged = None if barrier is None else (lambda a, b: barrier(int(c[a]), int(c[b])))
        _, r = distinct_minima(X[c], F[c], dx, dchi2, among_converged)
        reps = [int(c[i]) for i in r]
        if len(reps) > 1:
            why = f"{len(reps)} distinct minima (dchi2 {F[reps[-1]] - F[reps[0]]:.3f}"
            if barrier is not None:
                behind = sum(barrier(reps[0], i) > dchi2 for i in reps[1:])
                why += f"; {behind} behind a barrier, {len(reps) - 1 - behind} higher with none: a slope or plateau"
            reasons.append(why + ")")
        spread = max(float(F[c][clusters == k].max() - F[c][clusters == k].min()) for k in range(clusters.max() + 1))
        if spread > dchi2:
            reasons.append(f"chi2 spread {spread:.3f} at one point")
    return bool(reasons), "; ".join(reasons), reps
