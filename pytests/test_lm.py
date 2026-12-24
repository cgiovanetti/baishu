"""The Levenberg-Marquardt kernels (baishu.lm) against plain numpy references, and the interval thresholds. CPU."""
import numpy as np
import pytest
from scipy.stats import chi2 as chi2_dist

from baishu import lm
from baishu.intervals import CL1, CL95, chi2_threshold, poi_interval, t_threshold


def held(g, x, xlo, xhi):
    return ((x <= xlo + 1e-9) & (g > 0)) | ((x >= xhi - 1e-9) & (g < 0))


def lm_step_reference(g, H, x, xlo, xhi, lam, step_max):
    F = np.where(~held(g, x, xlo, xhi))[0]
    d = np.zeros_like(x)
    if len(F):
        Hf = H[np.ix_(F, F)]
        dg = np.maximum(np.diag(Hf), 1e-6 * max(np.max(np.diag(Hf)), 1e-12))
        for _ in range(30):
            try:
                L = np.linalg.cholesky(Hf + lam * np.diag(dg))
                break
            except np.linalg.LinAlgError:
                lam = max(lam, 1e-6) * 10.0
        else:
            L = np.diag(np.sqrt(dg * lam))
        d[F] = -np.linalg.solve(L.T, np.linalg.solve(L, g[F]))
    if np.abs(d).max() > step_max:
        d *= step_max / np.abs(d).max()
    d = np.clip(x + d, xlo, xhi) - x
    return d, -(g @ d + 0.5 * d @ H @ d)


def newton_decrement_reference(g, H, x, xlo, xhi):
    F = np.where(~held(g, x, xlo, xhi))[0]
    if not len(F):
        return 0.0
    ev, V = np.linalg.eigh(0.5 * (H[np.ix_(F, F)] + H[np.ix_(F, F)].T))
    ev = np.maximum(ev, 1e-12 * max(float(ev.max()), 1e-300))
    return float(0.5 * np.sum((V.T @ g[F]) ** 2 / ev))


def spread_starts_reference(x0, H, lo, hi, K, spread, eig_floor=1e-6):
    ev, V = np.linalg.eigh(0.5 * (H + H.T))
    ev = np.maximum(ev, eig_floor)
    out = np.empty((K, len(x0)))
    for k in range(K):
        j = (k // 2) % len(ev)
        step = (1.0 if k % 2 == 0 else -1.0) * spread * np.sqrt(2.0 / ev[j]) * V[:, j]
        t = 1.0
        for s, a, b, c in zip(step, x0, lo, hi):
            if s > 0 and a + s > c:
                t = min(t, (c - a) / s)
            elif s < 0 and a + s < b:
                t = min(t, (b - a) / s)
        out[k] = np.clip(x0 + max(t, 0.0) * step, lo, hi)
    return out


def rows(seed, N=40, P=7):
    """Random rows: positive-definite, indefinite and zero matrices, some coordinates on a bound."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, P, P))
    H = np.einsum("nij,nkj->nik", A, A)
    H[::5] = 0.5 * (A[::5] + np.swapaxes(A[::5], 1, 2))      # indefinite
    H[3] = 0.0
    G = rng.standard_normal((N, P)) * 3
    G[3] = 0.0
    X = rng.uniform(-1, 1, (N, P))
    XLO, XHI = np.full((N, P), -1.0), np.full((N, P), 1.0)
    on = rng.random((N, P)) < 0.25
    X = np.where(on, np.where(G > 0, XLO, XHI), X)             # held where the gradient pushes out
    X[::7] = np.where(on[::7], np.where(G[::7] > 0, XHI[::7], XLO[::7]), X[::7])    # on a bound, pushed inward
    X[11] = np.where(G[11] > 0, XLO[11], XHI[11])              # every coordinate held
    return G, H, X, XLO, XHI, rng


@pytest.mark.parametrize("seed", [0, 1])
def test_lm_candidates(seed):
    G, H, X, XLO, XHI, rng = rows(seed)
    lam, ladder = 10.0 ** rng.uniform(-6, 2, len(X)), 10.0 ** (np.arange(4) - 1)
    cand, predicted = (np.asarray(a) for a in lm.lm_candidates(G, H, X, XLO, XHI, lam, ladder, 1.0))
    for k, f in enumerate(ladder):
        for b in range(len(X)):
            d, p = lm_step_reference(G[b], H[b], X[b], XLO[b], XHI[b], lam[b] * f, 1.0)
            np.testing.assert_allclose(cand[k, b], X[b] + d, rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(predicted[k, b], p, rtol=1e-7, atol=1e-9)


def test_newton_decrement_and_projection():
    G, H, X, XLO, XHI, _ = rows(2)
    H = np.einsum("nij,nkj->nik", H, H)                        # positive semi-definite, as a Gauss-Newton matrix is
    dec = np.asarray(lm.newton_decrement_rows(G, H, X, XLO, XHI))
    ref = np.array([newton_decrement_reference(G[b], H[b], X[b], XLO[b], XHI[b]) for b in range(len(X))])
    np.testing.assert_allclose(dec, ref, rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(lm.proj_grad_rows(G, X, XLO, XHI)), np.where(held(G, X, XLO, XHI), 0.0, G))


def test_spread_starts():
    G, H, X, XLO, XHI, _ = rows(3)
    H = np.einsum("nij,nkj->nik", H, H) + 1e-3 * np.eye(H.shape[1])
    X = np.clip(X, -0.9, 0.9)
    out = np.asarray(lm.spread_starts_rows(X, H, XLO, XHI, 3, 2.0))
    for b in range(len(X)):
        ref = spread_starts_reference(X[b], H[b], XLO[b], XHI[b], 3, 2.0)
        for k in range(3):                                      # an eigenvector's sign is arbitrary
            mirrored = spread_starts_reference(X[b], H[b], XLO[b], XHI[b], 3, -2.0)[k]
            assert np.allclose(out[b, k], ref[k], atol=1e-8) or np.allclose(out[b, k], mirrored, atol=1e-8)


def test_thresholds():
    for cl in (CL1, CL95):
        assert abs(chi2_threshold(cl) - chi2_dist.ppf(cl, 1)) < 1e-10
        assert abs(chi2_threshold(cl, one_sided=True) - chi2_dist.ppf(2 * cl - 1, 1)) < 1e-10
        t = np.asarray(t_threshold(cl, np.array([0.0, 0.3, 1.0, 5.0])))
        assert abs(t[0] - chi2_dist.ppf(2 * cl - 1, 1)) < 1e-8     # at the bound: one-sided
        assert abs(t[-1] - chi2_dist.ppf(cl, 1)) < 1e-8            # far from it: two-sided
        assert np.all(np.diff(t) >= 0)


def test_gaussian_interval():
    x = np.linspace(-3, 3, 25)
    lo, best, hi, regions = poi_interval(x, 7.0 + x ** 2, CL1)
    assert abs(lo + 1) < 2e-2 and abs(hi - 1) < 2e-2 and abs(best) < 1e-12 and len(regions) == 1
    # best fit on the bound: the unified interval of an observation at the bound, [0, 1.96 sigma] at 95%
    lo, _, hi, _ = poi_interval(x[12:], 7.0 + x[12:] ** 2, CL95, bound=(0.0, np.inf))
    assert lo == 0.0 and abs(hi - np.sqrt(chi2_dist.ppf(0.95, 1))) < 3e-2
