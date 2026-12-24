"""The projected Levenberg-Marquardt step and its convergence measures, for one row and for a set of rows.

Coordinates are scaled, x = (theta - ref) / scale, and H is d2chi2/dx2 there (the Gauss-Newton matrix), so one
profile sigma along an eigenvector v_k of H is sqrt(2 / lambda_k).
"""
import equinox as eqx
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

AT_BOUND = 1e-9      # a coordinate within this of a bound is on it


def held(g, x, xlo, xhi):
    """Coordinates on a bound whose gradient pushes out of the box: the step leaves them where they are."""
    return ((x <= xlo + AT_BOUND) & (g > 0)) | ((x >= xhi - AT_BOUND) & (g < 0))


def proj_grad(g, x, xlo, xhi):
    """
    Projected gradient (the KKT residual).

    Parameters
    ----------
    g : Array
        Gradient.
    x : Array
        Point.
    xlo, xhi : Array
        The box.

    Returns
    -------
    Array
        The gradient with the components that push into an active bound set to zero.
    """
    return jnp.where(held(g, x, xlo, xhi), 0.0, g)


def lm_step(g, H, x, xlo, xhi, lam, step_max):
    """
    One projected Levenberg-Marquardt step.

    Solves (H + lam diag(H)) d = -g on the coordinates not held at a bound, caps the step at `step_max`
    (max-norm) and projects it into the box. `lam` is raised tenfold, up to 30 times, until the damped matrix is
    positive definite.

    Parameters
    ----------
    g : Array
        (P,) gradient.
    H : Array
        (P, P) Gauss-Newton matrix.
    x : Array
        (P,) point.
    xlo, xhi : Array
        (P,) the box.
    lam : float
        Damping.
    step_max : float
        Largest step, max-norm.

    Returns
    -------
    tuple (Array, float)
        The step d and the chi2 drop the Gauss-Newton model predicts for it.
    """
    free = ~held(g, x, xlo, xhi)
    diag = jnp.diag(H)
    largest = jnp.max(jnp.where(free, diag, -jnp.inf))
    dg = jnp.maximum(diag, 1e-6 * jnp.maximum(largest, 1e-12))
    eye = jnp.eye(x.shape[0], dtype=H.dtype)
    block = free[:, None] & free[None, :]
    cholesky = lambda lam: jnp.linalg.cholesky(jnp.where(block, H + lam * jnp.diag(dg), eye))
    failed = lambda L: ~jnp.all(jnp.isfinite(L))

    def raise_lam(state):
        tries, lam, _ = state
        lam = jnp.maximum(lam, 1e-6) * 10.0
        return tries + 1, lam, jnp.where(tries + 1 < 30, cholesky(lam), jnp.nan)

    lam = jnp.asarray(lam, H.dtype)
    _, lam, L = jax.lax.while_loop(lambda s: (s[0] < 30) & failed(s[2]), raise_lam,
                                    (jnp.asarray(0), lam, cholesky(lam)))
    L = jnp.where(failed(L), jnp.diag(jnp.where(free, jnp.sqrt(dg * lam), 1.0)), L)
    d = -jax.scipy.linalg.cho_solve((L, True), jnp.where(free, g, 0.0))
    d = jnp.where(free, d, 0.0)
    largest = jnp.max(jnp.abs(d))
    d = jnp.where(largest > step_max, d * step_max / jnp.where(largest > 0, largest, 1.0), d)
    d = jnp.clip(x + d, xlo, xhi) - x
    return d, -(g @ d + 0.5 * d @ H @ d)


def newton_decrement(g, H, x, xlo, xhi):
    """
    The chi2 drop the Gauss-Newton model predicts from x to its minimum.

    0.5 g^T H^-1 g on the coordinates not held at a bound: how far above its optimum the row still sits.
    Unlike max|g| it weighs each gradient component by the curvature along it, so a gradient along a stiff
    direction, worth almost no chi2, does not keep a row running. Eigenvalues are floored at 1e-12 x the largest.

    Parameters
    ----------
    g : Array
        (P,) gradient.
    H : Array
        (P, P) Gauss-Newton matrix (positive semi-definite).
    x : Array
        (P,) point.
    xlo, xhi : Array
        (P,) the box.

    Returns
    -------
    float
    """
    free = ~held(g, x, xlo, xhi)
    Hf = jnp.where(free[:, None] & free[None, :], 0.5 * (H + H.T), 0.0)
    ev, V = jnp.linalg.eigh(Hf)
    ev = jnp.maximum(ev, jnp.maximum(1e-12 * jnp.max(ev), 1e-300))     # (XLA flushes denormals to zero)
    gi = V.T @ jnp.where(free, g, 0.0)
    return 0.5 * jnp.sum(gi ** 2 / ev)


@eqx.filter_jit
def proj_grad_rows(G, X, XLO, XHI):
    """`proj_grad` of every row: G, X, XLO, XHI (N, P)."""
    return proj_grad(G, X, XLO, XHI)


@eqx.filter_jit
def lm_candidates(G, H, X, XLO, XHI, lam, ladder, step_max):
    """
    Candidate points of every row, one per damping of a ladder.

    Parameters
    ----------
    G : Array
        (N, P) gradients.
    H : Array
        (N, P, P) Gauss-Newton matrices.
    X : Array
        (N, P) points.
    XLO, XHI : Array
        (N, P) boxes.
    lam : Array
        (N,) current damping of each row.
    ladder : Array
        (K,) factors on the damping.
    step_max : float
        Largest step, max-norm.

    Returns
    -------
    tuple (Array, Array)
        (K, N, P) candidate points and (K, N) predicted chi2 drops.
    """
    rows = jax.vmap(lm_step, in_axes=(0, 0, 0, 0, 0, 0, None))
    d, predicted = jax.vmap(lambda f: rows(G, H, X, XLO, XHI, lam * f, step_max))(ladder)
    return X[None] + d, predicted


@eqx.filter_jit
def newton_decrement_rows(G, H, X, XLO, XHI):
    """`newton_decrement` of every row: (N,)."""
    return jax.vmap(newton_decrement)(G, H, X, XLO, XHI)


def fit_in_box(x0, step, lo, hi):
    """x0 + t step with the largest t in [0, 1] that stays inside [lo, hi] (direction kept)."""
    safe = jnp.where(step != 0, step, 1.0)
    t_hi = jnp.where((step > 0) & (x0 + step > hi), (hi - x0) / safe, 1.0)
    t_lo = jnp.where((step < 0) & (x0 + step < lo), (lo - x0) / safe, 1.0)
    t = jnp.minimum(jnp.minimum(jnp.min(t_hi), jnp.min(t_lo)), 1.0)
    return jnp.clip(x0 + jnp.maximum(t, 0.0) * step, lo, hi)


def spread_starts(x0, H, lo, hi, K, spread, eig_floor=1e-6):
    """
    Deliberately spread starting points around a point.

    Start k lies at +-`spread` profile sigmas along the softest eigen-direction number k // 2 of H (sign + for
    even k, - for odd k). A start that would leave the box is shortened along its direction. Eigenvalues are
    floored, so a flat direction gives a start on the box.

    Parameters
    ----------
    x0 : Array
        (P,) the point.
    H : Array
        (P, P) Gauss-Newton matrix there.
    lo, hi : Array
        (P,) the box.
    K : int
        Number of starts.
    spread : float
        Distance in profile sigmas.
    eig_floor : float, optional
        Floor of the eigenvalues. Default is 1e-6.

    Returns
    -------
    Array
        (K, P) starting points.
    """
    ev, V = jnp.linalg.eigh(0.5 * (H + H.T))
    ev = jnp.maximum(ev, eig_floor)
    k = jnp.arange(K)
    j = (k // 2) % ev.shape[0]
    sign = jnp.where(k % 2 == 0, 1.0, -1.0)
    steps = (sign * spread * jnp.sqrt(2.0 / ev[j]))[:, None] * V[:, j].T
    return jax.vmap(fit_in_box, in_axes=(None, 0, None, None))(x0, steps, lo, hi)


@eqx.filter_jit
def spread_starts_rows(X0, H, XLO, XHI, K, spread):
    """`spread_starts` of every row: (N, K, P)."""
    return jax.vmap(lambda x0, h, lo, hi: spread_starts(x0, h, lo, hi, K, spread))(X0, H, XLO, XHI)
