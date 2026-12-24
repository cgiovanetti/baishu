"""Profiling out likelihood nuisances at fixed theory.

A profile likelihood moves the cosmological parameters. At every cosmology, the nuisances of a
LikelihoodCombination (foreground amplitudes, calibrations) are set to their best fit at that cosmology's
theory. Two calls give a driver what it needs:

    nuisances = NuisanceProfiler(combo)

    out = model.run_parallel_cosmologies(params_list)
    chi2, nu = nuisances.values(out)              # (B,) profiled chi2, (B, n) best-fit nuisances

    out = model.run_parallel_cosmologies_jvp(full_params, params_dots)
    c, g, H = nuisances.gauss_newton(out, nu)     # along the directions of params_dots

The likelihoods without nuisances (e.g. BAO) take no part in the fit: their chi2 is computed once per cosmology
and added.
"""
import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp

from baishu.likelihoods.batched import CLS, LinearizedRow, chi2_grad_hessian, row, split_by_nuisances, values_only
from baishu.likelihoods.combination import LikelihoodCombination

jax.config.update("jax_enable_x64", True)


def lm_minimize(fun, z0, zlo, zhi, maxit=40, lam0=1e-3):
    """
    Minimize a function over a box by Levenberg-Marquardt on its exact Hessian.

    Each iteration solves (H + lam diag(H)) d = -g on the variables not held at a bound (one on a bound
    whose gradient points out of the box), projects z + d into the box and accepts it if `fun` decreases
    and `fun` and its gradient are finite there; lam / 3 on success, lam x 4 otherwise. The Hessian is built
    one Hessian-vector product at a time (the memory of one gradient). The number of iterations is fixed, so
    a converged fit keeps failing harmlessly.

    Parameters
    ----------
    fun : callable
        Scalar function of z, with z scaled so that its curvature is of order one.
    z0 : Array
        Starting point.
    zlo, zhi : Array
        The box.
    maxit : int, optional
        Number of iterations. Default is 40.
    lam0 : float, optional
        Initial damping. Default is 1e-3.

    Returns
    -------
    tuple (Array, float)
        The minimum found and `fun` there.
    """
    vg, grad = jax.value_and_grad(fun), jax.grad(fun)
    eye = jnp.eye(z0.shape[0], dtype=z0.dtype)
    f0, g0 = vg(z0)

    def step(state, _):
        z, f, g, lam = state
        H = jax.lax.map(lambda v: jax.jvp(grad, (z,), (v,))[1], eye)
        H = 0.5 * (H + H.T)
        held = ((z <= zlo) & (g > 0)) | ((z >= zhi) & (g < 0))
        D = jnp.maximum(jnp.diag(H), 1e-12 * jnp.maximum(jnp.max(jnp.abs(jnp.diag(H))), 1e-300))
        A = jnp.where(held[:, None] | held[None, :], eye, H + lam * jnp.diag(D))
        d = jnp.linalg.solve(A, -jnp.where(held, 0.0, g))
        trial = jnp.clip(z + d, zlo, zhi)
        f_t, g_t = vg(trial)
        ok = jnp.isfinite(f_t) & jnp.all(jnp.isfinite(g_t)) & jnp.all(jnp.isfinite(d)) & (f_t < f)
        return (jnp.where(ok, trial, z), jnp.where(ok, f_t, f), jnp.where(ok, g_t, g),
                jnp.where(ok, lam / 3.0, lam * 4.0)), None

    (z, f, _, _), _ = jax.lax.scan(step, (z0, f0, g0, jnp.asarray(lam0, z0.dtype)), None, length=maxit)
    return z, f


def batched_linearized_rows(out):
    """
    The spectra, parameters and background of a batched output with derivatives, as one LinearizedRow.

    Parameters
    ----------
    out : Output
        Output of `run_parallel_cosmologies_jvp`.

    Returns
    -------
    LinearizedRow
        Every array has a leading batch axis; the tangents have (batch, direction, ...).
    """
    names = [name for name in CLS if getattr(out, name) is not None]
    B = out.ClTT.shape[0]
    to_bd = lambda d: jnp.moveaxis(d, 0, 1)                    # (direction, batch, ...) -> (batch, direction, ...)
    value = {name: getattr(out, name) for name in names}
    tangent = {name: to_bd(getattr(out, name + "_batched_dot")) for name in names}
    value["params"] = out.params
    tangent["params"] = {k: to_bd(v) for k, v in out.params_batched_dot.items()}
    value["BG"], BG_rest = eqx.partition(out.BG, eqx.is_inexact_array)
    tangent["BG"] = jax.tree.map(to_bd, out.BG_batched_dot)
    l = jnp.broadcast_to(jnp.asarray(out.l), (B,) + jnp.shape(out.l))
    return LinearizedRow(value, tangent, BG_rest, l)


def batch_axes(out):
    """vmap's in_axes for a batched Output: every field has a leading batch axis, except the shared l and k."""
    return dataclasses.replace(jax.tree.map(lambda _: 0, out), l=None, k=None)


class NuisanceProfiler(eqx.Module):
    """
    Profiles the nuisances of a likelihood combination at fixed theory.

    The best fit is found by a bounded Levenberg-Marquardt minimizer on the nuisances' exact Hessian
    (`lm_minimize`). The nuisances enter nearly linearly, so chi2 is nearly quadratic in them and a few
    tens of iterations reach the minimum.

    Attributes
    ----------
    likelihood : LikelihoodCombination
        The combination.
    fitted : LikelihoodCombination or None
        Its likelihoods that have nuisances.
    fixed : LikelihoodCombination or None
        Its likelihoods that have none.
    names : tuple of str
        The nuisances, in the order of every nuisance array.
    default : Array
        Their default values, where a fit starts.
    lo, hi : Array
        Their bounds.
    scale : Array
        Their scale in the fit: the prior sigma, else the likelihood's `nuisance_scale`, else a twentieth of
        the range.
    maxit : int
        Levenberg-Marquardt iterations per fit.
    vmap : bool
        Whether the cosmologies of a batch are fitted together.
    gn_chunk : int
        Cosmologies per call in `gauss_newton`.
    """
    likelihood : LikelihoodCombination
    fitted : LikelihoodCombination
    fixed : LikelihoodCombination
    names : tuple
    default : jax.Array
    lo : jax.Array
    hi : jax.Array
    scale : jax.Array
    maxit : int
    vmap : bool
    gn_chunk : int

    def __init__(self, likelihood, maxit=40, vmap=True, gn_chunk=16):
        """
        Parameters
        ----------
        likelihood : Likelihood or LikelihoodCombination
            The likelihood whose nuisances are profiled. Every nuisance needs bounds.
        maxit : int, optional
            Levenberg-Marquardt iterations per best fit. Default is 40.
        vmap : bool, optional
            If True (default), fit all cosmologies of a batch at once with `jax.vmap`; False fits them one
            at a time (for a likelihood that cannot be vmapped).
        gn_chunk : int, optional
            Cosmologies per vmapped call in `gauss_newton`. Default is 16.
        """
        self.likelihood = likelihood
        self.fitted, self.fixed = split_by_nuisances(likelihood)
        self.names = tuple(likelihood.nuisance_default)
        missing = [k for k in self.names if k not in likelihood.nuisance_bounds]
        if missing:
            raise ValueError(f"every floated nuisance needs bounds for the profile; these have none: {missing}")
        prior, bounds, scales = likelihood.nuisance_prior, likelihood.nuisance_bounds, likelihood.nuisance_scale
        self.default = jnp.array([likelihood.nuisance_default[k] for k in self.names], dtype=float)
        self.lo = jnp.array([bounds[k][0] for k in self.names], dtype=float)
        self.hi = jnp.array([bounds[k][1] for k in self.names], dtype=float)
        # A flat-prior nuisance needs its own scale: a twentieth of a wide range leaves the fit ill-conditioned.
        self.scale = jnp.array([prior[k][1] if k in prior else scales[k] if k in scales
                                else (bounds[k][1] - bounds[k][0]) / 20 for k in self.names], dtype=float)
        self.maxit = maxit
        self.vmap = vmap
        self.gn_chunk = gn_chunk

    def nuisance(self, nu):
        """The nuisance dict of one cosmology's nu (n,)."""
        return {k: nu[i] for i, k in enumerate(self.names)}

    def _fit(self, out, nu0):
        """Best-fit nuisances of one cosmology, and the chi2 there."""
        f = lambda z: self.fitted.penalized_chi2(out, self.nuisance(self.lo + self.scale * z))
        z0 = (jnp.clip(nu0, self.lo, self.hi) - self.lo) / self.scale
        z, chi2 = lm_minimize(f, z0, 0.0 * self.lo, (self.hi - self.lo) / self.scale, maxit=self.maxit)
        return chi2, self.lo + self.scale * z

    @eqx.filter_jit
    def _fit_one(self, out, nu0):
        return self._fit(out, nu0)

    @eqx.filter_jit
    def _fit_batch(self, out, nu0):
        return jax.vmap(self._fit, in_axes=(batch_axes(out), 0))(out, nu0)

    @eqx.filter_jit
    def _fixed_batch(self, out):
        """chi2 (B,) of the likelihoods without nuisances."""
        return jax.vmap(self.fixed.penalized_chi2, in_axes=(batch_axes(out),))(out)

    def values(self, out, nu0=None):
        """
        Profiled chi2 of the cosmologies of a batched output.

        Parameters
        ----------
        out : Output
            Batched output of the theory (`run_parallel_cosmologies`).
        nu0 : Array, optional
            (B, n) starting point of each fit. Default: the nuisances' defaults.

        Returns
        -------
        tuple (Array, Array)
            (B,) profiled chi2 and (B, n) best-fit nuisances, in the order of `names`.
        """
        B = out.ClTT.shape[0]
        nu0 = jnp.tile(self.default, (B, 1)) if nu0 is None else jnp.asarray(nu0, dtype=float)
        if self.fitted is None:
            chi2, nu = jnp.zeros(B), jnp.zeros((B, 0))
        elif self.vmap:
            chi2, nu = self._fit_batch(out, nu0)
        else:
            fits = [self._fit_one(row(out, b), nu0[b]) for b in range(B)]
            chi2, nu = jnp.stack([f[0] for f in fits]), jnp.stack([f[1] for f in fits])
        if self.fixed is not None:
            chi2 = chi2 + self._fixed_batch(out)
        return chi2, nu

    @eqx.filter_jit
    def _gauss_newton_chunk(self, rows, nu):
        evaluate = chi2_grad_hessian(self.likelihood, free=self.names)
        value, grad, hess = eqx.filter_vmap(evaluate)(rows, self.nuisance(nu.T))
        n_dir = grad.shape[1] - len(self.names)
        g, H = jax.vmap(lambda g, h, v: self._eliminate_nuisances(g, h, n_dir, v))(grad, hess, nu)
        return value, g, H

    def gauss_newton(self, out, nu=None):
        """
        Profiled chi2, its gradient and its curvature along the directions of a batched output's tangents.

        The theory is linear in the directions (likelihoods.batched), so the curvature is the Gauss-Newton
        matrix for Gaussian likelihoods; where a likelihood is not Gaussian, negative eigenvalues are set to
        zero. The nuisances are eliminated by the Schur complement H_tt - H_tn H_nn^-1 H_nt, with a nuisance on
        a bound held fixed, and the gradient is corrected by - H_tn H_nn^-1 g_n for a fit that is not exact.

        Parameters
        ----------
        out : Output
            Batched output with derivatives (`run_parallel_cosmologies_jvp`).
        nu : Array, optional
            (B, n) best-fit nuisances from `values`. Without them the nuisances are fitted here first.

        Returns
        -------
        tuple (Array, Array, Array)
            chi2 (B,), gradient (B, n_dir) and curvature (B, n_dir, n_dir).
        """
        if nu is None:
            _, nu = self.values(values_only(out))
        nu = jnp.asarray(nu, dtype=float)
        rows = batched_linearized_rows(out)
        chunks = []
        for s in range(0, out.ClTT.shape[0], self.gn_chunk):
            sl = lambda x: x[s:s + self.gn_chunk] if eqx.is_array(x) else x
            chunks.append(self._gauss_newton_chunk(jax.tree.map(sl, rows), nu[s:s + self.gn_chunk]))
        return tuple(jnp.concatenate(parts) for parts in zip(*chunks))

    def _eliminate_nuisances(self, grad, hess, n_dir, nu):
        """Gradient and curvature along the directions of one cosmology, the nuisances eliminated."""
        if not self.names:
            g, S = grad, hess
        else:
            free = ((nu - self.lo) > 1e-6 * self.scale) & ((self.hi - nu) > 1e-6 * self.scale)
            g_t, g_n = grad[:n_dir], jnp.where(free, grad[n_dir:], 0.0)
            H_tt, H_tn = hess[:n_dir, :n_dir], jnp.where(free[None, :], hess[:n_dir, n_dir:], 0.0)
            H_nn = jnp.where(free[:, None] & free[None, :], hess[n_dir:, n_dir:], 0.0)
            # H_nn^-1 on its well-determined eigendirections (a nuisance nothing constrains adds nothing)
            ev, V = jnp.linalg.eigh(0.5 * (H_nn + H_nn.T))
            keep = ev > 1e-10 * jnp.maximum(jnp.max(ev, initial=0.0), 1e-300)
            H_nn_inv = (V * jnp.where(keep, 1.0 / jnp.where(keep, ev, 1.0), 0.0)) @ V.T
            g = g_t - H_tn @ H_nn_inv @ g_n
            S = H_tt - H_tn @ H_nn_inv @ H_tn.T
        ev, V = jnp.linalg.eigh(0.5 * (S + S.T))
        return g, (V * jnp.maximum(ev, 0.0)) @ V.T
