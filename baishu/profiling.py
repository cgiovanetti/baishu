"""Profiling out the nuisances, for a profile-likelihood driver such as profile_1d.py.

A profiler moves the cosmological parameters. At every cosmology, the nuisances of a LikelihoodCombination
are set to their best fit at that cosmology's theory (profiled). Two calls give the driver what it needs:

    prof = Profiler(combo)

    out = model.run_parallel_cosmologies(params_list)
    chi2, nu = prof.values(out, nu0)            # (B,) profiled chi2, (B, n) best-fit nuisances (prof.names)

    out = model.run_parallel_cosmologies_jvp(full_params, params_dots)
    c, g, H = prof.gauss_newton(out)          # fits the nuisances first; or pass nu from values()

The best fit is found by a bounded Levenberg-Marquardt minimizer on the nuisances' exact Hessian (lm_minimize). The
nuisances enter nearly linearly (foreground amplitudes, calibrations), so chi2 is nearly quadratic in them and 40
iterations reach the minimum (2026-12-21, Planck and SPA, 128 cosmologies incl. +-4..6 sigma tails: within 8e-12 of a
30000-step projected-gradient reference, 13-14x faster than the 3000-step spectral projected gradient used before, which
left SPA tail fits up to 0.019 high). Each nuisance is scaled by its prior sigma, or by its likelihood's nuisance_scale
(the reference width of a flat-prior nuisance), or else by a twentieth of its range.
nu0 warm-starts it, e.g. from the last iteration's nu; the default start is the nuisances' defaults.

g and H are per cosmology, in the directions of params_dots:
- H is the curvature of the profiled chi2, with the nuisances eliminated by the Schur complement
  H_tt - H_tn H_nn^-1 H_nt; a nuisance sitting on a bound is held fixed;
- g is the gradient of the profiled chi2, corrected by - H_tn H_nn^-1 g_n for a best fit that is not exact;
- the theory is linear in the directions (batched.py), so H is the Gauss-Newton matrix for Gaussian
  likelihoods. The low-ell likelihoods aren't Gaussian, so H's negative eigenvalues are set to zero.

The likelihoods without nuisances (DESI, BBN) take no part in the fit: their chi2 is computed once per
cosmology and added.
"""
import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from baishu.likelihoods.batched import (CLS, LinearizedRow, chi2_grad_hessian, linearized_rows, row, split_by_nuisances,
                                                values_only)

jax.config.update("jax_enable_x64", True)


def lm_minimize(fun, z0, zlo, zhi, maxit=40, lam0=1e-3):
    """Minimize fun(z) over the box [zlo, zhi], z scaled to curvature ~ 1, by Levenberg-Marquardt on its exact Hessian.
    Each iteration solves (H + lam diag(H)) d = -g on the variables not held at a bound (one on a bound whose gradient
    points out of the box), projects z + d into the box and accepts it if fun decreases and fun and its gradient are
    finite there (the gradient of a sqrt(A_sz A_cib) term is not finite at a zero amplitude); lam / 3 on success, x 4
    otherwise. The Hessian is built one Hessian-vector product at a time (lax.map: the memory of one gradient). A fixed
    number of iterations (lax.scan): a converged lane keeps failing harmlessly. Returns the point and fun there."""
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
    """linearized_rows(out) as ONE LinearizedRow whose arrays carry a leading batch axis (tangents moved to
    (batch, direction, ...)), for a vmapped evaluate: same values, one call instead of one per row."""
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


class Profiler:
    """Profiles the floated nuisances of a likelihood (or LikelihoodCombination) at fixed theory.

    names: the nuisances, in the order of every nu array; lo, hi: their bounds; scale: their scale;
    default: their defaults. maxit: Levenberg-Marquardt iterations per best fit (default 40).
    vmap: fit all cosmologies of a batch at once with jax.vmap; False fits them one at a time (for a
    likelihood that cannot be vmapped)."""

    def __init__(self, likelihood, maxit=40, vmap=True, gn_chunk=16):
        self.likelihood = likelihood
        self.fitted, self.fixed = split_by_nuisances(likelihood)    # with nuisances, and without
        self.names = tuple(likelihood.nuisance_default)
        missing = [k for k in self.names if k not in likelihood.nuisance_bounds]
        if missing:
            raise ValueError(f"every floated nuisance needs bounds for the profile; these have none: {missing}")
        self.default = np.array([likelihood.nuisance_default[k] for k in self.names], float)
        self.lo = np.array([likelihood.nuisance_bounds[k][0] for k in self.names], float)
        self.hi = np.array([likelihood.nuisance_bounds[k][1] for k in self.names], float)
        # conditioning scale: the prior sigma, else the likelihood's nuisance_scale (a flat-prior nuisance's
        # reference width, as ABCMB-k's plik_full.py), else a twentieth of the range. range/20 left plik's flat
        # foreground nuisances (A_sz 0.5 vs 2, ksz_norm 0.5 vs 3) so ill-conditioned that 3000 steps of the earlier
        # projected-gradient fit did not converge.
        scales = getattr(likelihood, "nuisance_scale", {})
        self.scale = np.array([likelihood.nuisance_prior[k][1] if k in likelihood.nuisance_prior
                               else scales[k] if k in scales
                               else (likelihood.nuisance_bounds[k][1] - likelihood.nuisance_bounds[k][0]) / 20
                               for k in self.names], float)
        self.maxit = maxit
        self.vmap = vmap
        self._fit_one = jax.jit(self._fit)
        self._fit_batch = jax.jit(self._fit_vmapped)
        self._fixed_batch = jax.jit(self._fixed_vmapped)
        self._evaluate = chi2_grad_hessian(likelihood, free=self.names)
        # gauss_newton: every row's chi2, gradient and Hessian in one vmapped call per gn_chunk rows (was one call per
        # row: 122 s for a 64-row Planck block; 16 rows per call 42 s, 64 rows 12.9 s; same values to 1e-6)
        self.gn_chunk = gn_chunk
        self._evaluate_batch = eqx.filter_jit(eqx.filter_vmap(self._evaluate))

    def nuisance(self, nu):
        """The nuisance dict of one cosmology's nu (n,)."""
        return {k: nu[i] for i, k in enumerate(self.names)}

    def _fit(self, out, nu0):
        """Best-fit nuisances of one cosmology, and the chi2 there."""
        lo, hi, scale = (jnp.asarray(a) for a in (self.lo, self.hi, self.scale))
        f = lambda z: self.fitted.penalized_chi2(out, self.nuisance(lo + scale * z))
        z, chi2 = lm_minimize(f, (jnp.clip(nu0, lo, hi) - lo) / scale, 0.0 * lo, (hi - lo) / scale, maxit=self.maxit)
        return chi2, lo + scale * z

    def _fit_vmapped(self, out, nu0):
        return jax.vmap(self._fit, in_axes=(batch_axes(out), 0))(out, nu0)

    def _fixed_vmapped(self, out):
        """chi2 (B,) of the likelihoods without nuisances."""
        return jax.vmap(self.fixed.penalized_chi2, in_axes=(batch_axes(out),))(out)

    def values(self, out, nu0=None):
        """Profiled chi2 (B,) and best-fit nuisances (B, n) of a batched Output (run_parallel_cosmologies).
        nu0 (B, n), optional: where each best fit starts; default, the nuisances' defaults."""
        B = out.ClTT.shape[0]
        nu0 = np.tile(self.default, (B, 1)) if nu0 is None else np.asarray(nu0, float)
        if self.fitted is None:
            chi2, nu = np.zeros(B), np.zeros((B, 0))
        elif self.vmap:
            chi2, nu = self._fit_batch(out, jnp.asarray(nu0))
        else:
            fits = [self._fit_one(row(out, b), jnp.asarray(nu0[b])) for b in range(B)]
            chi2, nu = jnp.stack([f[0] for f in fits]), jnp.stack([f[1] for f in fits])
        if self.fixed is not None:
            chi2 = chi2 + self._fixed_batch(out)
        return np.array(chi2), np.array(nu)      # copies: np.asarray of a jax array is read-only

    def gauss_newton(self, out, nu=None):
        """chi2 (B,), gradient (B, n_dir) and curvature (B, n_dir, n_dir) of the profiled chi2, in the
        directions of params_dots, at each cosmology's best-fit nuisances nu (B, n), from values(). Without
        nu, the nuisances are fitted here first, on the values in out (from run_parallel_cosmologies_jvp)."""
        if nu is None:
            _, nu = self.values(values_only(out))
        n_dir = out.ClTT_batched_dot.shape[0]
        B = out.ClTT.shape[0]
        rows = batched_linearized_rows(out)
        nus = {k: jnp.asarray(nu[:, i], float) for i, k in enumerate(self.names)}
        value, grad, hess = np.empty(B), None, None
        for s in range(0, B, self.gn_chunk):
            sl = lambda x: x[s:s + self.gn_chunk] if eqx.is_array(x) else x
            v, g, h = (np.asarray(a) for a in self._evaluate_batch(jax.tree.map(sl, rows), jax.tree.map(sl, nus)))
            value[s:s + len(v)] = v
            grad = g if grad is None else np.concatenate([grad, g])
            hess = h if hess is None else np.concatenate([hess, h])
        c, G, H = np.empty(B), np.empty((B, n_dir)), np.empty((B, n_dir, n_dir))
        for b in range(B):
            c[b], G[b], H[b] = value[b], *self._eliminate_nuisances(grad[b], hess[b], n_dir, nu[b])
        return c, G, H

    def _eliminate_nuisances(self, grad, hess, n_dir, nu):
        """Gradient and curvature in the directions, with the nuisances profiled out (Schur complement);
        nuisances on a bound held fixed."""
        free = ((nu - self.lo) > 1e-6 * self.scale) & ((self.hi - nu) > 1e-6 * self.scale)
        g_t, g_n = grad[:n_dir], grad[n_dir:][free]
        H_tt, H_tn = hess[:n_dir, :n_dir], hess[:n_dir, n_dir:][:, free]
        H_nn = hess[n_dir:, n_dir:][np.ix_(free, free)]
        # H_nn^-1 on its well-determined eigendirections (a nuisance nothing constrains adds nothing)
        ev, V = np.linalg.eigh(0.5 * (H_nn + H_nn.T))
        keep = ev > 1e-10 * max(ev.max(initial=0.0), 1e-300)
        H_nn_inv = (V[:, keep] / ev[keep]) @ V[:, keep].T
        g = g_t - H_tn @ H_nn_inv @ g_n
        S = H_tt - H_tn @ H_nn_inv @ H_tn.T
        ev, V = np.linalg.eigh(0.5 * (S + S.T))
        return g, (V * np.maximum(ev, 0.0)) @ V.T
