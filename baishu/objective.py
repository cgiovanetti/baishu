"""Objectives: the chi2 a profile or a sampler works on, as a function of the fitted parameters.

An objective takes points theta (N, D) in the order of its `Parameters` and gives

    chi2, aux = objective.values(theta)                       # values only: every acceptance test uses these
    chi2, g, H = objective.gauss_newton(theta, free, aux)     # gradient and Gauss-Newton matrix along each row's
                                                              # free coordinates, in scaled coordinates
    objective.chi2(theta, nuisance)                           # one point, as a function JAX can transform

`FunctionObjective` wraps any differentiable function of the parameters. `CosmologyObjective` is an
Einstein-Boltzmann solver (`baishu.theory.Theory`), optionally a stage ahead of it (`baishu.theory.linx.LinxStage`),
and a `LikelihoodCombination`.

The points of a call are a batch that shrinks as rows converge, and the batches are padded to a few sizes so that
few programs are compiled: this bookkeeping is on the host, in numpy. What is computed per row is JAX.
"""
import concurrent.futures
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from baishu import lm
from baishu.likelihoods.combination import LikelihoodCombination
from baishu.nuisance import NuisanceProfiler
from baishu.parameters import ParameterMap, Parameters
from baishu.theory import Theory

jax.config.update("jax_enable_x64", True)

# The stage runs on the host CPU: its derivatives are computed in these threads while the solver runs on the GPUs.
_STAGE_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1)
_STAGE_CURV_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1)

FAILED = 1e6      # chi2 of a point where a solve failed: the step test rejects it


class Aux(eqx.Module):
    """
    What a value pass leaves for a derivative pass at the same points.

    Attributes
    ----------
    nu : numpy.ndarray or None
        (N, n) best-fit likelihood nuisances.
    y : numpy.ndarray or None
        (N, n_out) stage outputs.
    jac : concurrent.futures.Future or None
        The stage's (outputs, Jacobians) at the points of the value pass, computed next to it.
    rows : numpy.ndarray or None
        (N,) which rows of `jac` these points are.
    """
    nu : np.ndarray = None
    y : np.ndarray = None
    jac : concurrent.futures.Future = None
    rows : np.ndarray = None

    def take(self, idx):
        """The entries of rows `idx`."""
        pick = lambda a: None if a is None else a[idx]
        return Aux(pick(self.nu), pick(self.y), self.jac, pick(self.rows))


class Objective(eqx.Module):
    """
    Interface of an objective.

    Attributes
    ----------
    parameters : Parameters
        The parameters of the run.
    """
    parameters : Parameters

    @property
    def nuisance_names(self):
        """Likelihood nuisances that `values` profiles out, and that `chi2` takes as its second argument."""
        return ()

    @property
    def has_surrogate(self):
        """Whether `surrogate_start` is available."""
        return False

    @property
    def nonlinear_stage(self):
        """Whether a linear-response start can be far off, so that 1D profiles and the joint fit also try
        `surrogate_start`."""
        return False

    def values(self, theta):
        """
        chi2 of several points.

        Parameters
        ----------
        theta : array
            (N, D) points.

        Returns
        -------
        tuple (numpy.ndarray, Aux)
            (N,) chi2, and what the derivative pass can reuse at these points.
        """
        raise NotImplementedError

    def gauss_newton(self, theta, free, aux=None, capture=False):
        """
        chi2, gradient and Gauss-Newton matrix of several points.

        Parameters
        ----------
        theta : array
            (N, D) points.
        free : array
            (N, P) indices of the free coordinates of each row. Direction j of row b is one scale of
            coordinate free[b, j].
        aux : Aux, optional
            From the value pass at these points.
        capture : bool, optional
            If True, also return what `surrogate_start` needs, taken at the first row.

        Returns
        -------
        tuple
            chi2 (N,), gradient (N, P) and Gauss-Newton matrix (N, P, P) as numpy arrays; with `capture`, a
            fourth entry.
        """
        raise NotImplementedError

    def chi2(self, theta, nuisance=None):
        """
        chi2 of one point, as a function JAX can transform.

        Parameters
        ----------
        theta : Array
            (D,) point.
        nuisance : Array, optional
            (n,) likelihood nuisances, in the order of `nuisance_names`.

        Returns
        -------
        float
        """
        raise NotImplementedError

    def stage_outputs(self, theta):
        """Outputs (N, n_out) of the stage ahead of the solver at points theta (N, D); None without one."""
        return None


class FunctionObjective(Objective):
    """
    A differentiable function of the parameters as an objective.

    The gradient is by AD, and the curvature is the Hessian with its eigenvalues floored: it stands in for a
    Gauss-Newton matrix, and is positive semi-definite like one.

    Attributes
    ----------
    parameters : Parameters
        The parameters of the run.
    function : callable
        chi2 as a function of the parameter dict (the fixed, fitted and derived parameters by name).
    """
    function : callable = eqx.field(static=True)

    def __init__(self, parameters, function):
        self.parameters = parameters
        self.function = function

    def chi2(self, theta, nuisance=None):
        return self.function(ParameterMap(self.parameters, self.parameters.names)(theta))

    @eqx.filter_jit
    def _values(self, theta):
        return jax.vmap(self.chi2)(theta)

    @eqx.filter_jit
    def _gauss_newton(self, theta, free):
        def one(t, f):
            scale = jnp.asarray(self.parameters.scale)[f]
            c, g, H = self.chi2(t), jax.grad(self.chi2)(t), jax.hessian(self.chi2)(t)
            H = H[f][:, f] * scale[:, None] * scale[None, :]
            ev, V = jnp.linalg.eigh(0.5 * (H + H.T))
            return c, g[f] * scale, (V * jnp.maximum(ev, 1e-6 * jnp.maximum(jnp.max(ev), 1e-12))) @ V.T
        return jax.vmap(one)(theta, free)

    def values(self, theta):
        return np.array(self._values(jnp.asarray(theta, float))), Aux()

    def gauss_newton(self, theta, free, aux=None, capture=False):
        out = tuple(np.array(a) for a in self._gauss_newton(jnp.asarray(theta, float), jnp.asarray(free)))
        return out + (None,) if capture else out


class _StageOutput(eqx.Module):
    """A theory output that holds parameters only: what a likelihood on the stage's outputs reads."""
    params : dict


class StageLikelihood(eqx.Module):
    """
    Likelihoods on the outputs of the stage ahead of the solver.

    Their nuisances are inputs of the stage, so they are fitted with the cosmology, not at fixed theory.

    Attributes
    ----------
    likelihood : LikelihoodCombination
        The likelihoods.
    outputs : tuple of str
        Names of the stage's outputs.
    index : tuple of int
        Position in theta of each nuisance that is fitted.
    names : tuple of str
        Those nuisances.
    fixed : dict
        Value of the nuisances that are fixed.
    """
    likelihood : LikelihoodCombination
    outputs : tuple
    index : tuple
    names : tuple
    fixed : dict

    def data_chi2(self, y):
        """The likelihoods' data chi2 at stage outputs y (n_out,)."""
        return self.likelihood.unpenalized_chi2(_StageOutput(dict(zip(self.outputs, y))))

    def prior(self, theta):
        """The Gaussian priors of the likelihoods' nuisances at theta (D,)."""
        return self.likelihood.prior_penalty(self.fixed | {n: theta[i] for n, i in zip(self.names, self.index)})

    @eqx.filter_jit
    def chi2_rows(self, theta, y):
        """chi2 (N,) at points theta (N, D) with stage outputs y (N, n_out)."""
        return jax.vmap(lambda t, v: self.data_chi2(v) + self.prior(t))(theta, y)


def _chain_row(theta, free, gu, Hu, y, J, K, scale, direct, C, n_engine, curv, like):
    """Gradient and Gauss-Newton matrix of one row in its scaled free coordinates, from those in the solver's
    inputs u (the direct parameters and the stage's first n_engine outputs), the stage's outputs y, Jacobian J
    and, optionally, second derivatives K."""
    D, n_direct = theta.shape[0], direct.shape[0]
    Jx = (J @ C) * scale                                             # (n_out, D) dy / dx
    M = jnp.concatenate([jnp.eye(D)[direct], Jx[:n_engine]])         # (n_u, D) du / dx
    g = M.T @ gu
    H = M.T @ Hu @ M
    gy = jnp.zeros_like(y)
    if like is not None:
        gy, Hyy = jax.grad(like.data_chi2)(y), jax.hessian(like.data_chi2)(y)
        gp, Hp = jax.grad(like.prior)(theta), jax.hessian(like.prior)(theta)
        g = g + Jx.T @ gy + gp * scale
        H = H + Jx.T @ Hyy @ Jx + Hp * scale[:, None] * scale[None, :]
    g, H = g[free], H[free][:, free]
    if K is not None:
        w = gy.at[:n_engine].add(gu[n_direct:])                      # dchi2 / dy
        Sx = jnp.zeros((J.shape[1], J.shape[1]))
        for c, a in enumerate(curv):
            row = w @ K[:, c, :]
            Sx = Sx.at[a, :].set(row).at[:, a].set(row)
        S = (C.T @ Sx @ C) * scale[:, None] * scale[None, :]
        Hs = H + S[free][:, free]
        ev, V = jnp.linalg.eigh(0.5 * (Hs + Hs.T))
        H = jnp.where(jnp.all(jnp.isfinite(K)), (V * jnp.abs(ev)) @ V.T, H)
    return g, H


@eqx.filter_jit
def chain_rule(theta, free, gu, Hu, y, J, K, scale, direct, C, n_engine, curv, like):
    """
    Gradients and Gauss-Newton matrices of rows from those in the solver's inputs, through the stage.

    The solver is differentiated along its own inputs u: the direct parameters (one scale each) and the stage's
    first `n_engine` outputs (unit directions). The rows' gradients and matrices follow by the chain rule,
    g = M^T g_u and H = M^T H_u M with M = du/dx. The likelihoods on the stage's outputs add their terms. With K,
    the stage's second-order term sum_k (dchi2/dy_k) d2y_k/dx_a dx_b is added for the inputs a in `curv`:
    Gauss-Newton drops it, and along an input the outputs barely depend on it is the leading curvature. It can
    make the matrix indefinite, so the matrix is then replaced by its absolute value.

    Parameters
    ----------
    theta : Array
        (B, D) points.
    free : Array
        (B, P) free coordinates of each row.
    gu, Hu : Array
        (B, n_u) and (B, n_u, n_u) gradient and Gauss-Newton matrix in the solver's inputs.
    y : Array
        (B, n_out) stage outputs.
    J : Array
        (B, n_out, n_in) stage Jacobian.
    K : Array or None
        (B, n_out, n_curv, n_in) stage second derivatives; a row that is not finite keeps Gauss-Newton alone.
    scale : Array
        (D,) parameter scales.
    direct : Array
        Positions in theta of the solver's direct parameters.
    C : Array
        (n_in, D) which stage input is which fitted parameter.
    n_engine : int
        Number of stage outputs the solver takes.
    curv : tuple of int
        Stage inputs K is along.
    like : StageLikelihood or None
        Likelihoods on the stage outputs.

    Returns
    -------
    tuple (Array, Array)
        (B, P) gradients and (B, P, P) matrices in the rows' scaled free coordinates.
    """
    row = lambda t, f, a, b, v, j, k: _chain_row(t, f, a, b, v, j, k, scale, direct, C, n_engine, curv, like)
    return jax.vmap(row)(theta, free, gu, Hu, y, J, K)


class CosmologyObjective(Objective):
    """
    chi2 of a likelihood combination on an Einstein-Boltzmann solver's output.

    The likelihoods' nuisances are profiled out at each point (`NuisanceProfiler`). With a stage ahead of the
    solver, the stage's outputs replace some of the solver's inputs, and the likelihoods whose nuisances are
    inputs of the stage are evaluated on its outputs.

    Attributes
    ----------
    parameters : Parameters
        The parameters of the run.
    theory : Theory
        The solver.
    stage : LinxStage or None
        The stage ahead of the solver.
    nuisances : NuisanceProfiler
        Profiles the nuisances of the likelihoods that read the solver's output.
    stage_likelihood : StageLikelihood or None
        The likelihoods on the stage's outputs.
    theta_map : ParameterMap
        The solver's parameters from theta.
    u_map : ParameterMap or None
        With a stage: the solver's parameters from its inputs u, the direct parameters and the stage's outputs
        it takes.
    direct : tuple of int
        Positions in theta of the parameters the solver takes.
    stage_index : tuple of int
        Position in theta of each stage input (-1: not fitted).
    stage_const : tuple of float
        Value of each stage input that is not fitted.
    push : tuple of int
        The entries of u the solver is differentiated along.
    speculate : bool
        Whether a value pass computes the stage's Jacobians at all its points, next to the solver.
    val_chunk, ad_chunk : int
        Largest batch of a value call and of a derivative call.
    buckets : tuple of int
        Allowed batch sizes; empty: the number of devices times a power of two.
    trace : bool
        Whether every batch is logged before it is evaluated.
    """
    theory : Theory
    stage : eqx.Module
    nuisances : NuisanceProfiler
    stage_likelihood : StageLikelihood
    theta_map : ParameterMap
    u_map : ParameterMap
    direct : tuple
    stage_index : tuple
    stage_const : tuple
    push : tuple
    speculate : bool
    val_chunk : int
    ad_chunk : int
    buckets : tuple
    trace : bool

    def __init__(self, parameters, theory, likelihood, stage=None, stage_likelihood=None, speculate=None,
                 nuisance_maxit=40, gn_chunk=16, val_chunk=256, ad_chunk=64, buckets=None, trace=False):
        """
        Parameters
        ----------
        parameters : Parameters
            The parameters of the run.
        theory : Theory
            The solver.
        likelihood : LikelihoodCombination
            The likelihoods that read the solver's output.
        stage : LinxStage, optional
            A stage ahead of the solver.
        stage_likelihood : LikelihoodCombination, optional
            The likelihoods on the stage's outputs.
        speculate : bool, optional
            If True, a value pass computes the stage's Jacobians at all its points in a host thread while the
            solver runs, and the derivative pass picks its rows from them. If False, with a per-row stage, the
            derivative pass computes them next to the solver instead. Default: False for a per-row stage, whose
            Jacobians are too slow to compute for every candidate point; True otherwise.
        nuisance_maxit, gn_chunk : int, optional
            Options of `NuisanceProfiler`.
        val_chunk, ad_chunk : int, optional
            Largest batch of a value call and of a derivative call. Defaults are 256 and 64.
        buckets : sequence of int, optional
            Allowed batch sizes.
        trace : bool, optional
            If True, log every batch before it is evaluated.
        """
        names = parameters.names
        self.parameters = parameters
        self.theory = theory
        self.stage = stage
        self.nuisances = NuisanceProfiler(likelihood, maxit=nuisance_maxit, gn_chunk=gn_chunk)
        self.theta_map = ParameterMap(parameters, names)
        self.val_chunk, self.ad_chunk = int(val_chunk), int(ad_chunk)
        self.buckets = tuple(sorted(int(b) for b in buckets or ()))
        self.trace = bool(trace)
        if stage is None:
            self.stage_likelihood, self.u_map = None, None
            self.direct, self.stage_index, self.stage_const, self.push = tuple(range(len(names))), (), (), ()
            self.speculate = False
            return
        missing = [n for n in stage.inputs if n not in names and n not in parameters.fixed and n not in stage.defaults]
        if missing:
            raise ValueError(f"the stage needs {missing} in params")
        taken = [n for n in stage.outputs[:stage.n_engine] if n in names or n in parameters.fixed]
        if taken:
            raise ValueError(f"the stage sets {taken}: remove them from params")
        stage_only = set(stage.inputs) - set(stage.engine_inputs)
        self.direct = tuple(i for i, n in enumerate(names) if n not in stage_only)
        self.stage_index = tuple(names.index(n) if n in names else -1 for n in stage.inputs)
        self.stage_const = tuple(float(parameters.fixed.get(n, stage.defaults.get(n, np.nan))) for n in stage.inputs)
        self.u_map = ParameterMap(parameters, tuple(names[i] for i in self.direct) + stage.outputs[:stage.n_engine])
        moved = stage.engine_outputs_moved(names)
        self.push = tuple(range(len(self.direct))) + tuple(len(self.direct) + k for k in moved)
        self.speculate = (not stage.per_row) if speculate is None else bool(speculate)
        self.stage_likelihood = None
        if stage_likelihood is not None:
            fitted = tuple(n for n in stage_likelihood.nuisance_default if n in names)
            fixed = {n: parameters.fixed[n] for n in stage_likelihood.nuisance_default if n in parameters.fixed}
            self.stage_likelihood = StageLikelihood(stage_likelihood, stage.outputs, tuple(names.index(n) for n in fitted),
                                                    fitted, fixed)
        print(f"[stage] {type(stage).__name__}: {len(self.push)} solver directions ("
              + ", ".join(self.u_map.names[k] for k in self.push) + ") chained with the stage's Jacobian"
              + (f"; second-order term along {', '.join(stage.inputs[a] for a in stage.curv)}" if stage.curv else ""),
              flush=True)

    @property
    def nuisance_names(self):
        return self.nuisances.names

    @property
    def has_surrogate(self):
        return self.stage is not None

    @property
    def nonlinear_stage(self):
        return self.stage is not None and self.stage.per_row

    # ---------------- batches ----------------
    def _bucket(self, n, cap):
        """Batch size for n rows: the smallest allowed size >= n, at most cap (few compiled shapes)."""
        if self.buckets:
            return min([b for b in self.buckets if n <= b <= cap] + [cap])
        size = getattr(self.theory, "n_dev", 1)
        while size < n and size < cap:
            size *= 2
        return min(size, cap)

    def _batches(self, n, cap):
        """Split range(n) into batches of at most cap rows, each padded to its bucket by repeating its last row.
        Yields (start, stop, padded indices)."""
        for start in range(0, n, cap):
            stop = min(start + cap, n)
            pad = self._bucket(stop - start, cap) - (stop - start)
            yield start, stop, np.concatenate([np.arange(start, stop), np.full(pad, stop - 1)])

    def _trace(self, what, theta):
        if self.trace:
            print(f"[eval] {what} BEGIN {time.strftime('%H:%M:%S')} N={len(theta)} ({' '.join(self.parameters.names)})",
                  flush=True)
            for b, row in enumerate(theta):
                print(f"[eval]   row{b:3d} " + " ".join(f"{v:.7g}" for v in row), flush=True)

    # ---------------- inputs of the stage and of the solver ----------------
    def stage_inputs(self, theta):
        """(N, n_in) inputs of the stage at points theta (N, D)."""
        theta = np.asarray(theta, float).reshape(-1, len(self.parameters))
        x = np.tile(np.array(self.stage_const), (len(theta), 1))
        for col, i in enumerate(self.stage_index):
            if i >= 0:
                x[:, col] = theta[:, i]
        return x

    def stage_outputs(self, theta):
        return None if self.stage is None else self.stage.values(self.stage_inputs(theta))

    def engine_params(self, theta, y=None):
        """The solver's parameter dict (floats) at one point theta (D,), with the stage's outputs y."""
        values = {self.parameters.names[i]: float(theta[i]) for i in self.direct}
        if y is not None:
            values |= {n: float(v) for n, v in zip(self.stage.outputs, y[:self.stage.n_engine])}
        return {k: float(v) for k, v in self.parameters.to_dict(values).items()}

    def _stage_chi2(self, theta, y):
        if self.stage_likelihood is None:
            return 0.0
        return np.asarray(self.stage_likelihood.chi2_rows(jnp.asarray(theta), jnp.asarray(y)))

    # ---------------- values ----------------
    def values(self, theta):
        theta = np.asarray(theta, float).reshape(-1, len(self.parameters))
        N, t0 = len(theta), time.perf_counter()
        chi2, nu = np.empty(N), np.empty((N, len(self.nuisances.names)))
        if N == 0:
            return chi2, Aux()
        self._trace("value", theta)
        y = jac = None
        if self.stage is not None:              # the stage for every row first, then its Jacobians next to the solver
            x = self.stage_inputs(theta)
            y = self.stage.values(x)
            if self.speculate:
                jac = _STAGE_POOL.submit(self.stage.values_and_jac, x)
        for start, stop, idx in self._batches(N, self.val_chunk):
            batch = [self.engine_params(theta[k], None if y is None else y[k]) for k in idx]
            c, nu_batch = (np.asarray(a) for a in self.nuisances.values(self.theory.run(batch, batch_max=self.val_chunk)))
            c = np.where(np.isfinite(c), c, FAILED)
            if y is not None:
                c = c + self._stage_chi2(theta[idx], y[idx])
            chi2[start:stop] = np.where(np.isfinite(c), c, FAILED)[:stop - start]
            nu[start:stop] = nu_batch[:stop - start]
        if self.trace:
            print(f"[time] value pass {N} rows {time.perf_counter() - t0:.1f}s", flush=True)
            print(f"[eval] value END {time.strftime('%H:%M:%S')} chi2 " + " ".join(f"{v:.3f}" for v in chi2), flush=True)
        return chi2, Aux(nu, y, jac, None if jac is None else np.arange(N))

    # ---------------- gradient and Gauss-Newton matrix ----------------
    def gauss_newton(self, theta, free, aux=None, capture=False):
        theta = np.asarray(theta, float).reshape(-1, len(self.parameters))
        free = np.asarray(free, int)
        N, P = free.shape
        c, G, H, captured = np.empty(N), np.empty((N, P)), np.empty((N, P, P)), None
        self._trace("gradient", theta)
        for start, stop, idx in self._batches(N, self.ad_chunk):
            aux_b = Aux() if aux is None else aux.take(idx)
            if self.stage is None:
                cb, gb, hb = self._block(theta[idx], free[idx], aux_b)
            else:
                cb, gb, hb, cap = self._block_stage(theta[idx], free[idx], aux_b)
                captured = cap if start == 0 else captured
            c[start:stop], G[start:stop], H[start:stop] = cb[:stop - start], gb[:stop - start], hb[:stop - start]
        if self.trace:
            print(f"[eval] gradient END {time.strftime('%H:%M:%S')} |g|max " + " ".join(f"{v:.3g}" for v in np.abs(G).max(1)),
                  flush=True)
        return (c, G, H, captured) if capture else (c, G, H)

    def _block(self, theta, free, aux):
        """One derivative call of the solver along each row's free coordinates."""
        B, P = free.shape
        E = np.zeros((B, P, len(self.parameters)))
        E[np.arange(B)[:, None], np.arange(P)[None, :], free] = self.parameters.scale[free]
        out = self.theory.run_jvp(self.theta_map, theta, E, batch_max=self.ad_chunk)
        return tuple(np.array(a) for a in self.nuisances.gauss_newton(out, aux.nu))

    def _stage_jacobians(self, theta, free, aux):
        """The stage at the rows: outputs, Jacobians (an array or a future) and a future of the second derivatives
        (or None). What is not at hand from the value pass is computed here; with a per-row stage and no
        speculation the derivatives run in host threads while the caller runs the solver, which needs only the
        outputs."""
        x, stage, t0 = self.stage_inputs(theta), self.stage, time.perf_counter()
        if stage.per_row and not self.speculate:
            y = stage.values(x) if aux.y is None else aux.y
            with_curv = np.array([any(self.stage_index[a] in row for a in stage.curv) for row in free], bool)

            def second():
                K = np.full((len(x), len(stage.outputs), len(stage.curv), len(stage.inputs)), np.nan)
                K[with_curv] = stage.hessian_rows(x[with_curv])       # rows with no curv input free never use them
                return K
            K = _STAGE_CURV_POOL.submit(second) if with_curv.any() else None
            return y, _STAGE_POOL.submit(lambda: stage.values_and_jac(x)[1]), K
        y = J = None
        if aux.jac is not None:
            try:
                y, J = (a[aux.rows] for a in aux.jac.result())           # computed a value pass ago
            except Exception as error:                                  # a failed speculation only costs time
                print(f"[stage] speculative Jacobians failed ({error!r}); computing them here", flush=True)
        if J is None:
            y, J = stage.values_and_jac(x)
        if self.trace:
            print(f"[eval] stage Jacobians {len(x)} rows ({'from the value pass' if aux.jac is not None else 'here'}) "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        return y, J, (_STAGE_POOL.submit(stage.hessian_rows, x) if stage.curv else None)

    def _block_stage(self, theta, free, aux):
        """One derivative call of the solver along its own inputs, chained through the stage (`chain_rule`)."""
        stage, scale = self.stage, self.parameters.scale
        direct, push = np.array(self.direct), np.array(self.push)
        B, n_u = len(theta), len(self.direct) + stage.n_engine
        y, J, K = self._stage_jacobians(theta, free, aux)
        U0 = np.concatenate([theta[:, direct], y[:, :stage.n_engine]], axis=1)
        dirs = np.concatenate([scale[direct], np.ones(stage.n_engine)])
        E = np.zeros((len(push), n_u))
        E[np.arange(len(push)), push] = dirs[push]
        t0 = time.perf_counter()
        out = self.theory.run_jvp(self.u_map, U0, np.broadcast_to(E, (B,) + E.shape), batch_max=self.ad_chunk)
        c, gu_push, Hu_push = (np.asarray(a) for a in self.nuisances.gauss_newton(out, aux.nu))
        t_solver, t0 = time.perf_counter() - t0, time.perf_counter()
        J = J.result() if isinstance(J, concurrent.futures.Future) else J
        K = None if K is None else K.result()
        t_stage = time.perf_counter() - t0
        gu, Hu = np.zeros((B, n_u)), np.zeros((B, n_u, n_u))
        gu[:, push] = gu_push
        Hu[:, push[:, None], push[None, :]] = Hu_push
        C = np.zeros((len(stage.inputs), len(self.parameters)))
        for col, i in enumerate(self.stage_index):
            if i >= 0:
                C[col, i] = 1.0
        skipped = [k for k in range(n_u) if k not in self.push]       # the solver inputs no free parameter moves
        assert not np.any((J[:, :stage.n_engine] @ C)[:, [k - len(direct) for k in skipped]]), \
            "a skipped solver direction is moved by a fitted parameter"
        g, H = chain_rule(theta, free, gu, Hu, y, J, K, scale, direct, C, stage.n_engine, stage.curv, self.stage_likelihood)
        c = c + self._stage_chi2(theta, y)
        if self.trace:
            print(f"[time] gradient block {B} rows: solver {t_solver:.1f}s, then waited {t_stage:.1f}s for the stage",
                  flush=True)
        captured = dict(c=float(c[0]), gu=gu[0].copy(), Hu=Hu[0].copy(), U0=U0[0].copy())
        return np.array(c), np.array(g), np.array(H), captured

    # ---------------- surrogate starting points ----------------
    def surrogate_start(self, captured, base, free, xlo, xhi, x0, nit=10, ftol=0.05, patience=1):
        """
        Starting points from a surrogate that is exact in the stage.

        For rows far from the captured point in a stage input, where a linear-response start linearizes the
        stage in the wrong place. The solver's part of chi2 is modelled as quadratic in its inputs u about the
        captured point, the stage and the likelihoods on its outputs are exact, and each row's free parameters
        are fitted to that model by damped Gauss-Newton on the host CPU (no solver call).

        Parameters
        ----------
        captured : dict
            From `gauss_newton(..., capture=True)` at the point to expand about.
        base, free, xlo, xhi, x0 : array
            The rows: fixed coordinates (N, D), free coordinates (N, P), boxes and starting points (N, P).
        nit : int, optional
            Largest number of iterations. Default is 10.
        ftol : float, optional
            Gain in chi2 below which an iteration counts as small. Default is 0.05.
        patience : int, optional
            Stop after this many small iterations in a row. Default is 1.

        Returns
        -------
        numpy.ndarray
            (N, P) fitted points.
        """
        stage, params = self.stage, self.parameters
        direct, n_direct, N = np.array(self.direct), len(self.direct), len(x0)
        gu, Hu, U0 = captured["gu"], captured["Hu"], captured["U0"]
        dirs = np.concatenate([params.scale[direct], np.ones(stage.n_engine)])
        C = np.zeros((len(stage.inputs), len(params)))
        for col, i in enumerate(self.stage_index):
            if i >= 0:
                C[col, i] = 1.0

        def model(X, with_jac):
            k = len(X) // N                                              # X: N rows, or k x N candidates
            theta = params.theta(np.tile(base, (k, 1)), np.tile(free, (k, 1)), X)
            x = self.stage_inputs(theta)
            y, J = stage.values_and_jac(x) if with_jac else (stage.values(x), None)
            s = (np.concatenate([theta[:, direct], y[:, :stage.n_engine]], axis=1) - U0) / dirs
            F = captured["c"] + s @ gu + 0.5 * np.einsum("bu,uv,bv->b", s, Hu, s) + self._stage_chi2(theta, y)
            return theta, y, J, s, np.where(np.isfinite(F), F, np.inf)

        X, lam, ladder = np.array(x0, float), np.full(N, 1e-2), np.array([1.0, 30.0, 1e3])
        t0, small = time.perf_counter(), 0
        for it in range(nit):
            theta, y, J, s, F = model(X, True)
            g, H = chain_rule(theta, free, gu[None] + s @ Hu, np.broadcast_to(Hu, (N,) + Hu.shape), y, J, None,
                              params.scale, direct, C, stage.n_engine, stage.curv, self.stage_likelihood)
            cand = np.asarray(lm.lm_candidates(g, H, X, xlo, xhi, lam, ladder, 3.0)[0])
            Fc = model(cand.reshape(-1, X.shape[1]), False)[4].reshape(len(ladder), N)
            k = np.argmin(Fc, axis=0)
            better = Fc[k, np.arange(N)] < F
            X = np.where(better[:, None], cand[k, np.arange(N)], X)
            lam = np.where(better, np.maximum(lam * ladder[k] / 10.0, 1e-6), lam * 1e3)
            Fn = np.where(better, Fc[k, np.arange(N)], F)
            print(f"[surrogate] it{it}: model chi2 min {Fn.min():.2f} median {np.median(Fn):.2f} max {Fn.max():.2f}; "
                  f"{int(better.sum())}/{N} rows moved ({time.perf_counter() - t0:.0f}s)", flush=True)
            small = small + 1 if (not better.any() or np.max(F - Fn) < ftol) else 0
            if small >= patience:
                break
        return X

    # ---------------- one point, for samplers ----------------
    def chi2(self, theta, nuisance=None):
        chi2 = 0.0
        if self.stage is None:
            params = self.theta_map(theta)
        else:
            x = jnp.stack([theta[i] if i >= 0 else v for i, v in zip(self.stage_index, self.stage_const)])
            y = self.stage._one(x)
            params = self.u_map(jnp.concatenate([theta[jnp.array(self.direct)], y[:self.stage.n_engine]]))
            if self.stage_likelihood is not None:
                chi2 = self.stage_likelihood.data_chi2(y) + self.stage_likelihood.prior(theta)
        nuisance = {} if nuisance is None else self.nuisances.nuisance(nuisance)
        return chi2 + self.nuisances.likelihood.penalized_chi2(self.theory.run_one(params), nuisance)
