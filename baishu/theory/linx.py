"""LINX for many cosmologies at once, on the CPU, ahead of the Einstein-Boltzmann solver.

ABCMB's bbn_type="linx" runs LINX inside add_derived_parameters, one cosmology at a time. Here LINX runs
first, for a whole batch, as its own program on the host CPU. The solver then takes LINX's YHe, Neff and
T_nu_massless as inputs (ABCMB's names, and its conversion of Y_p to the CMB's mass fraction). LINX's primordial
abundances, Yp_BBN (4 Y_He4) and D/H, are returned too, for the BBN likelihoods (likelihoods/bbn).

    linx = LinxStage()
    y = linx.values(x)                      # x (B, 15): linx.inputs -> y (B, 5): linx.outputs
    y, J = linx.values_and_jac(x)           # and J (B, 5, 15) = dy / dx

Delta_Neff_init is the inert radiation at the START of BBN, not the cosmology's Delta Neff: read Neff from the
outputs.

The nuclear network is solved 100x more tightly than LINX's default (rtol 1e-8, atol 1e-11). At the default,
YHe moves by ~1e-5 relative with the batch's size and make-up (rounding changes which steps the adaptive solver
accepts), and its derivatives by more.

The Jacobian is forward-mode: along the background inputs through the background and then the nuclear network,
and along the network-only inputs (omega_b, tau_n_fac, the q's) through the network alone.

lineax's linear solves are made non-throwing for the whole process. optimistix's implicit-function jvp of the
network's implicit stages solves with throw=True although diffrax calls the root find with throw=False: a Newton
stage that diverges, which the primal handles by rejecting the step, then raises in the TANGENT, or with
EQX_ON_ERROR=nan makes the whole vmapped chunk NaN. Without the throw, that stage's garbage tangent is discarded
with its rejected step.
"""
import concurrent.futures

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from abcmb.utils import constants as cnst
from linx import AbundanceModel, BackgroundModel
from linx import const as linxconst
from linx import thermo as linxThermo
from linx.nuclear import NuclearRates

from baishu.input import as_function

jax.config.update("jax_enable_x64", True)

_lx_linear_solve = lx.linear_solve


def _linear_solve_nothrow(*args, **kwargs):
    kwargs.setdefault("throw", False)
    return _lx_linear_solve(*args, **kwargs)


lx.linear_solve = _linear_solve_nothrow

ETA_FAC = linxconst.Omegabh2_to_eta0 / linxconst.eta0      # eta_fac = omega_b * ETA_FAC


class LinxStage(eqx.Module):
    """
    LINX, called in batches on the host CPU.

    Attributes
    ----------
    background : linx.BackgroundModel
        LINX background model.
    network : linx.AbundanceModel
        LINX abundance model.
    inputs : tuple of str
        Names of the inputs, in the order of an input vector: omega_b, Delta_Neff_init, any further
        background inputs, tau_n_fac (the neutron lifetime over LINX's), and one log-normal rate shift per
        reaction of the network, q0, q1, ... (in sigmas).
    outputs : tuple of str
        Names of the outputs: YHe (the CMB's mass fraction), Neff, T_nu_massless (over T_CMB), Yp_BBN and DH
        (the plain ratio D/H).
    engine_inputs : tuple of str
        The inputs the Einstein-Boltzmann solver also takes.
    n_engine : int
        The first `n_engine` outputs are inputs of the Einstein-Boltzmann solver.
    defaults : dict
        Value of the inputs that have a default.
    background_inputs : tuple
        (keyword of the background call, input index, function of that input) for each further background
        input.
    curv : tuple of int
        Indices of the inputs whose second derivatives `hessian_rows` gives.
    per_row : bool
        Whether each cosmology runs as its own program (in `row_threads` host threads) instead of in vmapped
        chunks.
    chunk : int
        Cosmologies per vmapped call.
    threads : int
        Chunks run at once.
    row_threads : int
        Per-row programs run at once.
    rtol, atol : float
        Tolerances of the nuclear network solve.
    max_steps : int
        Maximum number of steps of the nuclear network solve.
    """
    background : BackgroundModel
    network : AbundanceModel
    inputs : tuple
    outputs : tuple
    engine_inputs : tuple
    n_engine : int
    defaults : dict
    background_inputs : tuple = eqx.field(static=True)
    curv : tuple
    per_row : bool
    chunk : int
    threads : int
    row_threads : int
    rtol : float
    atol : float
    max_steps : int
    _values_chunk : callable = eqx.field(static=True)
    _jac_chunk : callable = eqx.field(static=True)
    _jac_alone : callable = eqx.field(static=True)
    _values_row : callable = eqx.field(static=True)
    _jac_row : callable = eqx.field(static=True)
    _hessian_row : callable = eqx.field(static=True)

    def __init__(self, reaction_net="key_recommended", background=None, background_inputs=None, curv=None,
                 per_row=None, chunk=64, threads=1, row_threads=32, rtol=1e-8, atol=1e-11, max_steps=16384):
        """
        Parameters
        ----------
        reaction_net : str, optional
            LINX nuclear network. Default is 'key_recommended'.
        background : dict, optional
            Options of `linx.BackgroundModel`, e.g. for a species beyond the Standard Model.
        background_inputs : dict, optional
            Further inputs of the background call: its keyword -> a function of one input, as a callable or a
            lambda string whose argument names the input, e.g. `{"m_X": "lambda log10_m_X: 10.0**log10_m_X"}`.
        curv : sequence of str, optional
            Background inputs whose second derivatives `hessian_rows` gives. Default: the further background
            inputs.
        per_row : bool, optional
            If True, every cosmology runs as its own program, the rows of a batch dealt over `row_threads` host
            threads: a failed solve then costs its own row only, and a vmapped program with further background
            inputs can take very long to compile. Default: True with further background inputs, else False.
        chunk : int, optional
            Cosmologies per vmapped call; a batch is cut into chunks of this size, the last one padded, so one
            shape is compiled. Default is 64.
        threads : int, optional
            Chunks run at once, in host threads. Default is 1.
        row_threads : int, optional
            Per-row programs run at once. Default is 32.
        rtol, atol : float, optional
            Tolerances of the nuclear network solve. Defaults are 1e-8 and 1e-11.
        max_steps : int, optional
            Maximum number of steps of the nuclear network solve. Default is 16384.
        """
        background_inputs = {k: as_function(f) for k, f in (background_inputs or {}).items()}
        extra = tuple(f.__code__.co_varnames[0] for f in background_inputs.values())
        with jax.default_device(jax.devices("cpu")[0]):
            self.background = BackgroundModel(adjoint=diffrax.ForwardMode, **(background or {}))
            self.network = AbundanceModel(NuclearRates(nuclear_net=reaction_net), adjoint=diffrax.ForwardMode)
        n_rates = len(self.network.nuclear_net.reactions)
        self.inputs = ("omega_b", "Delta_Neff_init") + extra + ("tau_n_fac",) + tuple(f"q{i}" for i in range(n_rates))
        self.outputs = ("YHe", "Neff", "T_nu_massless", "Yp_BBN", "DH")
        self.engine_inputs = ("omega_b",)
        self.n_engine = 3
        self.defaults = {"Delta_Neff_init": 0.0, "tau_n_fac": 1.0} | {f"q{i}": 0.0 for i in range(n_rates)}
        self.background_inputs = tuple((kwarg, 2 + i, f) for i, (kwarg, f) in enumerate(background_inputs.items()))
        curv = extra if curv is None else tuple(curv)
        bad = [n for n in curv if n not in self.inputs[1:self.i_tau]]
        if bad:
            raise ValueError(f"curv {bad}: second derivatives are given along the background inputs "
                             f"{self.inputs[1:self.i_tau]} only")
        self.curv = tuple(self.inputs.index(n) for n in curv)
        self.per_row = bool(extra) if per_row is None else bool(per_row)
        if self.curv and not self.per_row:
            raise ValueError("curv needs per_row: the second derivatives are computed per cosmology")
        self.chunk = int(chunk)
        self.threads = int(threads)
        self.row_threads = int(row_threads)
        self.rtol, self.atol, self.max_steps = rtol, atol, max_steps
        # The compiled programs close over the stage, so that the LINX models are constants of each program and not
        # arguments traced with it: as arguments, the vmapped Jacobian is 8% slower. (A bound method passed to filter_jit
        # directly is a pytree, and its arrays would be traced: hence the lambdas.)
        self._values_chunk = eqx.filter_jit(jax.vmap(self._one))
        self._jac_chunk = eqx.filter_jit(jax.vmap(self._one_with_jac))
        self._jac_alone = eqx.filter_jit(lambda x: self._one_with_jac(x))
        self._values_row = eqx.filter_jit(lambda x: self._one(x))
        self._jac_row = eqx.filter_jit(lambda x: self._one_with_jac_fused(x))
        self._hessian_row = eqx.filter_jit(lambda x: self._one_with_hessian_rows(x))

    @property
    def i_tau(self):
        """Index of tau_n_fac: the inputs before it, but omega_b, are the background's."""
        return self.inputs.index("tau_n_fac")

    def engine_outputs_moved(self, names):
        """
        The outputs the Einstein-Boltzmann solver takes that vary in a run.

        Parameters
        ----------
        names : sequence of str
            The fitted parameters of the run.

        Returns
        -------
        tuple of int
            Indices into `outputs`: YHe always; Neff and T_nu_massless only if a background input is fitted,
            since they depend on the background alone.
        """
        background = any(n in names for n in self.inputs[1:self.i_tau])
        return tuple(range(self.n_engine)) if background else (0,)

    @property
    def reaction_names(self):
        """Names of the network's reactions, in the order of the q's."""
        return tuple(self.network.nuclear_net.reactions_names)

    def _background(self, x):
        extra = {kwarg: f(x[i]) for kwarg, i, f in self.background_inputs}
        return self.background(x[1], **extra)

    def _network_inputs(self, x):
        """The network-only inputs of x: omega_b, tau_n_fac, q0, ..."""
        return jnp.concatenate([x[:1], x[self.i_tau:]])

    def _outputs(self, bg, net):
        """The outputs from the background solution and the network inputs."""
        t_vec, a_vec, rho_g, rho_nu, rho_NP, P_NP, Neff_vec = bg
        Y = self.network(rho_g, rho_nu, rho_NP, P_NP, t_vec=t_vec, a_vec=a_vec, eta_fac=net[0] * ETA_FAC,
                         tau_n_fac=net[1], nuclear_rates_q=net[2:],
                         rtol=self.rtol, atol=self.atol, max_steps=self.max_steps)
        YHe_BBN = 4 * Y[5]
        YHe = 1.0 / (4 * cnst.mH / cnst.mHe * (1 / YHe_BBN - 1) + 1)      # the CMB uses the true mass fraction
        T_nu = linxThermo.T_nu(rho_nu[-1]) / linxThermo.T_g(rho_g[-1])
        return jnp.stack([YHe, Neff_vec[-1], T_nu, YHe_BBN, Y[2] / Y[1]])

    def _one(self, x):
        return self._outputs(self._background(x), self._network_inputs(x))

    def _one_with_jac(self, x):
        """Outputs (5,) and Jacobian (5, n_in), without further background inputs. The network-only columns
        hold the background fixed: it does not depend on them, and a derivative through the background with a
        zero tangent gives NaN."""
        dneff, net = x[1], self._network_inputs(x)
        bg, bg_dot = jax.jvp(self.background, (dneff,), (jnp.ones_like(dneff),))
        y, dy_ddneff = jax.jvp(lambda b: self._outputs(b, net), (bg,), (bg_dot,))
        bg_held = jax.lax.stop_gradient(bg)
        dy_dnet = jax.jacfwd(lambda n: self._outputs(bg_held, n))(net)
        return y, jnp.concatenate([dy_dnet[:, :1], dy_ddneff[:, None], dy_dnet[:, 1:]], axis=1)

    def _one_with_jac_fused(self, x):
        """Outputs (5,) and Jacobian (5, n_in) from one background jvp trace and one network jvp trace. The
        network's tangent directions are the background inputs (the background's tangents, zero network
        tangent) and the network-only inputs (zero background tangent, unit network tangent). The background
        is not held, so an outer jvp along a background input reaches every column."""
        net = self._network_inputs(x)
        n_bg, n_net = self.i_tau - 1, net.shape[0]
        background = lambda p: self._background(jnp.concatenate([x[:1], p, x[self.i_tau:]]))
        bg, bg_t = jax.vmap(lambda t: jax.jvp(background, (x[1:self.i_tau],), (t,)), out_axes=(None, 0))(jnp.eye(n_bg))
        tb = jax.tree.map(lambda a: jnp.concatenate([a, jnp.zeros((n_net,) + a.shape[1:], a.dtype)]), bg_t)
        tn = jnp.concatenate([jnp.zeros((n_bg, n_net)), jnp.eye(n_net)])
        y, dy = jax.vmap(lambda b_t, n_t: jax.jvp(self._outputs, (bg, net), (b_t, n_t)), out_axes=(None, 0))(tb, tn)
        return y, jnp.concatenate([dy[n_bg:n_bg + 1], dy[:n_bg], dy[n_bg + 1:]]).T    # columns in the order of inputs

    def _one_with_hessian_rows(self, x):
        """Outputs, Jacobian and K (5, n_curv, n_in), K[:, c] = dJ / dx_a for a = curv[c]: one outer jvp of
        the fused Jacobian each."""
        Ks = []
        for a in self.curv:
            (y, J), (_, Ka) = jax.jvp(self._one_with_jac_fused, (x,), (jnp.zeros_like(x).at[a].set(1.0),))
            Ks.append(Ka)
        return y, J, jnp.stack(Ks, axis=1)

    def _rows(self, fn, x):
        """[fn(row) for the rows of x], on the CPU, the rows dealt over row_threads host threads."""
        cpu = jax.devices("cpu")[0]
        rows = [jax.device_put(jnp.asarray(r), cpu) for r in np.asarray(x, float).reshape(-1, len(self.inputs))]
        one = lambda r: jax.tree.map(np.array, fn(r))
        if self.row_threads > 1 and len(rows) > 1:
            with concurrent.futures.ThreadPoolExecutor(min(self.row_threads, len(rows))) as ex:
                return list(ex.map(one, rows))
        return [one(r) for r in rows]

    def _chunks(self, fn, x):
        """[fn(n, xc) for the chunks of x], in order: xc is a chunk on the CPU, padded by repeating its last
        row, n its number of real rows. With threads > 1 the chunks run in that many host threads at once (XLA
        parallelizes only inside each operation, which a vmapped ODE solve keeps small)."""
        cpu = jax.devices("cpu")[0]
        x = np.asarray(x, float).reshape(-1, len(self.inputs))
        chunks = []
        for s in range(0, len(x), self.chunk):
            xc = x[s:s + self.chunk]
            pad = np.repeat(xc[-1:], self.chunk - len(xc), axis=0)
            chunks.append((len(xc), jax.device_put(jnp.asarray(np.concatenate([xc, pad])), cpu)))
        if self.threads > 1 and len(chunks) > 1:
            with concurrent.futures.ThreadPoolExecutor(min(self.threads, len(chunks))) as ex:
                return list(ex.map(lambda c: fn(*c), chunks))
        return [fn(n, xc) for n, xc in chunks]

    def values(self, x):
        """
        The outputs of a batch.

        Parameters
        ----------
        x : array
            (B, n_in) inputs, in the order of `inputs`.

        Returns
        -------
        numpy.ndarray
            (B, 5) outputs, in the order of `outputs`.
        """
        if self.per_row:
            return np.stack(self._rows(self._values_row, x))
        return np.concatenate(self._chunks(lambda n, xc: np.array(self._values_chunk(xc))[:n], x))

    def _values_and_jac_chunk(self, n, xc):
        y, J = (np.array(a)[:n] for a in self._jac_chunk(xc))
        bad = ~(np.isfinite(y).all(1) & np.isfinite(J).all((1, 2)))
        for i in np.flatnonzero(bad):      # a failed solve makes the whole chunk NaN: redo those rows alone
            y[i], J[i] = (np.array(a) for a in self._jac_alone(xc[i]))
        if bad.any():
            print(f"[linx] {int(bad.sum())} of {n} rows recomputed alone; "
                  f"{int((~np.isfinite(J[bad]).all((1, 2))).sum())} still not finite", flush=True)
        return y, J

    def values_and_jac(self, x):
        """
        The outputs of a batch and their Jacobian.

        Parameters
        ----------
        x : array
            (B, n_in) inputs.

        Returns
        -------
        tuple (numpy.ndarray, numpy.ndarray)
            (B, 5) outputs and (B, 5, n_in) Jacobian dy / dx.
        """
        if self.per_row:
            out = self._rows(self._jac_row, x)
            bad = sum(not (np.isfinite(o[0]).all() and np.isfinite(o[1]).all()) for o in out)
            if bad:
                print(f"[linx] {bad} of {len(out)} rows not finite", flush=True)
        else:
            out = self._chunks(self._values_and_jac_chunk, x)
        stack = np.stack if self.per_row else np.concatenate
        return stack([o[0] for o in out]), stack([o[1] for o in out])

    def hessian_rows(self, x):
        """
        Second derivatives of the outputs along the `curv` inputs.

        Parameters
        ----------
        x : array
            (B, n_in) inputs.

        Returns
        -------
        numpy.ndarray
            (B, 5, n_curv, n_in), K[b, :, c, :] = dJ[b] / dx_a for a = curv[c]. A row whose program fails
            stays non-finite.
        """
        K = np.stack([o[2] for o in self._rows(self._hessian_row, x)])
        bad = int((~np.isfinite(K).reshape(len(K), -1).all(1)).sum())
        if bad:
            print(f"[linx] second derivatives non-finite in {bad} of {len(K)} rows", flush=True)
        return K
