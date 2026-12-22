"""LINX for many cosmologies at once, on the CPU, ahead of ABCMB.

ABCMB's bbn_type="linx" runs LINX inside add_derived_parameters, one cosmology at a time. Here LINX runs
first, for a whole batch, as its own jitted, vmapped program on the host CPU. ABCMB then runs with
bbn_type="" and takes LINX's YHe, Neff and T_nu_massless as inputs: add_derived_parameters does with them
exactly what its LINX branch does after LINX. LINX's primordial abundances, Yp_BBN (4 Y_He4) and D/H, are
returned too, for the BBN likelihoods (likelihoods/bbn).

    linx = LinxBatch()
    y = linx.values(x)                      # x (B, 15): IN -> y (B, 5): OUT
    y, J = linx.values_and_jac(x)           # and J (B, 5, 15) = dy / dx

IN = (omega_b, Delta_Neff_init, tau_n_fac, q0, ..., q11): the cosmology's two, then LINX's nuisances, the
neutron-lifetime factor and one log-normal rate shift per reaction of the network (in sigmas).
OUT = (YHe, Neff, T_nu_massless, Yp_BBN, DH): YHe is the CMB's mass fraction, DH the plain ratio D/H.
The derivatives of a cosmology's ABCMB inputs along a direction dx are then J[:3] @ dx (the chain rule).

The LINX models are the ones ABCMB builds for bbn_type="linx" (abcmb/main.py and abcmb/model_helpers.py), but
the nuclear network is solved 100x more tightly than LINX's default (rtol 1e-8, atol 1e-11, as in ABCMB-k's
profiles). At the default, YHe moves by ~1e-5 relative with the batch's size and make-up (rounding changes
which steps the adaptive solver accepts), and dYHe/dDelta_Neff_init by ~0.3%; the values then agree with
ABCMB's own LINX to its accuracy, ~1e-5. The network is key_recommended (LINX's default: PRIMAT 2023 with the
Chen et al. 2025 n(p,g)d rate and updated d(p,g)3He and d+d rates); ABCMB's own default is key_PRIMAT_2023.

The Jacobian is forward-mode: along Delta_Neff_init through the background and then the nuclear network, and
along the network-only inputs (omega_b, tau_n_fac, the q's) through the network alone, with the background
held (it does not depend on them; a derivative through the background with a zero tangent gives NaN). Neff
and T_nu_massless depend on Delta_Neff_init alone.

lineax's linear solves are made non-throwing for the whole process (as in ABCMB-k's scan/bbn_stage.py).
optimistix's implicit-function jvp of the network's implicit stages solves with throw=True although diffrax
calls the root find with throw=False: a Newton stage that diverges, which the primal handles by rejecting the
step, then raises in the TANGENT, or with EQX_ON_ERROR=nan makes the whole vmapped chunk NaN (every chunk of a
lcdm_neff run did). Without the throw, that stage's garbage tangent is discarded with its rejected step.

A batch is cut into chunks of `chunk` cosmologies, the last one padded, so one shape is compiled. If a solver
fails in one cosmology of a chunk anyway, equinox (with EQX_ON_ERROR=nan) makes the whole chunk NaN; those
cosmologies are then computed again one at a time.

EM-coupled thermal relic (g_chi != 0; LINX's BackgroundModel(g_chi, chi_is_boson), Kvaerno5 background): a particle
chi of mass m_chi = 10**log10_m_chi MeV in equilibrium with the photons and electrons, whose annihilation heats the
plasma relative to the decoupled neutrinos. IN then has log10_m_chi third: (omega_b, Delta_Neff_init, log10_m_chi,
tau_n_fac, q0..); its Jacobian column goes through the background like Delta_Neff_init's. Without chi nothing here
changes (the same programs as before). curv = background inputs (Delta_Neff_init, log10_m_chi) whose second
derivatives hessian_rows() gives (ABCMB-k scan/bbn_stage.py: forward over forward, the network's derivatives reached
through the background): K[b, :, c, :] = dJ[b] / dx_a for a = curv[c].

With chi the programs are PER ROW (no vmap), the rows of a batch dealt over row_threads host threads, and the Jacobian
is built from ONE background jvp trace (both background inputs' tangents vmapped over it) and ONE network jvp trace
(all tangent directions vmapped over it), not 2 + 3 traces. Measured (bbn_tests/perrow_*.log, linx_chi_compile_probe):
the vmapped 64-row Jacobian program took 48 min to compile and 295 s per chunk, its second-order program did not finish
compiling in 2 h 50 min; per row: Jacobian compile 3.6 min, 9 s per row, 64 rows in 32 threads 42 s. A failed solve
then costs its own row only, and a row's result does not depend on which rows it is batched with.

threads > 1: a batch's chunks run in that many host threads at once (the same compiled program on the one CPU device).
XLA parallelizes only inside each operation, which a vmapped ODE solve keeps small, so one chunk leaves most cores idle:
measured with chi, 2 chunks of 64 took 129 s back to back and 66 s in 2 threads, 4 chunks 73 s in 4 threads. Each
chunk's result is unchanged (the chunks are the same; only when they run differs).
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

jax.config.update("jax_enable_x64", True)

_lx_linear_solve = lx.linear_solve


def _linear_solve_nothrow(*args, **kwargs):
    kwargs.setdefault("throw", False)
    return _lx_linear_solve(*args, **kwargs)


lx.linear_solve = _linear_solve_nothrow

ETA_FAC = linxconst.Omegabh2_to_eta0 / linxconst.eta0      # eta_fac = omega_b * ETA_FAC, as ABCMB has it
NETWORK_RTOL, NETWORK_ATOL, NETWORK_MAX_STEPS = 1e-8, 1e-11, 16384   # LINX's defaults: 1e-6, 1e-9


class LinxBatch:
    """YHe (the CMB mass fraction), Neff, T_nu_massless / T_CMB, Yp_BBN and D/H from LINX, for a batch of
    (omega_b, Delta_Neff_init, tau_n_fac, q0..q11)."""
    OUT = ("YHe", "Neff", "T_nu_massless", "Yp_BBN", "DH")

    def __init__(self, reaction_net="key_recommended", chunk=16, g_chi=0., chi_is_boson=False, curv=(), threads=1,
                 row_threads=32):
        self.cpu = jax.devices("cpu")[0]
        self.chunk = chunk
        self.threads = int(threads)
        self.row_threads = int(row_threads)
        self.reaction_net = reaction_net
        self.chi = g_chi != 0.
        with jax.default_device(self.cpu):
            if self.chi:
                self.background = BackgroundModel(adjoint=diffrax.ForwardMode, g_chi=g_chi, chi_is_boson=chi_is_boson)
            else:
                self.background = BackgroundModel(adjoint=diffrax.ForwardMode)
            self.network = AbundanceModel(NuclearRates(nuclear_net=reaction_net), adjoint=diffrax.ForwardMode)
            self.n_rates = len(self.network.nuclear_net.reactions)
        self.IN = (("omega_b", "Delta_Neff_init") + (("log10_m_chi",) if self.chi else ()) + ("tau_n_fac",)
                   + tuple(f"q{i}" for i in range(self.n_rates)))
        self.i_tau = self.IN.index("tau_n_fac")
        bad = [n for n in curv if n not in ("Delta_Neff_init", "log10_m_chi") or n not in self.IN]
        if bad or (curv and not self.chi):
            raise ValueError(f"LinxBatch curv {tuple(curv)}: only the background inputs, and only with chi")
        self.curv = tuple(self.IN.index(n) for n in curv)
        if self.chi:                                  # per-row programs (see the module docstring)
            self._values1 = eqx.filter_jit(self._one_chi)
            self._vj1 = eqx.filter_jit(self._vj_fused)
            if self.curv:
                self._vjk1 = eqx.filter_jit(self._vjk_fused)
        else:
            self._values = eqx.filter_jit(jax.vmap(self._one))
            self._values_and_jac = eqx.filter_jit(jax.vmap(self._one_with_jac))
            self._values_and_jac_alone = eqx.filter_jit(self._one_with_jac)

    def _outputs(self, bg, net):
        """OUT from the background bg and the network inputs net = (omega_b, tau_n_fac, q0..): ABCMB's LINX
        branch, and the abundances."""
        t_vec, a_vec, rho_g, rho_nu, rho_NP, P_NP, Neff_vec = bg
        Y = self.network(rho_g, rho_nu, rho_NP, P_NP, t_vec=t_vec, a_vec=a_vec, eta_fac=net[0] * ETA_FAC,
                         tau_n_fac=net[1], nuclear_rates_q=net[2:],
                         rtol=NETWORK_RTOL, atol=NETWORK_ATOL, max_steps=NETWORK_MAX_STEPS)
        YHe_BBN = 4 * Y[5]
        YHe = 1.0 / (4 * cnst.mH / cnst.mHe * (1 / YHe_BBN - 1) + 1)      # the CMB uses the true mass fraction
        T_nu = linxThermo.T_nu(rho_nu[-1]) / linxThermo.T_g(rho_g[-1])
        return jnp.stack([YHe, Neff_vec[-1], T_nu, YHe_BBN, Y[2] / Y[1]])

    @staticmethod
    def _net(x):
        """the network-only inputs of x: omega_b, tau_n_fac, q0.."""
        return jnp.concatenate([x[:1], x[2:]])

    def _one(self, x):
        return self._outputs(self.background(x[1]), self._net(x))

    def _one_with_jac(self, x):
        dneff, net = x[1], self._net(x)
        bg, bg_dot = jax.jvp(self.background, (dneff,), (jnp.ones_like(dneff),))
        y, dy_ddneff = jax.jvp(lambda b: self._outputs(b, net), (bg,), (bg_dot,))
        bg_held = jax.lax.stop_gradient(bg)
        dy_dnet = jax.jacfwd(lambda n: self._outputs(bg_held, n))(net)           # (5, 14)
        J = jnp.concatenate([dy_dnet[:, :1], dy_ddneff[:, None], dy_dnet[:, 1:]], axis=1)
        return y, J                                                               # (5,), (5, 15)

    # ---- with chi: x = (omega_b, Delta_Neff_init, log10_m_chi, tau_n_fac, q0..) ----
    def _bg_chi(self, dneff, log10_m):
        return self.background(dneff, m_chi=10.0 ** log10_m)

    def _net_chi(self, x):
        """the network-only inputs of x with chi: omega_b, tau_n_fac, q0.."""
        return jnp.concatenate([x[:1], x[self.i_tau:]])

    def _one_chi(self, x):
        return self._outputs(self._bg_chi(x[1], x[2]), self._net_chi(x))

    def _vj_chi(self, x, hold_bg):
        """value (5,) and Jacobian (5, n_in) with chi: the Delta_Neff_init and log10_m_chi columns through the
        background (one jvp each), the network-only columns by forward mode over the network with the background
        held (hold_bg: stop_gradient on it, as _one_with_jac; False lets an outer jvp reach those columns through
        the background, for the second-order rows)."""
        net = self._net_chi(x)
        bg, bg_dn = jax.jvp(lambda d: self._bg_chi(d, x[2]), (x[1],), (jnp.ones_like(x[1]),))
        _, bg_dm = jax.jvp(lambda m: self._bg_chi(x[1], m), (x[2],), (jnp.ones_like(x[2]),))
        y, y_dn = jax.jvp(lambda b: self._outputs(b, net), (bg,), (bg_dn,))
        y_dm = jax.jvp(lambda b: self._outputs(b, net), (bg,), (bg_dm,))[1]
        bg_n = jax.lax.stop_gradient(bg) if hold_bg else bg
        dy_dnet = jax.jacfwd(lambda n: self._outputs(bg_n, n))(net)              # (5, n_in - 2)
        J = jnp.concatenate([dy_dnet[:, :1], y_dn[:, None], y_dm[:, None], dy_dnet[:, 1:]], axis=1)
        return y, J                                                               # (5,), (5, n_in)

    def _one_with_jac_chi(self, x):
        return self._vj_chi(x, True)

    def _one_vjk(self, x):
        """value (5,), Jacobian (5, n_in) and K (5, n_curv, n_in), K[:, c] = dJ / dx_a for a = curv[c]: one outer
        jvp of _vj_chi(hold_bg=False) per curv input (the tangent reaches the background solve along a, so no
        zero-tangent background solve)."""
        Ks = []
        for a in self.curv:
            (y, J), (_, Ka) = jax.jvp(lambda z: self._vj_chi(z, False), (x,), (jnp.zeros_like(x).at[a].set(1.0),))
            Ks.append(Ka)
        return y, J, jnp.stack(Ks, axis=1)

    def _vj_fused(self, x):
        """value (5,) and Jacobian (5, n_in) with chi from one background jvp trace and one network jvp trace. The
        network's tangent directions: the two background inputs (the background's tangents, zero network tangent) and
        the network-only inputs (zero background tangent, unit network tangent). The background is not held, so an
        outer jvp along a background input reaches every column (the second-order rows, _vjk_fused)."""
        net = self._net_chi(x)
        p0 = jnp.stack([x[1], x[2]])
        bg, bg_t = jax.vmap(lambda t: jax.jvp(lambda p: self._bg_chi(p[0], p[1]), (p0,), (t,)),
                            out_axes=(None, 0))(jnp.eye(2))
        n_net = net.shape[0]
        tb = jax.tree_util.tree_map(lambda a: jnp.concatenate([a, jnp.zeros((n_net,) + a.shape[1:], a.dtype)]), bg_t)
        tn = jnp.concatenate([jnp.zeros((2, n_net)), jnp.eye(n_net)])
        y, dy = jax.vmap(lambda b_t, n_t: jax.jvp(self._outputs, (bg, net), (b_t, n_t)), out_axes=(None, 0))(tb, tn)
        return y, jnp.concatenate([dy[2:3], dy[0:2], dy[3:]]).T      # columns: omega_b, Delta_Neff_init, log10_m_chi, rest

    def _vjk_fused(self, x):
        """value, Jacobian and K (5, n_curv, n_in), K[:, c] = dJ / dx_a for a = curv[c]: one outer jvp of _vj_fused each."""
        Ks = []
        for a in self.curv:
            (y, J), (_, Ka) = jax.jvp(self._vj_fused, (x,), (jnp.zeros_like(x).at[a].set(1.0),))
            Ks.append(Ka)
        return y, J, jnp.stack(Ks, axis=1)

    def _rows(self, fn, x):
        """[fn(row) as numpy for the rows of x], the rows dealt over row_threads host threads (chi: per-row programs)"""
        x = np.asarray(x, float).reshape(-1, len(self.IN))
        rows = [jax.device_put(jnp.asarray(r), self.cpu) for r in x]
        one = lambda r: jax.tree_util.tree_map(np.array, fn(r))
        if self.row_threads > 1 and len(rows) > 1:
            with concurrent.futures.ThreadPoolExecutor(min(self.row_threads, len(rows))) as ex:
                return list(ex.map(one, rows))
        return [one(r) for r in rows]

    def _chunks(self, x):
        """the rows of x (B, 15), in chunks of self.chunk (the last one padded by repeating its last row),
        on the CPU; yields (number of real rows, chunk)"""
        x = np.asarray(x, float).reshape(-1, len(self.IN))
        for s in range(0, len(x), self.chunk):
            xc = x[s:s + self.chunk]
            n = len(xc)
            xc = np.concatenate([xc, np.repeat(xc[-1:], self.chunk - n, axis=0)])
            yield n, jax.device_put(jnp.asarray(xc), self.cpu)

    def _map(self, fn, x):
        """[fn(n, xc) for the chunks (n real rows, chunk xc) of x], in order; with threads > 1 the chunks run in that
        many host threads at once."""
        chunks = list(self._chunks(x))
        if self.threads > 1 and len(chunks) > 1:
            with concurrent.futures.ThreadPoolExecutor(min(self.threads, len(chunks))) as ex:
                return list(ex.map(lambda c: fn(*c), chunks))
        return [fn(n, xc) for n, xc in chunks]

    def values(self, x):
        """y (B, 5) for x (B, 15)"""
        if self.chi:
            return np.stack(self._rows(self._values1, x))
        return np.concatenate(self._map(lambda n, xc: np.array(self._values(xc))[:n], x))

    def _vj_chunk(self, n, xc):
        y, J = (np.array(a)[:n] for a in self._values_and_jac(xc))
        bad = ~(np.isfinite(y).all(1) & np.isfinite(J).all((1, 2)))
        for i in np.flatnonzero(bad):      # a failed solve NaNs the whole chunk: redo those rows alone
            y[i], J[i] = (np.array(a) for a in self._values_and_jac_alone(xc[i]))
        if bad.any():
            print(f"[linx] {int(bad.sum())} of {n} rows recomputed alone; "
                  f"{int((~np.isfinite(J[bad]).all((1, 2))).sum())} still not finite", flush=True)
        return y, J

    def values_and_jac(self, x):
        """y (B, 5) and J (B, 5, 15) = dy / dx for x (B, 15)"""
        if self.chi:
            out = self._rows(self._vj1, x)
            bad = sum(not (np.isfinite(o[0]).all() and np.isfinite(o[1]).all()) for o in out)
            if bad:
                print(f"[linx] {bad} of {len(out)} rows not finite", flush=True)
            return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])
        out = self._map(self._vj_chunk, x)
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])

    def _k_chunk(self, n, xc):
        K = np.array(self._vjk(xc)[2])[:n]
        bad = ~np.isfinite(K).reshape(n, -1).all(1)
        if bad.any():
            print(f"[linx] Hessian rows non-finite in {int(bad.sum())} of {n} rows (Gauss-Newton alone there)",
                  flush=True)
        return K

    def hessian_rows(self, x):
        """K (B, 5, n_curv, n_in) for x (B, n_in) (chi with curv only). No per-row recomputation: a row whose second-
        order program fails stays non-finite and the caller keeps Gauss-Newton alone for it."""
        if self.chi:
            K = np.stack([o[2] for o in self._rows(self._vjk1, x)])
            bad = int((~np.isfinite(K).reshape(len(K), -1).all(1)).sum())
            if bad:
                print(f"[linx] Hessian rows non-finite in {bad} of {len(K)} rows (Gauss-Newton alone there)", flush=True)
            return K
        return np.concatenate(self._map(self._k_chunk, x))
