"""ABCMB as baishu's Einstein-Boltzmann solver."""
import os

import equinox as eqx
import jax
import numpy as np

import abcmb
from abcmb import species
from abcmb.main import Model
from abcmb.utils.type_helpers import _to_float

from baishu.theory import Theory

jax.config.update("jax_enable_x64", True)


class ABCMB(Theory):
    """
    ABCMB, called in batches.

    Attributes
    ----------
    model : abcmb.main.Model
        The ABCMB model.
    n_dev : int
        Number of GPUs the batches are split over (1 without a GPU).
    massive_nu : bool
        Whether the model has the MassiveNeutrino species.
    k_chunk_adapt : bool
        Whether the wavenumbers per perturbation kernel grow when a batch is smaller than the largest one.
    jvp_spectra_chunk : int or None
        Cosmologies per device in each call of the spectrum stage of a derivative pass.
    """
    model : Model
    n_dev : int
    massive_nu : bool
    k_chunk_adapt : bool
    jvp_spectra_chunk : int

    def __init__(self, likelihood=None, user_species=(), rtol=1e-5, k_chunk_adapt=True, jvp_spectra_chunk=4,
                 **specs):
        """
        Parameters
        ----------
        likelihood : LikelihoodCombination, optional
            The likelihoods of the run: without `l_max` in `specs`, the spectra are computed up to the highest
            multipole these read.
        user_species : sequence, optional
            Species beyond ABCMB's own, as classes or as names in `abcmb.species` (e.g. `MassiveNeutrino`).
        rtol : float, optional
            Relative tolerance of the perturbation solves (`rtol_large_k_PE`; `atol_large_k_PE` is a hundredth
            of it, `rtol_small_k_PE` at most 1e-5). Default is 1e-5.
        k_chunk_adapt : bool, optional
            If True (default), a batch smaller than the largest one solves more wavenumbers per kernel, up to
            the largest batch's memory. False always uses ABCMB's 100.
        jvp_spectra_chunk : int or None, optional
            `spectra_chunk` of `run_parallel_cosmologies_jvp`: sets the peak memory of a derivative pass.
            Default is 4.
        **specs
            ABCMB `Model` options. Where a profile needs something other than ABCMB's default, the default
            here differs: `lna_grid_mode="recomb"`, `max_steps_PE=16384`, `PE_solver="fixediter_kvaerno5"`,
            and `k_grid="dense"` unless `ksets` names a sparse design.
        """
        specs = dict(specs)
        if "l_max" not in specs and likelihood is not None and likelihood.l_max is not None:
            specs["l_max"] = int(likelihood.l_max)
        specs.setdefault("rtol_large_k_PE", rtol)
        specs.setdefault("atol_large_k_PE", rtol * 1e-2)
        specs.setdefault("rtol_small_k_PE", min(1e-5, rtol))
        specs.setdefault("max_steps_PE", 16384)
        specs.setdefault("lna_grid_mode", "recomb")
        specs.setdefault("PE_solver", "fixediter_kvaerno5")
        specs.setdefault("bbn_type", "")
        specs.setdefault("k_grid", "sparse" if "ksets" in specs else "dense")
        if specs["k_grid"] == "sparse" and os.path.exists(str(specs.get("ksets", ""))):
            specs["ksets"] = os.path.abspath(specs["ksets"])
        user_species = tuple(getattr(species, s) if isinstance(s, str) else s for s in user_species or ())
        self.massive_nu = species.MassiveNeutrino in user_species
        self.model = Model(user_species=user_species or None, **specs)
        try:
            self.n_dev = max(1, len(jax.devices("gpu")))
        except RuntimeError:
            self.n_dev = 1
        self.k_chunk_adapt = k_chunk_adapt
        self.jvp_spectra_chunk = jvp_spectra_chunk
        print(f"[abcmb] ABCMB {os.path.dirname(abcmb.__file__)}: " + ", ".join(f"{k} {v}" for k, v in specs.items())
              + f"; {self.n_dev} device(s)", flush=True)

    def check_fixed(self, fixed):
        """
        Raise if the fixed parameters ask for something the model was not built with.

        Parameters
        ----------
        fixed : dict
            The fixed input parameters of the run.
        """
        # ABCMB evolves a massive neutrino only when the MassiveNeutrino species is passed; with N_nu_massive > 0
        # alone it puts all of Neff into massless neutrinos.
        if float(fixed.get("N_nu_massive", 0)) > 0 and not self.massive_nu:
            raise ValueError(f"N_nu_massive = {fixed['N_nu_massive']} needs user_species: [MassiveNeutrino]; "
                             f"without it ABCMB drops the massive neutrino")

    def k_chunk(self, batch, batch_max):
        """
        Wavenumbers per perturbation kernel for a batch.

        The kernels of a chunk are solved in lockstep, so ABCMB's 100 pays off only once chunk x cosmologies
        per device fills the device; a smaller batch gets larger chunks, up to the lane count of the largest
        batch at 100, so the peak memory does not grow.

        Parameters
        ----------
        batch : int
            Cosmologies in this call.
        batch_max : int or None
            Cosmologies in the largest call.

        Returns
        -------
        int
        """
        if not self.k_chunk_adapt or batch_max is None:
            return 100
        per_dev = lambda b: max(1, -(-b // self.n_dev))
        return max(100, 100 * per_dev(batch_max) // per_dev(batch))

    def run(self, params_list, batch_max=None):
        return self.model.run_parallel_cosmologies(params_list, k_chunk_size=self.k_chunk(len(params_list), batch_max),
                                                   shard=self.n_dev > 1)

    @eqx.filter_jit
    def _derived_and_tangents(self, to_params, points, directions):
        """ABCMB's derived parameter dicts at the points, and their tangents along the directions."""
        derived = lambda u: _to_float(self.model.add_derived_parameters(to_params(u)))
        tangent = jax.vmap(jax.vmap(lambda u, e: jax.jvp(derived, (u,), (e,))[1], (None, 0)), (0, 0))
        return jax.vmap(derived)(points), tangent(points, directions)

    def run_jvp(self, to_params, points, directions, batch_max=None):
        B, m = directions.shape[:2]
        # host arrays: ABCMB places them on its devices itself
        primal, tangent = jax.tree.map(np.asarray, self._derived_and_tangents(to_params, points, directions))
        tangent = eqx.filter(tangent, eqx.is_inexact_array)
        params_list = [jax.tree.map(lambda x: x[b], primal) for b in range(B)]
        params_dots = [jax.tree.map(lambda x: x[:, j], tangent) for j in range(m)]
        return self.model.run_parallel_cosmologies_jvp(params_list, params_dots, k_chunk_size=self.k_chunk(B, batch_max),
                                                       shard=self.n_dev > 1, spectra_chunk=self.jvp_spectra_chunk)

    def run_one(self, params):
        return self.model.run_one_cosmology(params)
