"""ACT DR6 TT,TE,EE, CMB-only ("ACT-lite"): foregrounds marginalized, two nuisances. Through candl
(Naess et al. 2025, Louis et al. 2025, Calabrese et al. 2025).

Needs candl and a clone of github.com/Lbalkenhol/candl_data, set in likelihoods/paths.yaml.

candl's own Gaussian priors are removed, which drops its prior on tau: tau is a cosmological
parameter, to be constrained by data (Planck low-l EE). The A_act prior is in the YAML instead, and
LikelihoodCombination applies it.

candl's theory grid runs to ell ~ 8500, but the band-power windows have no weight above a lower
ell (self.ell_needed, found from the windows). The Output only has to reach that; above it the
spectra are zero-padded, which changes nothing because the windows are zero there.

The candl file and the nuisance values are in ACT_DR6_lite.yaml, next to this file.
"""
from pathlib import Path

import candl
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from abcmb.utils.constants import kB

from baishu.likelihoods.base import Likelihood, data_path

jax.config.update("jax_enable_x64", True)

CONFIG = yaml.safe_load((Path(__file__).parent / "ACT_DR6_lite.yaml").read_text())
FILE = CONFIG["likelihood_file"]


class ACT_DR6_lite(Likelihood):
    # Priors and bounds stay as the lists YAML reads them as; LikelihoodCombination compares them as tuples.
    nuisance_default = {k: v["default"] for k, v in CONFIG["nuisance"].items()}
    nuisance_prior = {k: v["prior"] for k, v in CONFIG["nuisance"].items() if "prior" in v}
    nuisance_bounds = {k: v["bounds"] for k, v in CONFIG["nuisance"].items()}
    like: object = eqx.field(static=True)   # the candl likelihood
    ell: jax.Array
    ell_needed: int = eqx.field(static=True)

    def __init__(self):
        self.like = candl.Like(f"{data_path('candl_data')}/{FILE}")
        self.like.priors = []   # data only: candl's tau prior is dropped; LikelihoodCombination applies the A_act prior
        assert set(self.like.required_nuisance_parameters) == set(self.nuisance_default)
        self.ell = jnp.arange(2, self.like.ell_max + 1)   # candl's theory grid starts at ell = 2
        # The highest ell any band-power window gives weight to, over TT, TE and EE.
        weight = np.abs(np.asarray(self.like.window_functions)).sum(axis=(0, 2))   # per theory ell
        self.ell_needed = int(np.asarray(self.ell)[np.nonzero(weight)[0].max()])

    @property
    def l_max(self):
        return self.ell_needed

    def unpenalized_chi2(self, out, nuisance={}):
        nuis = self.nuisance_default | nuisance

        n_needed = self.ell_needed - 1   # entries for ell = 2..ell_needed; ABCMB's ell also starts at 2
        if out.ClTT.shape[-1] < n_needed:
            raise ValueError(f"ACT DR6 needs the Output to reach ell = {self.ell_needed}; raise the model's l_max.")
        tcmb2 = (out.params["TCMB0"] / kB * 1e6)**2
        pad = self.ell.size - n_needed   # zeros above ell_needed, where every window is zero
        to_Dl = lambda c: jnp.pad(c[:n_needed], (0, pad)) * tcmb2 * self.ell * (self.ell + 1) / (2 * jnp.pi)   # muK^2
        params = {k: nuis[k] for k in self.like.required_nuisance_parameters}
        params["Dl"] = {"TT": to_Dl(out.ClTT), "TE": to_Dl(out.ClTE), "EE": to_Dl(out.ClEE)}
        # candl's log_like returns ln L, despite its docstring.
        return -2.0 * self.like.log_like(params)
