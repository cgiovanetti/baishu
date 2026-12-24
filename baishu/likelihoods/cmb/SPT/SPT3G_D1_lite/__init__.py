"""SPT-3G D1 TT,TE,EE, SPT-lite: foregrounds marginalized, two calibration nuisances. Through candl
(Camphuis et al. 2025, Quan et al. 2025).

Needs candl and a clone of github.com/SouthPoleTelescope/spt_candl_data, set in likelihoods/paths.yaml.

candl's own Gaussian priors are removed, which drops its prior on tau: tau is a cosmological
parameter, to be constrained by data (Planck low-l EE). The Tcal prior is in the YAML instead, and
LikelihoodCombination applies it.

The candl file and the nuisance values are in SPT3G_D1_lite.yaml, next to this file.
"""
import sys
from pathlib import Path

import candl
import equinox as eqx
import jax
import jax.numpy as jnp
import yaml
from abcmb.utils.constants import kB

from baishu.likelihoods.base import Likelihood, data_path

jax.config.update("jax_enable_x64", True)

CONFIG = yaml.safe_load((Path(__file__).parent / "SPT3G_D1_lite.yaml").read_text())
FILE = CONFIG["likelihood_file"]


class SPT3G_D1_lite(Likelihood):
    # Priors and bounds stay as the lists YAML reads them as; LikelihoodCombination compares them as tuples.
    nuisance_default = {k: v["default"] for k, v in CONFIG["nuisance"].items()}
    nuisance_prior = {k: v["prior"] for k, v in CONFIG["nuisance"].items() if "prior" in v}
    nuisance_bounds = {k: v["bounds"] for k, v in CONFIG["nuisance"].items()}
    like: object = eqx.field(static=True)   # the candl likelihood
    ell: jax.Array

    def __init__(self):
        spt_candl_data_path = data_path("spt_candl_data")
        # The likelihood file names its transformations as modules of the spt_candl_data package.
        if spt_candl_data_path not in sys.path:
            sys.path.insert(0, spt_candl_data_path)
        self.like = candl.Like(f"{spt_candl_data_path}/{FILE}")
        self.like.priors = []   # data only: candl's tau prior is dropped; LikelihoodCombination applies the Tcal prior
        assert set(self.like.required_nuisance_parameters) == set(self.nuisance_default)
        self.ell = jnp.arange(2, self.like.ell_max + 1)   # candl's theory grid starts at ell = 2

    @property
    def l_max(self):
        return int(self.ell[-1])

    def unpenalized_chi2(self, out, nuisance={}):
        nuis = self.nuisance_default | nuisance

        tcmb2 = (out.params["TCMB0"] / kB * 1e6)**2
        n = self.ell.size   # ABCMB's ell also starts at 2, so its first n entries are candl's grid
        to_Dl = lambda c: c[:n] * tcmb2 * self.ell * (self.ell + 1) / (2 * jnp.pi)   # D_ell in muK^2
        params = {k: nuis[k] for k in self.like.required_nuisance_parameters}
        params["Dl"] = {"TT": to_Dl(out.ClTT), "TE": to_Dl(out.ClTE), "EE": to_Dl(out.ClEE)}
        # candl's log_like returns ln L, despite its docstring.
        return -2.0 * self.like.log_like(params)
