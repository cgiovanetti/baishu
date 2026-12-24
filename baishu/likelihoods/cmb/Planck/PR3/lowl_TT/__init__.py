"""Planck 2018 low-ell TT (ell = 2..29), Commander, through clipy.

The clik file and the nuisance values are in lowl_TT.yaml, next to this file.
"""
from pathlib import Path

import clipy
import equinox as eqx
import jax
import jax.numpy as jnp
import yaml
from abcmb.utils.constants import kB

from baishu.likelihoods.base import Likelihood, data_path

jax.config.update("jax_enable_x64", True)

CONFIG = yaml.safe_load((Path(__file__).parent / "lowl_TT.yaml").read_text())
FILE = CONFIG["clik_file"]


class lowl_TT(Likelihood):
    # Priors and bounds stay as the lists YAML reads them as; LikelihoodCombination compares them as tuples.
    nuisance_default = {k: v["default"] for k, v in CONFIG["nuisance"].items()}
    nuisance_prior = {k: v["prior"] for k, v in CONFIG["nuisance"].items() if "prior" in v}
    nuisance_bounds = {k: v["bounds"] for k, v in CONFIG["nuisance"].items()}
    lkl: object = eqx.field(static=True)   # the clipy likelihood
    lmax: int = eqx.field(static=True)

    def __init__(self):
        self.lkl = clipy.clik(f"{data_path('planck')}/{FILE}")
        # clipy's rows are TT, EE, BB, TE, TB, EB; Commander reads TT only.
        assert [l >= 0 for l in self.lkl.lmax] == [True, False, False, False, False, False]
        self.lmax = int(max(self.lkl.lmax))

    @property
    def l_max(self):
        return self.lmax

    def unpenalized_chi2(self, out, nuisance={}):
        nuis = self.nuisance_default | nuisance
        tcmb2 = (out.params["TCMB0"] / kB * 1e6)**2
        to_muK2 = lambda c: jnp.concatenate([jnp.zeros(2), c]) * tcmb2   # pad output with l=0 and l=1, and change units.
        L = self.lmax + 1
        z = jnp.zeros(L)
        block = jnp.stack([to_muK2(out.ClTT)[:L], z, z, z, z, z])
        # Called without chi2_mode, so it returns ln L (with it, Commander returns chi2 instead).
        ln_l = self.lkl(block, {k: nuis[k] for k in self.lkl.extra_parameter_names})
        return -2.0 * ln_l
