"""Planck 2018 lensing, the CMB-dependent version for use with primary CMB data.

Reads the lensing potential from out.Clpp, so build the ABCMB Model with lensing=True.
The clik file and the nuisance values are in lensing.yaml, next to this file.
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

CONFIG = yaml.safe_load((Path(__file__).parent / "lensing.yaml").read_text())
FILE = CONFIG["clik_file"]


class lensing(Likelihood):
    # Priors and bounds stay as the lists YAML reads them as; LikelihoodCombination compares them as tuples.
    nuisance_default = {k: v["default"] for k, v in CONFIG["nuisance"].items()}
    nuisance_prior = {k: v["prior"] for k, v in CONFIG["nuisance"].items() if "prior" in v}
    nuisance_bounds = {k: v["bounds"] for k, v in CONFIG["nuisance"].items()}
    lkl: object = eqx.field(static=True)   # the clipy likelihood
    lmax: int = eqx.field(static=True)

    def __init__(self):
        self.lkl = clipy.clik(f"{data_path('planck')}/{FILE}")
        # clipy's lensing rows are pp, TT, EE, BB, TE, TB, EB; this file reads pp, TT, EE and TE.
        assert [l >= 0 for l in self.lkl.lmax] == [True, True, True, False, True, False, False]
        self.lmax = int(max(self.lkl.lmax))

    @property
    def l_max(self):
        return self.lmax

    def unpenalized_chi2(self, out, nuisance={}):
        nuis = self.nuisance_default | nuisance
        if getattr(out, "Clpp", None) is None:
            raise ValueError("The Output has no Clpp: build the ABCMB Model with lensing=True.")
        tcmb2 = (out.params["TCMB0"] / kB * 1e6)**2
        to_muK2 = lambda c: jnp.concatenate([jnp.zeros(2), c]) * tcmb2   # pad output with l=0 and l=1, and change units.
        L = self.lmax + 1
        z = jnp.zeros(L)
        pp = jnp.concatenate([jnp.zeros(2), out.Clpp])[:L]                     # pp is dimensionless
        block = jnp.stack([pp, to_muK2(out.ClTT)[:L], to_muK2(out.ClEE)[:L], z, to_muK2(out.ClTE)[:L], z, z])
        # Called without chi2_mode, so it returns ln L (with it, clipy's Commander returns chi2 instead).
        ln_l = self.lkl(block, {k: nuis[k] for k in self.lkl.extra_parameter_names})
        return -2.0 * ln_l
