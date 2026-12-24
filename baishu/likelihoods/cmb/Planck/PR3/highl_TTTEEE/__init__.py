"""Planck 2018 high-ell TT,TE,EE, full plik: 21 floated nuisances and 26 fixed.

chi2 includes the joint SZ prior, ksz_norm + 1.6 A_sz ~ N(9.5, 3.0), which Cobaya adds to every Planck
high-ell plik likelihood: only this likelihood has those nuisances, so it adds the penalty itself. The
Gaussian priors on single nuisances are left to LikelihoodCombination, like everywhere else.

The clik file and every nuisance value are in highl_TTTEEE.yaml, next to this file.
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

CONFIG = yaml.safe_load((Path(__file__).parent / "highl_TTTEEE.yaml").read_text())
FILE = CONFIG["clik_file"]


class highl_TTTEEE(Likelihood):
    # Priors and bounds stay as the lists YAML reads them as; LikelihoodCombination compares them as tuples.
    nuisance_default = {k: v["default"] for k, v in CONFIG["nuisance"].items()}
    nuisance_prior = {k: v["prior"] for k, v in CONFIG["nuisance"].items() if "prior" in v}
    nuisance_bounds = {k: v["bounds"] for k, v in CONFIG["nuisance"].items()}
    nuisance_scale = {k: v["scale"] for k, v in CONFIG["nuisance"].items() if "scale" in v}
    fixed = CONFIG["fixed"]

    lkl: object = eqx.field(static=True)   # the clipy likelihood
    lmax: int = eqx.field(static=True)

    def __init__(self):
        self.lkl = clipy.clik(f"{data_path('planck')}/{FILE}")
        # clipy's rows are TT, EE, BB, TE, TB, EB; this file reads TT, EE and TE.
        assert [l >= 0 for l in self.lkl.lmax] == [True, True, False, True, False, False]
        self.lmax = int(max(self.lkl.lmax))

    @property
    def l_max(self):
        return self.lmax

    def unpenalized_chi2(self, out, nuisance={}):
        """nuisance overrides any floated or fixed default; anything left out keeps its default."""
        nuis = self.nuisance_default | self.fixed | nuisance

        tcmb2 = (out.params["TCMB0"] / kB * 1e6)**2
        to_muK2 = lambda c: jnp.concatenate([jnp.zeros(2), c]) * tcmb2   # pad output with l=0 and l=1, and change units.
        L = self.lmax + 1
        z = jnp.zeros(L)
        block = jnp.stack([to_muK2(out.ClTT)[:L], to_muK2(out.ClEE)[:L], z, to_muK2(out.ClTE)[:L], z, z])
        # Called without chi2_mode, so it returns ln L (with it, clipy's Commander returns chi2 instead).
        ln_l = self.lkl(block, {k: nuis[k] for k in self.lkl.extra_parameter_names})
        # The joint prior(s) from the YAML: Gaussian penalties on linear combinations of nuisances.
        joint = sum(((sum(c * nuis[k] for k, c in j["coeffs"].items()) - j["mean"]) / j["sigma"]) ** 2
                    for j in CONFIG["joint_prior"])
        return -2.0 * ln_l + joint
