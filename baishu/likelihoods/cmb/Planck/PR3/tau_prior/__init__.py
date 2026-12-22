"""A Gaussian measurement of tau_reion, the stand-in for Planck's low-ell EE in runs on mock data sets.

Reads out.params["tau_reion"]. No nuisances. The measurement is in tau_prior.yaml, next to this file;
tau_prior(mean) moves its centre (a mock data set's redrawn value), keeping its sigma.
"""
from pathlib import Path

import equinox as eqx
import jax
import yaml

from baishu.likelihoods.base import Likelihood

jax.config.update("jax_enable_x64", True)

CONFIG = yaml.safe_load((Path(__file__).parent / "tau_prior.yaml").read_text())


class tau_prior(Likelihood):
    tau: tuple = eqx.field(static=True)   # (mean, sigma)

    def __init__(self, mean=None):
        m, s = CONFIG["tau_reion"]
        self.tau = (float(m if mean is None else mean), float(s))

    def unpenalized_chi2(self, out, nuisance={}):
        return ((out.params["tau_reion"] - self.tau[0]) / self.tau[1]) ** 2
