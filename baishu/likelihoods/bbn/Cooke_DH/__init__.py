"""Primordial deuterium, Cooke et al. 2018: a Gaussian measurement of D/H against LINX's BBN prediction.

Reads out.params["DH"] (the plain ratio D/H), which the LINX run puts there; the CMB stage does not use it.
LINX's nuisances (tau_n_fac and the rate shifts q0..q11) are inputs to that run, not to this chi2: they
are declared here for their priors, which LikelihoodCombination applies once however many BBN likelihoods
declare them, so a profiler floats them alongside everything else.

The measurement and the nuisance values are in Cooke_DH.yaml, next to this file.
"""
from pathlib import Path

import jax
import yaml

from baishu.likelihoods.base import Likelihood

jax.config.update("jax_enable_x64", True)

CONFIG = yaml.safe_load((Path(__file__).parent / "Cooke_DH.yaml").read_text())


class Cooke_DH(Likelihood):
    # Priors and bounds stay as the lists YAML reads them as; LikelihoodCombination compares them as tuples.
    nuisance_default = {k: v["default"] for k, v in CONFIG["nuisance"].items()}
    nuisance_prior = {k: v["prior"] for k, v in CONFIG["nuisance"].items() if "prior" in v}
    nuisance_bounds = {k: v["bounds"] for k, v in CONFIG["nuisance"].items()}
    DH = tuple(CONFIG["Cooke_DH"])   # (mean, sigma) of 1e5 D/H

    def unpenalized_chi2(self, out, nuisance={}):
        assert "DH" in out.params, "out.params has no DH: put LINX's BBN output in the ABCMB params."
        return ((1e5 * out.params["DH"] - self.DH[0]) / self.DH[1]) ** 2
