"""Primordial helium, Aver et al. 2026, "The LBT Y_p Project IV" (arXiv:2601.22238): a Gaussian
measurement of Y_p against LINX's BBN prediction.

Reads out.params["Yp_BBN"] (4 Y_He4), which the LINX run puts there; the CMB stage does not use it.
LINX's nuisances (tau_n_fac and the rate shifts q0..q11) are inputs to that run, not to this chi2: they
are declared here for their priors, which LikelihoodCombination applies once however many BBN likelihoods
declare them, so a profiler floats them alongside everything else.

The measurement and the nuisance values are in LBT_Yp.yaml, next to this file.
"""
from pathlib import Path

import jax
import yaml

from baishu.likelihoods.base import Likelihood

jax.config.update("jax_enable_x64", True)

CONFIG = yaml.safe_load((Path(__file__).parent / "LBT_Yp.yaml").read_text())


class LBT_Yp(Likelihood):
    # Priors and bounds stay as the lists YAML reads them as; LikelihoodCombination compares them as tuples.
    nuisance_default = {k: v["default"] for k, v in CONFIG["nuisance"].items()}
    nuisance_prior = {k: v["prior"] for k, v in CONFIG["nuisance"].items() if "prior" in v}
    nuisance_bounds = {k: v["bounds"] for k, v in CONFIG["nuisance"].items()}
    Yp = tuple(CONFIG["LBT_Yp_BBN"])   # (mean, sigma)

    def unpenalized_chi2(self, out, nuisance={}):
        assert "Yp_BBN" in out.params, "out.params has no Yp_BBN: put LINX's BBN output in the ABCMB params."
        return ((out.params["Yp_BBN"] - self.Yp[0]) / self.Yp[1]) ** 2
