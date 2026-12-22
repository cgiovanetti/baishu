"""LikelihoodCombination: a sum of likelihoods whose nuisances, and their priors, are counted once.

    from baishu.likelihoods.combination import LikelihoodCombination
    combo = LikelihoodCombination(highl_TTTEEE_lite(), lowl_TT(), lowl_EE(), lensing())
    combo.penalized_chi2(out, {"A_planck": 1.001})

Each likelihood's unpenalized_chi2 is its data chi2 (full plik's also has the joint SZ prior, on
nuisances only it has); each declares its nuisances as nuisance_default, nuisance_prior (Gaussian,
(mean, sigma)) and nuisance_bounds. A nuisance shared by several likelihoods, like A_planck, must be
declared the same way in each, and its prior is then counted once: combo.penalized_chi2 is the sum of
the unpenalized chi2s plus the merged priors, just as like.penalized_chi2 is one likelihood's
unpenalized chi2 plus its own priors. Priors and bounds compare as tuples, so a list read from a YAML
file and a tuple written in Python count as the same declaration.
"""
from baishu.likelihoods.base import Likelihood, one_cosmology


class LikelihoodCombination:
    def __init__(self, *likelihoods):
        self.likelihoods = likelihoods
        self.nuisance_default, self.nuisance_prior, self.nuisance_bounds, self.nuisance_scale = {}, {}, {}, {}
        for like in likelihoods:
            for attr in ("nuisance_default", "nuisance_prior", "nuisance_bounds", "nuisance_scale"):
                merged = getattr(self, attr)
                for name, value in getattr(like, attr).items():
                    if attr in ("nuisance_prior", "nuisance_bounds"):
                        value = tuple(value)   # (mean, sigma) or (lo, hi), whether given as a list or a tuple
                    if name in merged and merged[name] != value:
                        raise ValueError(f"{name} has {attr} {merged[name]} in one likelihood and {value} in "
                                         f"{type(like).__module__}.{type(like).__name__}.")
                    merged[name] = value

    def unpenalized_chi2(self, out, nuisance={}):
        """Every likelihood's data chi2. nuisance overrides any default; each likelihood reads only the
        nuisances it uses."""
        one_cosmology(out)
        nuis = self.nuisance_default | nuisance
        return sum(like.unpenalized_chi2(out, nuis) for like in self.likelihoods)

    # The same as for a single likelihood, over the merged nuisances: each prior once, and
    # penalized_chi2 = unpenalized_chi2 + prior_penalty.
    prior_penalty = Likelihood.prior_penalty
    penalized_chi2 = Likelihood.penalized_chi2
