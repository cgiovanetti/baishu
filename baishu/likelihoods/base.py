"""Likelihood: the base class every likelihood inherits from; data_path: where its data are;
one_cosmology: refuses a batched Output."""
import os
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import yaml

PATHS = Path(__file__).parent / "paths.yaml"


def data_path(key):
    """The data folder `key` (planck, candl_data or spt_candl_data), as set once in paths.yaml, or in the yaml
    file named by the environment variable LIKELIHOOD_PATHS (for a machine of its own, without editing this one)."""
    paths = Path(os.environ.get("LIKELIHOOD_PATHS", PATHS))
    path = (yaml.safe_load(paths.read_text()) or {}).get(key)
    if not path or not Path(path).is_dir():
        raise FileNotFoundError(f"{key} in {paths} is {path!r}, which is not a folder. Set it there; the comments "
                                f"in {PATHS} say where to get the data.")
    return path


def one_cosmology(out):
    """Raise if out holds several cosmologies, like the Output of run_parallel_cosmologies: the likelihoods
    slice the spectra along their first axis, which there runs over the cosmologies, not over ell."""
    params = getattr(out, "params", None) or {}
    for name, x, ndim in (("ClTT", getattr(out, "ClTT", None), 1), ("BG.tau0", getattr(getattr(out, "BG", None), "tau0", None), 0),
                          ('params["TCMB0"]', params.get("TCMB0"), 0)):
        if x is not None and jnp.ndim(x) != ndim:
            raise ValueError(f"out.{name} has shape {jnp.shape(x)}: this Output holds several cosmologies. "
                             f"Pass one at a time, likelihoods.batched.row(out, b).")


class Likelihood(eqx.Module):
    """penalized_chi2(out, nuisance) is -2 ln L of the likelihood's data plus the Gaussian priors on its
    nuisances; unpenalized_chi2(out, nuisance) is the data part alone.

    A subclass implements unpenalized_chi2(out, nuisance), the data part alone, and declares its nuisances
    by overriding nuisance_default (name -> default value), nuisance_prior (name -> Gaussian prior
    (mean, sigma)), nuisance_bounds (name -> (lo, hi), for the profiler or sampler) and, optionally,
    nuisance_scale (name -> a typical step, for a flat-prior nuisance: its reference-distribution width;
    the profiler conditions its fit with it). These are class
    attributes, not dataclass fields. Anything a subclass sets in __init__ must be declared as a field:
    arrays as plain fields, everything else (clipy and candl objects, integers, strings) as
    eqx.field(static=True).

    LikelihoodCombination calls unpenalized_chi2 of each likelihood and adds the priors once, so a
    nuisance shared by several likelihoods (like A_planck) is penalized once.
    """
    nuisance_default, nuisance_prior, nuisance_bounds, nuisance_scale = {}, {}, {}, {}   # no nuisances

    @property
    def l_max(self):
        """The highest multipole the likelihood reads from the theory's spectra; None if it reads none."""
        return None

    def unpenalized_chi2(self, out, nuisance={}):
        """-2 ln L of the data alone, without the nuisance priors."""
        raise NotImplementedError

    def prior_penalty(self, nuisance={}):
        """The Gaussian penalties on the nuisances; nuisance overrides any default."""
        nuis = self.nuisance_default | nuisance
        return sum(((nuis[k] - mean) / sigma) ** 2 for k, (mean, sigma) in self.nuisance_prior.items())

    def penalized_chi2(self, out, nuisance={}):
        """The data chi2 plus the nuisance priors."""
        one_cosmology(out)
        return self.unpenalized_chi2(out, nuisance) + self.prior_penalty(nuisance)
