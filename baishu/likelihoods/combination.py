"""LikelihoodCombination: a sum of likelihoods whose nuisances, and their priors, are counted once.

    from baishu.likelihoods.combination import LikelihoodCombination
    combo = LikelihoodCombination(highl_TTTEEE_lite(), lowl_TT(), lowl_EE(), lensing())
    combo.penalized_chi2(out, {"A_planck": 1.001})

or, from the `likelihood` block of an input file (name: options, as in baishu.input):

    combo = LikelihoodCombination.from_info({"cmb.Planck.PR3.highl_TTTEEE_lite": None, "bao.DESI.DR2_BAO": None})

Each likelihood's unpenalized_chi2 is its data chi2 (full plik's also has the joint SZ prior, on
nuisances only it has); each declares its nuisances as nuisance_default, nuisance_prior (Gaussian,
(mean, sigma)) and nuisance_bounds. A nuisance shared by several likelihoods, like A_planck, must be
declared the same way in each, and its prior is then counted once: combo.penalized_chi2 is the sum of
the unpenalized chi2s plus the merged priors, just as like.penalized_chi2 is one likelihood's
unpenalized chi2 plus its own priors. Priors and bounds compare as tuples, so a list read from a YAML
file and a tuple written in Python count as the same declaration.
"""
import importlib
import importlib.util
import inspect

import equinox as eqx

from baishu.likelihoods.base import Likelihood, one_cosmology


def get_likelihood_class(name):
    """
    The likelihood class an input file names.

    Parameters
    ----------
    name : str
        A dotted path, either below `baishu.likelihoods` (`cmb.Planck.PR3.lowl_TT`) or of any importable
        module (`mypackage.mylike`), whose last part names both the module and the class in it; or the
        path of the class itself (`mypackage.likes.MyLike`).

    Returns
    -------
    type
        The `Likelihood` subclass.
    """
    last = name.rsplit(".", 1)[-1]
    for module, attr in ((f"baishu.likelihoods.{name}", last), (name, last), (name.rpartition(".")[0], last)):
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            found = False
        if found and hasattr(importlib.import_module(module), attr):   # an error inside the module is raised
            return getattr(importlib.import_module(module), attr)
    raise ImportError(f"no likelihood {name!r}: not below baishu.likelihoods, and not importable as a module "
                      f"or a class")


def build_likelihood(name, options=None):
    """
    Build one likelihood of an input file.

    Parameters
    ----------
    name : str
        The likelihood, as `get_likelihood_class` takes it.
    options : dict, optional
        Arguments of the class's constructor (e.g. `clik`, the folder of a mock data set), and
        replacements for its class attributes (e.g. `nuisance_prior: {A_planck: [1.002, 0.0025]}` to
        recentre a prior, or `DH: [2.527, 0.030]` for another measurement). A dict attribute is updated,
        not replaced.

    Returns
    -------
    Likelihood
    """
    cls = get_likelihood_class(name)
    options = dict(options or {})
    init_args = set(inspect.signature(cls.__init__).parameters) - {"self"}
    kwargs = {k: options.pop(k) for k in list(options) if k in init_args}
    unknown = [k for k in options if not hasattr(cls, k)]
    if unknown:
        raise ValueError(f"likelihood {name}: unknown options {unknown}")
    if options:
        overrides = {k: ({**getattr(cls, k), **v} if isinstance(getattr(cls, k), dict) else v)
                     for k, v in options.items()}
        cls = type(cls.__name__, (cls,), overrides)     # the same likelihood, with these attributes replaced
    return cls(**kwargs)


class LikelihoodCombination(eqx.Module):
    """
    A sum of likelihoods.

    Attributes
    ----------
    likelihoods : tuple of Likelihood
        The likelihoods summed.
    nuisance_default : dict
        Default value of every nuisance of the likelihoods.
    nuisance_prior : dict
        Gaussian prior (mean, sigma) of the nuisances that have one.
    nuisance_bounds : dict
        Bounds (lo, hi) of the nuisances.
    nuisance_scale : dict
        Typical step of the flat-prior nuisances that declare one.
    """
    likelihoods : tuple
    nuisance_default : dict
    nuisance_prior : dict
    nuisance_bounds : dict
    nuisance_scale : dict

    def __init__(self, *likelihoods):
        """
        Parameters
        ----------
        *likelihoods : Likelihood
            The likelihoods to sum. A nuisance several of them declare must be declared identically.
        """
        self.likelihoods = tuple(likelihoods)
        merged = {attr: {} for attr in ("nuisance_default", "nuisance_prior", "nuisance_bounds", "nuisance_scale")}
        for like in likelihoods:
            for attr, values in merged.items():
                for name, value in getattr(like, attr).items():
                    if attr in ("nuisance_prior", "nuisance_bounds"):
                        value = tuple(value)   # (mean, sigma) or (lo, hi), whether given as a list or a tuple
                    if name in values and values[name] != value:
                        raise ValueError(f"{name} has {attr} {values[name]} in one likelihood and {value} in "
                                         f"{type(like).__module__}.{type(like).__name__}.")
                    values[name] = value
        self.nuisance_default = merged["nuisance_default"]
        self.nuisance_prior = merged["nuisance_prior"]
        self.nuisance_bounds = merged["nuisance_bounds"]
        self.nuisance_scale = merged["nuisance_scale"]

    @classmethod
    def from_info(cls, info):
        """
        Build the combination an input file's `likelihood` block describes.

        Parameters
        ----------
        info : dict
            Likelihood name -> options (or None), as `build_likelihood` takes them.

        Returns
        -------
        LikelihoodCombination
        """
        return cls(*(build_likelihood(name, options) for name, options in info.items()))

    @property
    def l_max(self):
        """The highest multipole any of the likelihoods reads; None if none reads the spectra."""
        needed = [like.l_max for like in self.likelihoods if like.l_max is not None]
        return max(needed) if needed else None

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
