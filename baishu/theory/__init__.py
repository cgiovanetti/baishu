"""Theory codes: the Einstein-Boltzmann solver, and stages that run ahead of it.

A solver is a `Theory`. `baishu.theory.abcmb.ABCMB` wraps ABCMB; another solver is wrapped the same way, and
named in the input file's `theory` block by its module path.
"""
import importlib

import equinox as eqx


class Theory(eqx.Module):
    """
    Interface of an Einstein-Boltzmann solver.

    The likelihoods read a solver's output through the attributes of ABCMB's `Output`: the spectra `ClTT`,
    `ClTE`, `ClEE`, `Clpp` (from multipole 2, without the factor l(l+1)/2pi, in units of TCMB0^2), their
    multipoles `l`, the background `BG` and the parameter dict `params`. A batched output has a leading axis
    over the cosmologies on everything but `l`; one with derivatives also has `ClTT_batched_dot` etc., with
    a leading axis over the directions (see `baishu.likelihoods.batched`).
    """

    def run(self, params_list, batch_max=None):
        """
        Evaluate several cosmologies at once.

        Parameters
        ----------
        params_list : list of dict
            The solver's input parameters, one dict per cosmology.
        batch_max : int, optional
            The largest batch the caller will pass, for a solver that sizes its work by it.

        Returns
        -------
        Output
            Batched output.
        """
        raise NotImplementedError

    def run_jvp(self, to_params, points, directions, batch_max=None):
        """
        Evaluate several cosmologies and their forward-mode derivatives along several directions.

        Parameters
        ----------
        to_params : callable
            Maps a vector u to the solver's input parameter dict (a JAX function; an `eqx.Module`).
        points : Array
            (B, n) the vectors u of the cosmologies.
        directions : Array
            (B, m, n) the directions in u, m per cosmology.
        batch_max : int, optional
            As in `run`.

        Returns
        -------
        Output
            Batched output with derivatives.
        """
        raise NotImplementedError

    def run_one(self, params):
        """
        Evaluate one cosmology, as a function JAX can transform (for samplers).

        Parameters
        ----------
        params : dict
            The solver's input parameters.

        Returns
        -------
        Output
        """
        raise NotImplementedError


def get_class(name, package="baishu.theory"):
    """
    The class an input file's `theory` block names.

    Parameters
    ----------
    name : str
        `abcmb` or `linx` (the classes of this package), or `module.Class` for any importable class.
    package : str, optional
        Where short names are looked up.

    Returns
    -------
    type
    """
    builtin = {"abcmb": ("abcmb", "ABCMB"), "linx": ("linx", "LinxStage")}
    if name.lower() in builtin:
        module, cls = builtin[name.lower()]
        return getattr(importlib.import_module(f"{package}.{module}"), cls)
    module, _, cls = name.rpartition(".")
    return getattr(importlib.import_module(module), cls)
