"""Sampling an objective's posterior with blackjax.

The same objective a profile works on (theory, likelihoods and parameters) is sampled instead: every fitted
parameter and every likelihood nuisance is a dimension, with a flat prior inside its bounds (the nuisances' Gaussian
priors are part of chi2).

    posterior = Posterior(objective)
    run_sampler(posterior, info)

This needs the objective's `chi2` to be a function JAX can transform end to end, so for a `CosmologyObjective` the
solver's `run_one` must be.
"""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from baishu.input import output_path
from baishu.objective import Objective

jax.config.update("jax_enable_x64", True)


class Posterior(eqx.Module):
    """
    Log-posterior density of an objective, in scaled coordinates.

    A position z holds the fitted parameters and then the likelihood nuisances, each as (value - ref) / scale.

    Attributes
    ----------
    objective : Objective
        The chi2.
    names : tuple of str
        Name of each dimension.
    ref, scale : Array
        Origin and unit of each dimension.
    lo, hi : Array
        Bounds of each dimension, in physical units (-+inf where open).
    """
    objective : Objective
    names : tuple
    ref : jax.Array
    scale : jax.Array
    lo : jax.Array
    hi : jax.Array

    def __init__(self, objective):
        """
        Parameters
        ----------
        objective : Objective
            The chi2 to sample.
        """
        parameters = objective.parameters
        self.objective = objective
        self.names = tuple(parameters.names) + tuple(objective.nuisance_names)
        parts = [(parameters.ref, parameters.scale, parameters.lo, parameters.hi)]
        if objective.nuisance_names:
            nuisances = objective.nuisances
            parts.append((nuisances.default, nuisances.scale, nuisances.lo, nuisances.hi))
        self.ref, self.scale, self.lo, self.hi = (jnp.concatenate([jnp.asarray(p[k]) for p in parts]) for k in range(4))

    def physical(self, z):
        """The physical values of a position."""
        return self.ref + self.scale * z

    def __call__(self, z):
        """
        Log-density at a position.

        Parameters
        ----------
        z : Array
            Position, in scaled coordinates.

        Returns
        -------
        float
            -chi2 / 2 inside the bounds, -inf outside.
        """
        D = len(self.objective.parameters)
        values = self.physical(z)
        inside = jnp.all((values >= self.lo) & (values <= self.hi))
        values = jnp.clip(values, self.lo, self.hi)            # chi2 is only ever evaluated inside the bounds
        chi2 = self.objective.chi2(values[:D], values[D:] if len(self.names) > D else None)
        return jnp.where(inside, -0.5 * chi2, -jnp.inf)


def run_sampler(posterior, info):
    """
    Sample a posterior with a blackjax algorithm and its window adaptation.

    Parameters
    ----------
    posterior : Posterior
        The log-density.
    info : dict
        The input of the run, with a `sampler` block (`baishu.input.load_sampler_specs`).

    Returns
    -------
    dict
        names; samples (chains, samples, dimensions) in physical units; logdensity (chains, samples). Also
        written to <output>.samples.npz.
    """
    import blackjax

    specs = info["sampler"]
    algorithm = getattr(blackjax, specs["algorithm"])
    keys = jax.random.split(jax.random.key(specs["seed"]), specs["num_chains"])
    samples, logdensity = [], []
    for chain, key in enumerate(keys):
        key_init, key_warmup, key_sample = jax.random.split(key, 3)
        start = specs["init_spread"] * jax.random.normal(key_init, posterior.ref.shape)
        warmup = blackjax.window_adaptation(algorithm, posterior, **specs["options"])
        (state, tuned), _ = warmup.run(key_warmup, start, num_steps=specs["num_warmup"])
        step = algorithm(posterior, **tuned).step

        def one(state, key):
            state, _ = step(key, state)
            return state, (state.position, state.logdensity)

        _, (z, logp) = jax.lax.scan(one, state, jax.random.split(key_sample, specs["num_samples"]))
        samples.append(jax.vmap(posterior.physical)(z))
        logdensity.append(logp)
        print(f"[sampler] chain {chain}: mean log-density {float(jnp.mean(logp)):.3f}", flush=True)
    result = dict(names=np.array(posterior.names), samples=np.stack(samples), logdensity=np.stack(logdensity))
    np.savez(output_path(info, "samples.npz"), **result)
    return result
