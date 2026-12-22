"""Connects ABCMB's batched calls to these likelihoods, which each take one cosmology.

Values, for several cosmologies at once:

    out = model.run_parallel_cosmologies(params_list)
    chi2 = [combo.penalized_chi2(row(out, b), nuisance) for b in range(len(params_list))]

Gradients and Hessians, from ABCMB's forward-mode derivatives along a few directions in parameter space.
full_params are the cosmologies' parameters after model.add_derived_parameters, and params_dots has one
dict per direction, both as run_parallel_cosmologies_jvp takes them:

    out = model.run_parallel_cosmologies_jvp(full_params, params_dots)
    rows = linearized_rows(out)
    evaluate = chi2_grad_hessian(combo, free=("A_planck",))     # once; jitted
    value, grad, hess = evaluate(rows[b], nuisance)

evaluate's chi2 is taken on the theory to first order along the directions: every C_ell, every parameter
and every Background table is X(z) = X0 + sum_j z_j dX_j. The nuisances enter exactly. Its variables are
x = (z_1 .. z_n, then the free nuisances), and the gradient and Hessian are at z = 0 and the nuisances
given. The gradient is exact. In the directions the Hessian leaves out the theory's own curvature (for the
spectra it is the Gauss-Newton one), which is what a Levenberg-Marquardt step wants; in the nuisances it
is exact.

The likelihoods without nuisances (DESI BAO, BBN) are evaluated separately, in forward mode only
(split_by_nuisances): DESI computes r_d from the Background, which ABCMB lets be differentiated in forward
mode only (an adaptive ODE solve). Having no nuisances, they also stay out of a nuisance fit, so they are
computed once per cosmology rather than at every step of it.

Parameters ABCMB does not compute but carries, like Yp_BBN and DH from a separate LINX run, are linearized
from their tangents in params_dots like everything else, so the BBN likelihoods follow too.
"""
import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
from abcmb.utils.tables import Output

from baishu.likelihoods.combination import LikelihoodCombination

# The Output fields with a leading batch axis in run_parallel_cosmologies (l and k are shared, PT None).
BATCHED = ("ClTT", "ClTE", "ClEE", "Clpp", "ClBB", "Pk", "Pk_nl", "BG", "params")
# The derivatives run_parallel_cosmologies_jvp adds, each with a leading direction axis, then the batch axis.
CLS = ("ClTT", "ClTE", "ClEE", "Clpp", "ClBB")
DOTS = tuple(name + "_batched_dot" for name in CLS + ("BG", "params"))


def pick(x, b):
    """Entry b of every array in x (None stays None)."""
    return None if x is None else jax.tree.map(lambda a: a[b] if eqx.is_array(a) else a, x)


def row(out, b):
    """Cosmology b of a batched Output, as an Output for one cosmology (without derivatives)."""
    names = [name for name in BATCHED if hasattr(out, name)]
    return dataclasses.replace(values_only(out), **{name: pick(getattr(out, name), b) for name in names})


def values_only(out):
    """A batched Output without run_parallel_cosmologies_jvp's derivatives, as from run_parallel_cosmologies."""
    return dataclasses.replace(out, **{name: None for name in DOTS})


def split_by_nuisances(likelihood):
    """The likelihoods of a LikelihoodCombination (or the one likelihood given) in two LikelihoodCombinations:
    those with nuisances, and those without (DESI, BBN). Either is None if empty."""
    likes = getattr(likelihood, "likelihoods", (likelihood,))
    with_nuisances = [like for like in likes if like.nuisance_default]
    without = [like for like in likes if not like.nuisance_default]
    return (LikelihoodCombination(*with_nuisances) if with_nuisances else None,
            LikelihoodCombination(*without) if without else None)


class LinearizedRow(eqx.Module):
    """One cosmology's spectra, parameters and Background (value; for the Background only its floating-point
    arrays, the rest is in BG_rest), and their derivatives along each direction (tangent: the same names, each
    with a leading direction axis)."""
    value: dict
    tangent: dict
    BG_rest: eqx.Module
    l: jax.Array

    def output(self, z):
        """The Output at steps z (one per direction), to first order."""
        fields = jax.tree.map(lambda x0, dx: x0 + jnp.tensordot(z, dx, axes=1), self.value, self.tangent)
        fields.setdefault("Clpp", None)
        fields.setdefault("ClBB", None)
        BG = eqx.combine(fields.pop("BG"), self.BG_rest)
        return Output(**fields, BG=BG, Pk=None, l=self.l, k=None, PT=None)


def linearized_rows(out):
    """One LinearizedRow per cosmology, from run_parallel_cosmologies_jvp's Output."""
    names = [name for name in CLS if getattr(out, name) is not None]
    rows = []
    for b in range(out.ClTT.shape[0]):
        value = {name: getattr(out, name)[b] for name in names}
        tangent = {name: getattr(out, name + "_batched_dot")[:, b] for name in names}
        value["params"] = pick(out.params, b)
        tangent["params"] = {k: v[:, b] for k, v in out.params_batched_dot.items()}
        # BG_batched_dot holds the Background's floating-point arrays only (None elsewhere)
        value["BG"], BG_rest = eqx.partition(pick(out.BG, b), eqx.is_inexact_array)
        tangent["BG"] = jax.tree.map(lambda d: d[:, b], out.BG_batched_dot)
        rows.append(LinearizedRow(value, tangent, BG_rest, jnp.asarray(out.l)))
    return rows


def chi2_grad_hessian(likelihood, free=()):
    """A jitted evaluate(row, nuisance) -> (chi2, gradient, Hessian) of likelihood.penalized_chi2 in
    x = (steps along row's directions, then the nuisances named in free), at zero steps and the given
    nuisances. likelihood is a Likelihood or a LikelihoodCombination; nuisances not given take its
    defaults. Build it once and reuse it: each new one compiles again."""
    free = tuple(free)
    with_nuisances, without = split_by_nuisances(likelihood)

    @jax.jit
    def evaluate(row, nuisance):
        n = row.tangent["ClTT"].shape[0]       # number of directions
        m = n + len(free)
        value, grad, hess = 0.0, jnp.zeros(m), jnp.zeros((m, m))

        if with_nuisances is not None:
            def chi2(x):
                nuis = nuisance | {name: x[n + i] for i, name in enumerate(free)}
                return with_nuisances.penalized_chi2(row.output(x[:n]), nuis)

            x0 = jnp.concatenate([jnp.zeros(n), jnp.asarray([nuisance[name] for name in free], dtype=float)])
            value, grad = jax.value_and_grad(chi2)(x0)
            hess = jax.hessian(chi2)(x0)

        if without is not None:
            # forward mode only, through the Background (DESI's r_d); no nuisances, so the directions only
            chi2 = lambda z: without.penalized_chi2(row.output(z))
            z0 = jnp.zeros(n)
            value = value + chi2(z0)
            grad = grad.at[:n].add(jax.jacfwd(chi2)(z0))
            hess = hess.at[:n, :n].add(jax.jacfwd(jax.jacfwd(chi2))(z0))
        return value, grad, hess

    def call(row, nuisance={}):
        nuis = {k: jnp.asarray(v, float) for k, v in (likelihood.nuisance_default | nuisance).items()}
        return evaluate(row, nuis)

    return call
