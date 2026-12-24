"""Planck 2018 low-ell EE (ell = 2..29), SimAll.

clipy's own table, but evaluated with a cubic spline: clipy's floor lookup has an exactly zero
gradient. The spline equals clipy's value on the table nodes.

The clik file and the nuisance values are in lowl_EE.yaml, next to this file.
"""
from pathlib import Path

import clipy
import equinox as eqx
import jax
import jax.numpy as jnp
import yaml
from abcmb.utils.constants import kB
from interpax import Interpolator1D, interp1d

from baishu.likelihoods.base import Likelihood, data_path

jax.config.update("jax_enable_x64", True)

CONFIG = yaml.safe_load((Path(__file__).parent / "lowl_EE.yaml").read_text())
FILE = CONFIG["clik_file"]


class lowl_EE(Likelihood):
    # Priors and bounds stay as the lists YAML reads them as; LikelihoodCombination compares them as tuples.
    nuisance_default = {k: v["default"] for k, v in CONFIG["nuisance"].items()}
    nuisance_prior = {k: v["prior"] for k, v in CONFIG["nuisance"].items() if "prior" in v}
    nuisance_bounds = {k: v["bounds"] for k, v in CONFIG["nuisance"].items()}
    ee_lmin: int = eqx.field(static=True)
    ee_lmax: int = eqx.field(static=True)
    ee_step: float = eqx.field(static=True)
    ee_llp1: jax.Array
    ee_table: jax.Array
    ee_nodes: jax.Array
    ee_derivs: jax.Array

    def __init__(self):
        ee = clipy.clik(f"{data_path('planck')}/{FILE}")._internal
        self.ee_lmin, self.ee_lmax, self.ee_step = ee.lmin, ee.lmax, ee.stepEE
        self.ee_llp1 = ee.llp1                                        # ell(ell+1)/2pi
        self.ee_table = ee.probEE.T                                   # (steps, ell)
        self.ee_nodes = jnp.arange(self.ee_table.shape[0], dtype=jnp.float64)
        # Spline coefficients once, here: inside the traced function they make the compile very slow.
        self.ee_derivs = Interpolator1D(self.ee_nodes, self.ee_table, method="cubic").derivs["fx"]

    @property
    def l_max(self):
        return int(self.ee_lmax)

    def unpenalized_chi2(self, out, nuisance={}):
        """clipy's SimAll with its floor lookup replaced by a spline: x = D_ell / A_planck^2 / step."""
        nuis = self.nuisance_default | nuisance
        tcmb2 = (out.params["TCMB0"] / kB * 1e6)**2
        cl_ee = jnp.concatenate([jnp.zeros(2), out.ClEE]) * tcmb2   # pad output with l=0 and l=1, and change units.
        x = cl_ee[self.ee_lmin: self.ee_lmax + 1] * self.ee_llp1 / nuis["A_planck"]**2 / self.ee_step
        x = jnp.clip(x, 0.0, self.ee_nodes[-2])
        ln_p = jax.vmap(lambda q, f, fx: interp1d(q, self.ee_nodes, f, method="cubic", fx=fx),
                        in_axes=(0, 1, 1))(x, self.ee_table, self.ee_derivs)
        return -2.0 * jnp.sum(ln_p)
