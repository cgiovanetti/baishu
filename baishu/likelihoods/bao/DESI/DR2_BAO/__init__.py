"""DESI DR2 BAO, all tracers: 13 Gaussian measurements of D_V, D_M and D_H over r_d at 7 effective
redshifts (DESI Collaboration, DR2 Results II, arXiv:2503.14738).

The data are the official mean and covariance from CobayaSampler/bao_data, in data/ (see data/SOURCE);
DR2_BAO.yaml, next to this file, names them.
The distances D_M, D_H and r_d are computed here from the ABCMB Output's Background (out.BG, out.params),
at the 7 effective redshifts, so the Model needs no BAO settings.
"""
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import yaml

from baishu.likelihoods.base import Likelihood

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((HERE / "DR2_BAO.yaml").read_text())
MEAN_FILE, COV_FILE = HERE / CONFIG["mean_file"], HERE / CONFIG["cov_file"]
ROWS = [line.split() for line in open(MEAN_FILE) if not line.startswith("#")]   # z, value, kind


class DR2_BAO(Likelihood):
    z: np.ndarray        # redshift of each measurement
    kind: tuple = eqx.field(static=True)   # DV_over_rs, DM_over_rs or DH_over_rs, per measurement
    mean: jax.Array
    cov_inv: jax.Array
    z_eff: np.ndarray    # the 7 effective redshifts, in increasing order
    which: np.ndarray    # each measurement's position in z_eff

    def __init__(self):
        self.z = np.array([float(r[0]) for r in ROWS])
        self.kind = tuple(r[2] for r in ROWS)
        self.mean = jnp.asarray([float(r[1]) for r in ROWS])
        self.cov_inv = jnp.asarray(np.linalg.inv(np.loadtxt(COV_FILE)))
        self.z_eff = np.unique(self.z)
        self.which = np.searchsorted(self.z_eff, self.z)

    def unpenalized_chi2(self, out, nuisance={}):
        """chi2 of the 13 measurements, from the ABCMB Output's Background and parameters (flat universe):
        D_M = tau0 - tau(z), D_H = c / H(z) = 1 / ((1 + z) aH(z)) with aH in 1/Mpc, r_d at baryon drag."""
        BG, params = out.BG, out.params
        z = jnp.asarray(self.z_eff)
        lna = -jnp.log1p(z)
        D_M = BG.tau0 - jax.vmap(BG.tau)(lna)
        D_H = 1.0 / ((1.0 + z) * jax.vmap(BG.aH, in_axes=(0, None))(lna, params))
        rs_d = BG.rs_d(params)

        dm, dh = D_M[self.which] / rs_d, D_H[self.which] / rs_d
        dv = (self.z * dm**2 * dh) ** (1.0 / 3.0)
        model = jnp.stack([{"DM_over_rs": dm, "DH_over_rs": dh, "DV_over_rs": dv}[k][i] for i, k in enumerate(self.kind)])
        r = model - self.mean
        return r @ self.cov_inv @ r
