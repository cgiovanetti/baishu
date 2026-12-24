"""Planck 2018 high-ell TT,TE,EE (full plik, through clipy) and ACT DR6 TT,TE,EE CMB-only (ACT-lite, through
candl) as one likelihood: P-ACT as published (Louis et al. 2025, arXiv:2503.14452, Sec. 6.3). Planck is
cut to ell < 1000 in TT and < 600 in TE and EE; ACT is used in full, so the overlap that P-ACT neglects
remains (TT 576-999, TE and EE 576-594). act_ell_min in the YAML can also cut ACT, to remove it.

One class in place of a cut full plik plus ACT_DR6_lite. unpenalized_chi2 is the two data chi2s plus full
plik's joint SZ prior; penalized_chi2 adds the Gaussian priors on all nuisances (A_planck, A_act and
plik's). Reads the Planck and candl_data folders from likelihoods/paths.yaml. The Output must reach
ACT's ell_needed (self.act_ell_needed).

The files, the cuts and every nuisance value are in P_ACT_TTTEEE.yaml, next to this file.
"""
from pathlib import Path

import candl
import clipy
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from abcmb.utils.constants import kB

from baishu.likelihoods.base import Likelihood, data_path

jax.config.update("jax_enable_x64", True)

CONFIG = yaml.safe_load((Path(__file__).parent / "P_ACT_TTTEEE.yaml").read_text())


class P_ACT_TTTEEE(Likelihood):
    # Priors and bounds stay as the lists YAML reads them as; LikelihoodCombination compares them as tuples.
    nuisance_default = {k: v["default"] for k, v in CONFIG["nuisance"].items()}
    nuisance_prior = {k: v["prior"] for k, v in CONFIG["nuisance"].items() if "prior" in v}
    nuisance_bounds = {k: v["bounds"] for k, v in CONFIG["nuisance"].items()}
    nuisance_scale = {k: v["scale"] for k, v in CONFIG["nuisance"].items() if "scale" in v}
    fixed = CONFIG["fixed"]

    plik: object = eqx.field(static=True)   # the clipy likelihood, cut
    plik_lmax: int = eqx.field(static=True)
    act: object = eqx.field(static=True)    # the candl likelihood, cut
    act_ell: jax.Array
    act_ell_needed: int = eqx.field(static=True)

    def __init__(self):
        # Planck. clipy traces its jitted call in a self-test before it applies the crop; that trace takes
        # a flat parameter vector, so the (6, L) spectra block below is traced afresh, with the cut data
        # (checks/check_p_act.py verifies it).
        self.plik = clipy.clik(f"{data_path('planck')}/{CONFIG['planck_clik_file']}", crop=CONFIG["planck_crop"])
        # clipy's rows are TT, EE, BB, TE, TB, EB; this file reads TT, EE and TE.
        assert [l >= 0 for l in self.plik.lmax] == [True, True, False, True, False, False]
        self.plik_lmax = int(max(self.plik.lmax))

        # ACT: keep a band power only if its window is zero below act_ell_min (0: every bin, as published);
        # candl cuts any others out of the band powers, covariance and windows.
        act_file = f"{data_path('candl_data')}/{CONFIG['act_likelihood_file']}"
        full = candl.Like(act_file)
        ell = np.arange(2, full.ell_max + 1)   # candl's theory grid starts at ell = 2
        keep = []
        for spec, window in zip(full.spec_types, full.window_functions):
            lowest = ell[np.argmax(np.asarray(window) != 0, axis=0)]   # each bin's lowest ell with weight
            keep += [bool(l >= CONFIG["act_ell_min"][spec]) for l in lowest]
        self.act = candl.Like(act_file, data_selection=keep)
        self.act.priors = []   # data only: candl's tau prior is dropped, and the A_act prior is in the YAML
        assert set(self.act.required_nuisance_parameters) == {"A_act", "P_act"}
        self.act_ell = jnp.arange(2, self.act.ell_max + 1)
        # The highest ell any remaining window gives weight to; the Output only has to reach that.
        weight = sum(np.abs(np.asarray(w)).sum(axis=1) for w in self.act.window_functions)
        self.act_ell_needed = int(np.asarray(self.act_ell)[np.nonzero(weight)[0].max()])

    @property
    def l_max(self):
        return max(self.plik_lmax, self.act_ell_needed)

    def unpenalized_chi2(self, out, nuisance={}):
        """nuisance overrides any floated or fixed default; anything left out keeps its default."""
        nuis = self.nuisance_default | self.fixed | nuisance
        tcmb2 = (out.params["TCMB0"] / kB * 1e6)**2

        # Planck: clipy's input, ell = 0..lmax in muK^2. Called without chi2_mode, so it returns ln L.
        to_muK2 = lambda c: jnp.concatenate([jnp.zeros(2), c]) * tcmb2   # pad output with l=0 and l=1, and change units.
        L = self.plik_lmax + 1
        z = jnp.zeros(L)
        block = jnp.stack([to_muK2(out.ClTT)[:L], to_muK2(out.ClEE)[:L], z, to_muK2(out.ClTE)[:L], z, z])
        planck = -2.0 * self.plik(block, {k: nuis[k] for k in self.plik.extra_parameter_names})
        # Full plik's joint prior(s) from the YAML: Gaussian penalties on linear combinations of its nuisances.
        joint = sum(((sum(c * nuis[k] for k, c in j["coeffs"].items()) - j["mean"]) / j["sigma"]) ** 2
                    for j in CONFIG["joint_prior"])

        # ACT: D_ell on candl's grid; zeros above act_ell_needed, where every remaining window is zero.
        n = self.act_ell_needed - 1   # entries for ell = 2..act_ell_needed; ABCMB's ell also starts at 2
        if out.ClTT.shape[-1] < n:
            raise ValueError(f"ACT DR6 needs the Output to reach ell = {self.act_ell_needed}; raise the model's l_max.")
        to_Dl = lambda c: jnp.pad(c[:n], (0, self.act_ell.size - n)) * tcmb2 * self.act_ell * (self.act_ell + 1) / (2 * jnp.pi)
        params = {k: nuis[k] for k in self.act.required_nuisance_parameters}
        params["Dl"] = {"TT": to_Dl(out.ClTT), "TE": to_Dl(out.ClTE), "EE": to_Dl(out.ClEE)}
        act = -2.0 * self.act.log_like(params)   # candl's log_like returns ln L, despite its docstring

        return planck + joint + act
