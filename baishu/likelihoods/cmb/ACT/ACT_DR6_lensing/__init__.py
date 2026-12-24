"""ACT DR6 lensing, through candl (Madhavacheril et al. 2023, Qu et al. 2023; candl_data v1, from v1.2 of
ACT's likelihood).

Needs candl and a clone of github.com/Lbalkenhol/candl_data, set in likelihoods/paths.yaml.

The lens-and-CMB variant, for use alongside primary CMB data. The data are only the lensing
bandpowers; the theory TT, TE, EE and BB enter only as a correction to their model, for how the
lensing reconstruction responds to the CMB spectra. So this does not count the CMB power spectra
again next to a primary CMB likelihood.

No nuisance parameters. Reads the lensing potential from out.Clpp, so build the ABCMB Model with
lensing=True.

The candl file is in ACT_DR6_lensing.yaml, next to this file.
"""
from pathlib import Path

import candl
import equinox as eqx
import jax
import jax.numpy as jnp
import yaml
from abcmb.utils.constants import kB

from baishu.likelihoods.base import Likelihood, data_path

jax.config.update("jax_enable_x64", True)

CONFIG = yaml.safe_load((Path(__file__).parent / "ACT_DR6_lensing.yaml").read_text())
FILE = CONFIG["likelihood_file"]


class ACT_DR6_lensing(Likelihood):
    like: object = eqx.field(static=True)   # the candl likelihood
    ell_max: tuple = eqx.field(static=True)  # (spectrum, highest ell candl reads) pairs

    def __init__(self):
        self.like = candl.LensLike(f"{data_path('candl_data')}/{FILE}")
        self.like.priors = []
        assert not self.like.required_nuisance_parameters
        # The highest ell candl reads of each spectrum: "kk", TT, TE, EE and BB.
        self.ell_max = tuple((s, int(l)) for s, l in self.like.requirements_dict["Dl"].items())

    @property
    def l_max(self):
        return max(l for _, l in self.ell_max)

    def unpenalized_chi2(self, out, nuisance={}):
        if getattr(out, "Clpp", None) is None:
            raise ValueError("The Output has no Clpp: build the ABCMB Model with lensing=True.")
        tcmb2 = (out.params["TCMB0"] / kB * 1e6)**2
        Dl = {}
        for spectrum, lmax in self.ell_max:
            ell = jnp.arange(2, lmax + 1)    # candl's grids, and ABCMB's, start at ell = 2
            if out.Clpp.shape[-1] < ell.size:
                raise ValueError(f"ACT DR6 lensing needs the Output to reach ell = {lmax}; raise the model's l_max.")
            if spectrum == "kk":
                # candl's "kk" is the convergence spectrum C_L^kk = [L(L+1)]^2 C_L^phiphi / 4.
                Dl[spectrum] = out.Clpp[:ell.size] * (ell * (ell + 1)) ** 2 / 4
            else:
                Dl[spectrum] = getattr(out, f"Cl{spectrum}")[:ell.size] * tcmb2 * ell * (ell + 1) / (2 * jnp.pi)   # muK^2
        # candl's log_like returns ln L, despite its docstring.
        return -2.0 * self.like.log_like({"Dl": Dl})
