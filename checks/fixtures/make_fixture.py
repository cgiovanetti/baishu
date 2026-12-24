"""Regenerate lcdm_class.npz, the CLASS theory several checks compare against. Needs classy; run once,
on a compute node:

    python checks/fixtures/make_fixture.py

Planck 2018 LCDM with one massive neutrino of 0.06 eV: the lensed C_ell (TT, TE, EE, BB, phi-phi) for
ell = 2..2600, and D_M, D_H at the 7 DESI DR2 effective redshifts and r_d (all Mpc). The checks that use it
are check_planck_pr3.py, check_combination.py and check_desi_dr2.py. The stored file was made with classy
3.4.1 (its `generator` entry says so).
"""
from pathlib import Path

import classy
import numpy as np

HERE = Path(__file__).resolve().parent
LMAX = 2600
MEAN_FILE = HERE.parents[1] / "baishu/likelihoods/bao/DESI/DR2_BAO/data/desi_gaussian_bao_ALL_GCcomb_mean.txt"
REDSHIFTS = np.unique(np.loadtxt(MEAN_FILE, usecols=0))

cosmo = classy.Class()
cosmo.set({
    "output": "tCl,pCl,lCl", "lensing": "yes", "l_max_scalars": 3200, "delta_l_max": 500,
    "h": 0.6736, "omega_b": 0.02237, "omega_cdm": 0.1200, "n_s": 0.9649,
    "ln10^{10}A_s": 3.044, "tau_reio": 0.0544,
    "N_ur": 2.0308, "N_ncdm": 1, "m_ncdm": 0.06, "T_ncdm": 0.71611,
})
cosmo.compute()
cls = cosmo.lensed_cl(LMAX)
keep = cls["ell"] >= 2
np.savez_compressed(
    HERE / "lcdm_class.npz",
    ell_min=2,
    TT=cls["tt"][keep], TE=cls["te"][keep], EE=cls["ee"][keep], BB=cls["bb"][keep],
    pp=cls["pp"][keep],
    z=REDSHIFTS,
    D_M=np.array([cosmo.angular_distance(z) * (1.0 + z) for z in REDSHIFTS]),
    D_H=np.array([1.0 / cosmo.Hubble(z) for z in REDSHIFTS]),
    r_d=cosmo.rs_drag(),
    generator=f"classy {classy.__version__}",
)
print(f"wrote {HERE / 'lcdm_class.npz'} with classy {classy.__version__}, r_d={cosmo.rs_drag()}")
