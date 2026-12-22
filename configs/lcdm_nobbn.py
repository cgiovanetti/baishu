"""lcdm_nobbn.py: LCDM with one 0.06 eV neutrino and NO BBN data, for comparison with the published Planck 2018
posteriors: YHe, Neff and T_nu_massless from LINX at Delta_Neff_init = 0 with its nuisances at their reference values
(BBN consistency, as Planck 2018 took YHe from the PArthENoPE table; the CMB cannot tell the two apart), no D/H or Y_p
likelihood. Otherwise lcdm_bbn.py. The likelihood combination is PA_COMBO (presets.COMBINATIONS). ABCMB-k config format
(scan/profile_prod_ad.py, here 4nersc/profile_prod.py). cen / sig: Planck 2018 TT,TE,EE+lowE+lensing; grid 29 points
over +-3.5 pre-pass widths.
"""
from abcmb import species

CONFIG = {
    "order": ["h", "omega_b", "omega_cdm", "n_s", "ln10As", "tau_reion"],
    "cen": {"h": 0.6736, "omega_b": 0.02237, "omega_cdm": 0.1200, "n_s": 0.9649, "ln10As": 3.044,
            "tau_reion": 0.0544},
    "sig": {"h": 0.0054, "omega_b": 0.00015, "omega_cdm": 0.0012, "n_s": 0.0042, "ln10As": 0.014,
            "tau_reion": 0.0073},
    "fixed": {
        "TCMB0": 2.34865418e-4,
        "N_nu_massive": 1, "T_nu_massive": 0.71611, "m_nu_massive": 0.06,
        "Delta_z_reion": 0.5, "z_reion_He": 3.5, "Delta_z_reion_He": 0.5, "exp_reion": 1.5,
    },
    "user_species": (species.MassiveNeutrino,),
    "bbn": "linx",
    "linx_reaction_net": "key_recommended",
    "bbn_like": False,
    "npts": 29,
    "nsig": 3.5,
}
