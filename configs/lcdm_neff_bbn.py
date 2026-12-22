"""lcdm_neff_bbn.py: LCDM + Delta_Neff_init (Delta Neff at the START of BBN) with one 0.06 eV neutrino; YHe, Neff and
T_nu_massless from LINX; the BBN likelihood on (Cooke D/H, LBT Yp, LINX's nuisances profiled). The
likelihood combination is PA_COMBO (presets.COMBINATIONS). ABCMB-k config format (scan/profile_prod_ad.py, here
4nersc/profile_prod.py). cen / sig: Planck 2018 TT,TE,EE+lowE+lensing; grid 29 points over +-3.5 grid_sig.
"""
from abcmb import species

CONFIG = {
    "order": ["h", "omega_b", "omega_cdm", "n_s", "ln10As", "tau_reion", "Delta_Neff_init"],
    "cen": {"h": 0.6736, "omega_b": 0.02237, "omega_cdm": 0.1200, "n_s": 0.9649, "ln10As": 3.044,
            "tau_reion": 0.0544, "Delta_Neff_init": 0.0},
    # scaling widths (the optimizer's coordinates, step cap, box, GTOL): ABCMB-k's _v6bbn config
    "sig": {"h": 0.0054, "omega_b": 0.00015, "omega_cdm": 0.0013, "n_s": 0.0042, "ln10As": 0.014,
            "tau_reion": 0.0073, "Delta_Neff_init": 0.37},
    # grid widths: ABCMB-k _v7simall (Planck + Neff, LINX): a free Neff widens h, omega_cdm and the others
    "grid_sig": {"h": 0.0145, "omega_b": 0.00021, "omega_cdm": 0.0032, "n_s": 0.0072, "ln10As": 0.0154,
                 "tau_reion": 0.0062, "Delta_Neff_init": 0.83},
    "fixed": {
        "TCMB0": 2.34865418e-4,
        "N_nu_massive": 1, "T_nu_massive": 0.71611, "m_nu_massive": 0.06,
        "Delta_z_reion": 0.5, "z_reion_He": 3.5, "Delta_z_reion_He": 0.5, "exp_reion": 1.5,
    },
    "user_species": (species.MassiveNeutrino,),
    "bbn": "linx",
    "linx_reaction_net": "key_recommended",
    "bbn_like": True,
    "npts": 29,
    "nsig": 3.5,
}
