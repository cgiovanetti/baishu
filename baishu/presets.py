"""The likelihood combinations of the profile runs, and the ABCMB settings each needs.

    from baishu.presets import COMBINATIONS, engine
    combo = COMBINATIONS["spa_desi"]()
    model = Model(user_species=(species.MassiveNeutrino,), **engine("spa_desi", combo), ...)

planck:       Planck 2018 full plik TT,TE,EE + low-ell TT (Commander) + low-ell EE (SimAll) + Planck lensing
planck_desi:  planck + DESI DR2 BAO
spa:          SPT-3G D1 + ACT DR6 + Planck, built as the SPT and ACT papers do: P_ACT_TTTEEE (full plik cut to
              TT ell < 1000 and TE, EE ell < 600, then ACT DR6 lite) + SPT-3G D1 lite (foregrounds
              marginalized; Tcal, Ecal) + low-ell TT and EE + Planck lensing
spa_desi:     spa + DESI DR2 BAO
pliklite:     Planck 2018 plik_lite TT,TE,EE (A_planck only) + a Gaussian on tau_reion in place of low-ell EE: the
              combination whose data can be simulated (Herold, Ferreira & Heinrich 2025, arXiv:2408.07700), for the
              mock-data checks; pliklite(mock) reads a mock data set (profile_prod.py PA_MOCK)

Every profile_1d.py run adds the BBN likelihoods (Cooke D/H, LBT Yp) to these. They are not in the
combinations because their nuisances (tau_n_fac, q0..q11) are LINX inputs: profile_1d.py fits them with the
cosmology, while the Profiler fits a combination's nuisances at fixed theory.

SPT is the lite likelihood: the multifrequency one's 43 nuisances (17 of them flat, among them the
calibrations) leave the inner nuisance fit unconverged after 3000 SPG iterations.

ACT DR6 lensing is left out: it cannot be combined with Planck lensing as two independent likelihoods.

engine() gives the multipole range and hierarchy each needs; the driver adds the tolerances and species.
Planck's is ABCMB-k's plik engine (pliklite uses it too). SPA's is its ACT engine: ell up to where ACT's windows end, unlensed and
phiphi spectra a further 5000 (the ACT paper's CLASS range; 1800 left chi2 up to 0.6 off), photon
hierarchy 40 / 60, and j_l computed, since ABCMB's tables stop at ell = 5000. HALOFIT is on everywhere,
because every combination but pliklite has Planck lensing (pliklite keeps it: its lensed spectra are planck's).

k grid (2026-12-21): each engine runs on its own sparse k design (ABCMB's ksets, found in $ABCMB_KGRID_DIR), built for it by
emdm_runs/bbn_tests/stack012/design_emdm.py at the combination's EM-WIMP + Neff joint fit, in the nine engine directions
(6 LCDM + YHe, Neff, T_nu_massless): emdm_planck_2026_12 (153 CMB modes; planck, planck_desi, pliklite) and
emdm_spa_2026_12 (194 modes, vs 1027 on the dense grid; spa, spa_desi). ABCMB's shipped design stops at k = 1.03 / Mpc,
short of SPA's 1.44. Needs ABCMB with ksets (faster_cubicspline, emdm_runs/env_jax012.sh).
"""
from baishu.likelihoods.bao.DESI.DR2_BAO import DR2_BAO
from baishu.likelihoods.cmb.P_ACT.P_ACT_TTTEEE import P_ACT_TTTEEE
from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE import highl_TTTEEE
from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE_lite import highl_TTTEEE_lite
from baishu.likelihoods.cmb.Planck.PR3.tau_prior import tau_prior
from baishu.likelihoods.cmb.Planck.PR3.lensing import lensing
from baishu.likelihoods.cmb.Planck.PR3.lowl_EE import lowl_EE
from baishu.likelihoods.cmb.Planck.PR3.lowl_TT import lowl_TT
from baishu.likelihoods.cmb.SPT.SPT3G_D1_lite import SPT3G_D1_lite
from baishu.likelihoods.combination import LikelihoodCombination


def planck():
    return LikelihoodCombination(highl_TTTEEE(), lowl_TT(), lowl_EE(), lensing())


def planck_desi():
    return LikelihoodCombination(highl_TTTEEE(), lowl_TT(), lowl_EE(), lensing(), DR2_BAO())


def spa():
    return LikelihoodCombination(P_ACT_TTTEEE(), SPT3G_D1_lite(), lowl_TT(), lowl_EE(), lensing())


def spa_desi():
    return LikelihoodCombination(P_ACT_TTTEEE(), SPT3G_D1_lite(), lowl_TT(), lowl_EE(), lensing(), DR2_BAO())


def pliklite(mock=None):
    """mock (optional): a mock data set's mock.json (bbn_tests/mocks/make_mocks.py) as a dict: its plik_lite clik folder,
    and the centres of the tau_reion measurement and of the A_planck prior, both redrawn per mock."""
    if mock is None:
        return LikelihoodCombination(highl_TTTEEE_lite(), tau_prior())
    lite = type(highl_TTTEEE_lite.__name__, (highl_TTTEEE_lite,), {   # the same likelihood, its A_planck prior recentred
        "nuisance_prior": {**highl_TTTEEE_lite.nuisance_prior,
                           "A_planck": (float(mock["A_planck"]), highl_TTTEEE_lite.nuisance_prior["A_planck"][1])}})
    return LikelihoodCombination(lite(mock["clik"]), tau_prior(mock["tau_reion"]))


COMBINATIONS = {"planck": planck, "planck_desi": planck_desi, "spa": spa, "spa_desi": spa_desi, "pliklite": pliklite}


def engine(name, combo):
    """ABCMB Model settings for combination `name` (combo: COMBINATIONS[name]())."""
    if name in ("planck", "planck_desi", "pliklite"):
        return dict(lensing=True, l_max=2508, l_max_g=12, l_max_pol_g=10, nonlinear="halofit", ksets="emdm_planck_2026_12")
    if name in ("spa", "spa_desi"):
        pact, spt = combo.likelihoods[0], combo.likelihoods[1]
        l_max = max(pact.act_ell_needed, int(spt.ell[-1]))
        return dict(lensing=True, l_max=l_max, delta_l_max=5000, l_max_g=40, l_max_pol_g=60, nonlinear="halofit",
                    use_bessel_tables=False, ksets="emdm_spa_2026_12")
    raise ValueError(f"no combination {name!r}; the combinations are {sorted(COMBINATIONS)}")
