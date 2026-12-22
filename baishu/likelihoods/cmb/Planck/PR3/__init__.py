"""Planck PR3 (2018) likelihoods for an ABCMB Output, through clipy. One folder per likelihood, holding
the class (named after the folder) in __init__.py and its clik file and nuisances in a .yaml:

    highl_TTTEEE        high-ell TT,TE,EE, full plik (21 floated nuisances, 26 fixed)
    highl_TTTEEE_lite   high-ell TT,TE,EE, plik_lite (1 nuisance)
    lowl_TT             low-ell TT, Commander
    lowl_EE             low-ell EE, SimAll (clipy's table, splined)
    lensing             lensing; reads out.Clpp, so build the Model with lensing=True
    tau_prior           a Gaussian on tau_reion (0.0544 +- 0.0073), low-ell EE's stand-in for mock data sets

    from baishu.likelihoods.cmb.Planck.PR3.highl_TTTEEE_lite import highl_TTTEEE_lite
    from baishu.likelihoods.cmb.Planck.PR3.lowl_TT import lowl_TT
    from baishu.likelihoods.cmb.Planck.PR3.lowl_EE import lowl_EE
    from baishu.likelihoods.cmb.Planck.PR3.lensing import lensing
    combo = LikelihoodCombination(highl_TTTEEE_lite(), lowl_TT(), lowl_EE(), lensing())

Each reads the Planck 2018 baseline folder (.../baseline/plc_3.0) from likelihoods/paths.yaml.
unpenalized_chi2 is the data chi2, penalized_chi2 adds the nuisance priors. A_planck is shared by all
of them; LikelihoodCombination counts its prior once.
"""
