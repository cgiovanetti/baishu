"""Config-driven, lockstep frequentist profile-likelihood tool.

ABCMB-k's scan/profile_prod_ad.py (ABCMB-k 664c748), run on ABCMB main and em_dm's likelihoods. Only the
engine and likelihood calls changed: values through ABCMB main's run_parallel_cosmologies (for -k's
call_batched), gradients through run_parallel_cosmologies_jvp (for -k's staged_cl_and_grad), and the chi2, its
gradient and Gauss-Newton matrix with the combination's nuisances profiled out through em_dm's profiling.Profiler
over an em_dm likelihood combination (PA_COMBO, presets.COMBINATIONS; for -k's plik_full / act_lite + low-ell).
LINX is em_dm's LinxBatch (LINX main, network key_recommended) behind -k's LinxStage interface, and the BBN data
and nuisance priors are those of em_dm's likelihoods/bbn (Cooke D/H, LBT Yp). The rows, the Levenberg-Marquardt
lockstep, stopping, multistart, prepass, intervals and outputs are -k's code unchanged.

One sbatch in; per profiled parameter (POI), an npz + png out with the grid, the
profiled chi2, the best fit, 68/95% intervals and a per-point AD convergence certificate.

  1. Config-driven (PA_CONFIG=path/to/config.py). A config declares the parameter
     order, fiducials (cen), scale widths (sig), optional grid widths (grid_sig), the
     fixed dict, optional user_species, likelihood toggles, and NPTS/NSIG. Adding a
     parameter is a config edit, not a code edit.

  2. One lockstep batch across all POIs x grid points. Each "row" is one
     optimisation point (the POI fixed at its grid value, the other parameters
     free); the optimizer state is per-row arrays, so concatenating POIs just
     lengthens the batch. One POI subset per SLURM rank via PA_POI_SLICE.

  3. Optimizer: Levenberg-Marquardt on the Gauss-Newton curvature, AD only. Every
     gradient call pushes the free directions through ABCMB (forward mode) to the
     C_ell tangents dC_ell/dtheta and turns them into the chi2 gradient AND its
     Gauss-Newton matrix J^T W J (the high-ell likelihood's data covariance, config
     high_ell: full plik or ACT DR6 lite; its nuisances
     enter through the profiled-likelihood Schur complement; the low-ell
     likelihoods through their exact Hessian in D_ell), at the row's own point.
     In a LINX run (config bbn: linx) the engine is pushed along its own inputs instead,
     the direct parameters and YHe, Neff, T_nu (9 directions, not one per free parameter),
     and the rows' gradients and matrices follow through LINX's Jacobian; config linx_curv
     (default log10_m_chi with chi on) adds LINX's exact second-order term along those
     inputs, which Gauss-Newton drops and which leads the curvature of a decoupling
     nuisance (gradient and true curvature ~ eps, J^T J ~ eps^2).
     Each iteration tries PA_LM_K damping values per active row in one batched
     value call and keeps the best that passes the gain-ratio test. Rows that
     moved get a new gradient; rows that did not keep theirs and raise the
     damping; converged and stalled rows leave the batches. Values for every
     acceptance test come from the call_batched path. A row is converged when
     max|g| < PA_GTOL. A row that stalls (no accepted step for PA_STALL_MAX
     iterations) while its Newton decrement 0.5 g'H^-1 g, the chi2 its Gauss-Newton
     model still expects to gain, is below PA_DTOL sits on the likelihood's noise
     floor: it counts as converged and is recorded as "floor" in the npz. The loop stops
     when no row is active (every row converged, stalled or on the floor), at PA_MAXIT,
     or with PA_SIGTOL > 0 once every POI's 68% interval is stable; the reason is logged
     and saved (npz stop_reason).

  4. Bounds and one-sided intervals (config, both optional). bounds = {name: (lo, hi)},
     None = open: physical limits, hard for the optimizer (projected steps), a POI's grid
     kept inside them, and the POI's intervals from the boundary-aware asymptotic
     thresholds of Cowan, Cranmer, Gross & Vitells (arXiv:1007.1727, the t~ statistic;
     the Feldman-Cousins likelihood-ratio ordering in the Gaussian limit), so an interval
     next to a bound comes out two-sided or as a one-sided limit as the data decide.
     box = {name: (lo, hi)} in scaled sigmas, None = -+PA_XBOX: the optimizer box of a
     free parameter (inside its bounds). A row on a box face counts as converged when chi2
     is flat outward there (outward slope below PA_GTOL: a direction the data leave open);
     when chi2 still falls outward the box, not the likelihood, holds it (npz at_box), so
     widen the box or set a bound. Each interval end is a threshold crossing, the bound,
     or open (below threshold up to the grid end); the interval is two-sided, an upper or
     lower limit, or unconstrained (npz ends1/ends95, kind1/kind95). A POI in config 'limits' is always
     a limit, read on its side at the one-sided threshold (68%: 0.226, 95%: 2.71; limit_interval; npz thr1, thr95).

  5. Multimodality (scan/lm_tools.py). By default every POI gets PA_MS_K extra starts at
     PA_MS_NPTS of its grid points, spread +-PA_MS_SPREAD profile sigmas along the softest
     eigen-directions of the warm Gauss-Newton matrix on the row's free dims (a start more
     than PA_MS_START_DCHI2 above its row's start is pulled back toward it); they run in
     the same lockstep and leave the batch as they converge. A grid point is flagged when
     a start stalled, when converged starts sit at distinct minima (> PA_MS_DX scaled sigma
     apart and apart in chi2 by > PA_MS_DCHI2 or separated by a chi2 barrier > PA_MS_DCHI2
     along the segment between them: starts along one flat valley are one minimum) or
     when starts at one point disagree in chi2 by > PA_MS_DCHI2. Each distinct minimum a
     spread start found at a grid point that is lower than the warm start's or behind a
     barrier from it seeds a branch: an ordinary LM run from it at every grid point of that
     POI (each row from the lowest-chi2 of the seed's values, the linear response from the seed and the
     LINX-exact surrogate fit from it; a row
     that can no longer get below the envelope stops early: PA_BR_LR, PA_BR_DROP; a row that duplicates a lower one
     at its grid point, within PA_BR_DX, is not run or stops). The profile is the lower envelope
     over all starts and branches; the intervals are the union of the regions below
     threshold (one region for a unimodal profile). The per-POI npz keeps every row.

Run via srun with ABCMB (the path of an ABCMB main checkout, first on sys.path), JAX_COMPILATION_CACHE_DIR set.
Env knobs (default):
  PA_CONFIG(required) PA_COMBO(required: presets.COMBINATIONS) PA_OUTDIR(required) PA_TAG('')
  PA_POIS(csv; the config order without the BBN nuisances)
  PA_POI_SLICE(0) PA_NPTS(config npts, else 25) PA_NSIG(config nsig, else 3.0)
  PA_XBOX(5) PA_MAXIT(40) PA_GTOL(3e-2) PA_DTOL(1e-3; 0 = off) PA_SIGTOL(0 = off)
  PA_SIGTOL_PATIENCE(3) PA_RTOL(1e-5) PA_RESUME(1) PA_VAL_CHUNK(256) PA_AD_BCHUNK(64)
  PA_GRAD_SPECB(4; run_parallel_cosmologies_jvp spectra_chunk) PA_LINX_CHUNK(64) PA_LM_K(4) PA_STEP_MAX(1.0)
  PA_STALL_MAX(3) PA_WARM_LR(0) PA_TRACE_EVALS(0) PA_KCHUNK_ADAPT(1; em_dm: ABCMB k chunk by batch size, 0 = 100)
  PA_MS_K(3) PA_MS_NPTS(6) PA_MS_SPREAD(2.0) PA_MS_DX(0.5) PA_MS_DCHI2(0.1) PA_MS_WAIT(1)
  PA_MS_BRANCH_MAX(4) PA_MS_START_DCHI2(4 PA_MS_SPREAD^2) PA_BR_MAXIT(10) PA_BR_LR(1) PA_BR_DROP(3) PA_BR_DROP_AFTER(2) PA_BR_JUMP(0 = off; the test still reports ** BASIN CHANGE)
  PA_BR_DX(PA_MS_DX)
  PA_MLE_PREPASS(0) PA_MLE_MAXITER(40) PA_MLE_SIG_CLIP(3.0) PA_PROF_MAXIT(40; the Profiler's Levenberg-Marquardt iterations)
  PA_MOCK('': the real data; else a mock data set's folder with its mock.json, PA_COMBO=pliklite only)
"""
import os, sys, time, importlib.util, concurrent.futures
_EMDM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ["ABCMB"])               # ABCMB main, ahead of any installed ABCMB
sys.path.insert(0, _EMDM)                             # em_dm, for likelihoods (this folder is on the path as the script's)
_SCRATCH = os.environ.get("SCRATCH", "/pscratch/sd/c/carag")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# equinox runtime errors become NaNs instead of aborting (read by equinox at import): a failed ODE solve is
# then a NaN chi2 the step test rejects, and the vmapped LINX stage needs it -- under vmap a lax.cond runs
# both branches, and lineax's error_if inside the implicit solver's untaken branch would otherwise raise on
# the discarded garbage (scan/bbn_stage.py).
os.environ.setdefault("EQX_ON_ERROR", "nan")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.join(_SCRATCH, ".jax_cache_abcmb"))
import numpy as np
from scipy.stats import chi2 as _chi2_dist
from scipy.special import ndtr
import threading
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import monitoring as _jax_monitoring
import equinox as eqx
import abcmb
from abcmb.main import Model
from abcmb import species as _species
from abcmb.utils.type_helpers import _to_float as _bg_to_float
from baishu.lm_tools import (proj_grad, lm_step, newton_decrement, spread_starts, flag_point, distinct_minima,
                                     cluster_points, union_regions)
from baishu.presets import COMBINATIONS, engine as _engine_settings
from baishu.profiling import Profiler
from baishu.linx_batch import LinxBatch
from baishu.likelihoods.bbn.Cooke_DH import Cooke_DH
from baishu.likelihoods.bbn.LBT_Yp import LBT_Yp

_HERE = os.path.dirname(os.path.abspath(__file__))
CL1, CL2, CL95 = 0.682689492137, 0.954499736104, 0.95


# ======================================================================
# profile-interval helpers
# ======================================================================
def _smooth_profile(x, y, bound=(-np.inf, np.inf)):
    """The profile as a curve (xs, ys) for reading intervals: its points, sorted, Delta-chi2 from the lowest one;
    intervals are read by LINEAR interpolation between them (union_regions). The best fit is the lowest point
    (the joint fit is a grid point: the grid is centred on it). No smoothing: the EM-WIMP profiles have a kink at
    the best fit (chi decoupled on one side, active on the other) that a polynomial rounds off. None with fewer
    than 4 finite points."""
    x = np.asarray(x, float); y = np.asarray(y, float); m = np.isfinite(y)
    if m.sum() < 4:
        return None
    x, y = x[m], y[m]; o = np.argsort(x); x, y = x[o], y[o]
    return x, y - y.min()


def wald_fit(x, y):
    """Parabola a (x - m)^2 + c through the points within Delta-chi2 <= 4 of the minimum: the Wald
    sigma = 1/sqrt(a), the vertex m, and the largest misfit of the parabola on those points
    (Delta-chi2 units; large = the profile is far from Gaussian). NaNs when no upward parabola fits."""
    x = np.asarray(x, float); y = np.asarray(y, float); k = np.isfinite(y)
    x, y = x[k], y[k]
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    d = y - y.min(); sel = d <= 4.0
    if sel.sum() < 3:
        sel = np.argsort(d)[:3]
    a, b, c = np.polyfit(x[sel], y[sel], 2)
    if not a > 0:
        return np.nan, np.nan, np.nan
    m = -b / (2 * a)
    return 1.0 / np.sqrt(a), m, float(np.max(np.abs(np.polyval([a, b, c], x[sel]) - y[sel])))


def t_threshold(cl, d):
    """Asymptotic critical value of the boundary-aware statistic t~ at confidence cl for tested values
    d = (distance from the bound) / sigma >= 0 Wald sigmas inside the physical region (Cowan, Cranmer,
    Gross & Vitells 2011, arXiv:1007.1727): F(t) = 2 Phi(sqrt t) - 1 for t <= d^2 and
    Phi(sqrt t) + Phi((t + d^2) / (2 d)) - 1 beyond. Far from the bound this is the chi2_1 quantile
    (1 / 4 at 68.27 / 95.45%); at the bound the one-sided Phi^-1(cl)^2 (2.71 at 95%)."""
    d = np.maximum(np.asarray(d, float), 0.0)
    q = _chi2_dist.ppf(cl, 1)
    lo, hi = d ** 2, np.full_like(d, q)
    for _ in range(80):                   # F(d^2) < cl <= F(q): bisect the second branch
        t = 0.5 * (lo + hi)
        F = ndtr(np.sqrt(t)) + ndtr((t + d ** 2) / np.maximum(2 * d, 1e-300)) - 1.0
        lo, hi = np.where(F < cl, t, lo), np.where(F < cl, hi, t)
    return np.where(d ** 2 >= q, q, 0.5 * (lo + hi))


def poi_interval(x, y, cl, bound=(-np.inf, np.inf), one_sided=False):
    """Confidence interval at level cl from a profile (x, chi2). one_sided: the flat one-sided threshold
    Phi^-1(cl)^2 (2.71 at 95%), for a result reported as a limit (see one_sided). bound = the POI's physical (lo, hi)
    (+-inf = open). With no bound the threshold is the chi2_1 quantile; with one, t_threshold at each
    tested value (sigma from wald_fit, distance from the bound nearer the best fit), so the interval
    becomes a one-sided limit by itself when the data sit near the bound. Returns (lo, best, hi,
    regions): regions is the UNION of the regions below threshold as a list of (lo, hi) in increasing
    x (one region for a unimodal profile), lo/hi the outer ends of that union; an end equal to the
    bound is a one-sided limit, NaN means below threshold up to the grid end (end_kinds)."""
    sp = _smooth_profile(x, y, bound)
    if sp is None:
        return np.nan, np.nan, np.nan, []
    xs, ys = sp
    best = xs[int(np.argmin(ys))]
    thr = np.full_like(xs, _chi2_dist.ppf(2 * cl - 1 if one_sided else cl, 1))
    blo, bhi = (float(b) for b in bound)
    sig = wald_fit(x, y)[0]
    near = [(d, dist) for d, dist in (((best - blo) / sig, xs - blo), ((bhi - best) / sig, bhi - xs))
            if np.isfinite(d)]
    if near and not one_sided:
        thr = t_threshold(cl, min(near, key=lambda t: t[0])[1] / sig)
    regions = union_regions(xs, ys, thr, (blo, bhi))     # non-empty: ys = 0 <= thr at the minimum
    return regions[0][0], best, regions[-1][1], regions


def end_kinds(lo, hi, bound, regions):
    """('crossing' | 'bound' | 'open') for each end of an interval from poi_interval: 'bound' is a
    one-sided limit at the POI's physical bound, 'open' is below threshold up to the grid end (the
    data leave the POI open there, or the grid is too narrow); ('none', 'none') without a profile."""
    if not regions:
        return "none", "none"
    k = lambda v, b: "open" if not np.isfinite(v) else ("bound" if v == b else "crossing")
    return k(lo, float(bound[0])), k(hi, float(bound[1]))


def limit_interval(x, y, bound, cl, side):
    """A parameter reported as a LIMIT whatever the data show (config 'limits' {name: 'lower' | 'upper'}, decided before
    looking: the one-sided test of Cowan, Cranmer, Gross & Vitells 2011, arXiv:1007.1727, q_mu, Eq. 14 and Sec. 3.6): the
    crossing on that side at the one-sided threshold Phi^-1(cl)^2 (0.226 at 68.27%, 2.86 at 95.45%, 2.71 at 95%); the other
    end is open, whatever the profile does there (e.g. the plateau of a decoupling relic, above or below threshold). Switching
    between one- and two-sided readings after seeing the profile would be flip-flopping (Feldman & Cousins 1998,
    physics/9711021, Sec. III A). Returns (lo, hi, regions, threshold) with the open end NaN."""
    q1 = float(_chi2_dist.ppf(2 * cl - 1, 1))
    lo, _, hi, reg = poi_interval(x, y, cl, bound, one_sided=True)
    if not reg:
        return lo, hi, reg, q1
    if side == "lower":
        return reg[0][0], np.nan, [(reg[0][0], np.nan)], q1
    return np.nan, reg[-1][1], [(np.nan, reg[-1][1])], q1


def interval_kind(ends):
    """'two-sided', 'upper limit' (no lower crossing), 'lower limit' (no upper crossing),
    'unconstrained' or 'none' from end_kinds."""
    lo, hi = ends
    if lo == "none":
        return "none"
    return {(True, True): "two-sided", (False, True): "upper limit", (True, False): "lower limit",
            (False, False): "unconstrained"}[(lo == "crossing", hi == "crossing")]


# ======================================================================
# config loading
# ======================================================================
def _load_config(path):
    """Load the CONFIG dict from a .py file (PA_CONFIG; a relative path is taken from the cwd)."""
    spec = importlib.util.spec_from_file_location("pa_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CONFIG, os.path.abspath(path)


if not os.environ.get("PA_CONFIG"):
    raise RuntimeError("PA_CONFIG is required: the path of a config file, e.g. scan/configs/<name>.py")
CONFIG_PATH = os.environ["PA_CONFIG"]
CFG, CONFIG_ABS = _load_config(CONFIG_PATH)
# em_dm: PA_MOCK, a mock data set (emdm_runs/bbn_tests/mocks/make_mocks.py) in place of the real data: mock.json gives its
# plik_lite clik folder and the redrawn centres of every Gaussian term, tau_reion and the A_planck prior (presets.pliklite)
# and the BBN data and LINX nuisance priors (below)
MOCK = None
if os.environ.get("PA_MOCK"):
    import json
    with open(os.path.join(os.environ["PA_MOCK"], "mock.json")) as _f:
        MOCK = json.load(_f)

# BBN likelihood (config "bbn_like", needs "bbn": "linx"): Gaussian terms on LINX's Y_p(BBN) = 4 Y_He4 and
# 1e5 D/H, with LINX's nuisances profiled like every other parameter: tau_n_fac (prior N(1, tau_n_sig)) and
# one N(0, 1) log-normal rate shift per reaction of the network (q0, q1, ...; the reaction each one scales is
# printed at start-up). They are appended to ORDER here, so every row carries them as free dims and the
# priors are part of chi2. Config: {"Yp": (mean, sigma), "DH": (mean, sigma), "tau_n_sig": sigma}.
#   em_dm: config bbn_like = True takes the data and the nuisance priors from em_dm's likelihoods/bbn (Cooke_DH.yaml,
#   LBT_Yp.yaml), in the dict -k's code reads: {"Yp": (mean, sigma), "DH": (mean, sigma) of 1e5 D/H, "tau_n_sig"}.
BBN_LIKE = None
BBN_NUIS = []                                         # the appended BBN nuisance names
if CFG.get("bbn_like", False):
    if str(CFG.get("bbn", "")).lower() != "linx":
        raise ValueError(f"{CONFIG_ABS}: bbn_like needs bbn = linx")
    _bbn_prior = dict(Cooke_DH.nuisance_prior)
    if {k: tuple(v) for k, v in _bbn_prior.items()} != {k: tuple(v) for k, v in LBT_Yp.nuisance_prior.items()}:
        raise ValueError("Cooke_DH and LBT_Yp declare different LINX nuisance priors")
    BBN_LIKE = {"Yp": tuple(LBT_Yp.Yp), "DH": tuple(Cooke_DH.DH), "tau_n_sig": float(_bbn_prior["tau_n_fac"][1])}
    BBN_NUIS = list(_bbn_prior)                       # tau_n_fac, q0..q11 (the YAML's order = LINX's)
    # prior means of the nuisance penalties: fixed, NOT the config cen (which is only a warm start)
    BBN_PRIOR_MEAN = {k: float(_bbn_prior[k][0]) for k in BBN_NUIS}
    if MOCK is not None:                              # a mock's measurements and prior centres; sigmas unchanged
        BBN_LIKE["Yp"] = (float(MOCK["Yp"]), BBN_LIKE["Yp"][1])
        BBN_LIKE["DH"] = (float(MOCK["DH"]), BBN_LIKE["DH"][1])
        BBN_PRIOR_MEAN = {k: float(MOCK["bbn_prior_mean"][k]) for k in BBN_NUIS}
    CFG["order"] = list(CFG["order"]) + BBN_NUIS
    for _k in BBN_NUIS:                               # a config may give warm-start values (cen) for them
        CFG["cen"].setdefault(_k, BBN_PRIOR_MEAN[_k])
        CFG["sig"][_k] = float(_bbn_prior[_k][1])
        if "grid_sig" in CFG:
            CFG["grid_sig"][_k] = CFG["sig"][_k]

ORDER = list(CFG["order"])
D = len(ORDER)
P = D - 1                                            # free dims of a profile row
CENTER = np.array([CFG["cen"][k] for k in ORDER])
SIGMA = np.array([CFG["sig"][k] for k in ORDER])
# GRID placement (center + half-span-per-sigma) is DECOUPLED from the optimizer's
# scaled-coordinate system (CENTER/SIGMA stay the config guess, so the well-conditioned
# scaling never changes mid-run). The MLE pre-pass (PA_MLE_PREPASS) overwrites these with
# the joint MLE + its Fisher errors so every POI grid is centered on the actual optimum.
GRID_CEN = CENTER.copy()
# optional config 'grid_sig': grid half-span unit per POI (else the scaling SIGMA).
GRID_SIG = np.array([CFG.get("grid_sig", CFG["sig"])[k] for k in ORDER], float)
# optional config 'bounds' {name: (lo, hi)} (physical limits, None = open) and 'box' {name: (lo, hi)} (the
# optimizer box in scaled sigmas, None = -+PA_XBOX); see the module docstring, item 4
_BOUNDS, _BOX = CFG.get("bounds", {}) or {}, CFG.get("box", {}) or {}
# optional config 'limits' {name: 'lower' | 'upper'}: that POI is always reported as a limit (limit_interval); every other POI
# gets two-sided intervals at the chi2_1 quantiles (1, 4, 3.84), with ends labelled crossing / open / bound
LIMITS = dict(CFG.get("limits", {}) or {})
for _k in list(_BOUNDS) + list(_BOX) + list(LIMITS):
    if _k not in ORDER:
        raise ValueError(f"{CONFIG_ABS}: bounds / box / limits given for {_k!r}, which is not in the order {ORDER}")
if set(LIMITS.values()) - {"lower", "upper"}:
    raise ValueError(f"{CONFIG_ABS}: limits must be 'lower' or 'upper', got {LIMITS}")
BLO = np.array([-np.inf if _BOUNDS.get(k, (None, None))[0] is None else float(_BOUNDS[k][0]) for k in ORDER])
BHI = np.array([np.inf if _BOUNDS.get(k, (None, None))[1] is None else float(_BOUNDS[k][1]) for k in ORDER])
if not ((BLO <= CENTER) & (CENTER <= BHI)).all():
    raise ValueError(f"{CONFIG_ABS}: cen outside the bounds for "
                     f"{[k for i, k in enumerate(ORDER) if not BLO[i] <= CENTER[i] <= BHI[i]]}")
FIXED = dict(CFG["fixed"])
USER_SPECIES = CFG.get("user_species", None)
# ABCMB evolves a massive neutrino only when the MassiveNeutrino species is passed; with
# N_nu_massive > 0 alone it silently puts all of Neff into massless neutrinos.
if float(FIXED.get("N_nu_massive", 0)) > 0 and _species.MassiveNeutrino not in tuple(USER_SPECIES or ()):
    raise ValueError(f"{CONFIG_ABS}: fixed N_nu_massive={FIXED['N_nu_massive']} needs "
                     f"user_species=(species.MassiveNeutrino,); without it ABCMB drops the massive neutrino")

# ---------------- env config (overrides config-file defaults) ----------------
# em_dm: the likelihood combination (PA_COMBO, a name in presets.COMBINATIONS) and its engine settings (presets.engine)
# replace -k's high_ell / l_max.
COMBO = os.environ.get("PA_COMBO", CFG.get("combo", ""))
NPTS = int(os.environ.get("PA_NPTS", CFG.get("npts", 25)))
NSIG = float(os.environ.get("PA_NSIG", CFG.get("nsig", 3.0)))
MAXIT = int(os.environ.get("PA_MAXIT", 40))
GTOL = float(os.environ.get("PA_GTOL", 3e-2))        # ||projected grad||_inf gate (scaled coords)
# Noise floor: a stalled row whose Newton decrement 0.5 g'H^-1 g is below PA_DTOL counts as converged ("floor").
DTOL = float(os.environ.get("PA_DTOL", "1e-3"))
# Optional early stop once every POI's 68% ends moved < PA_SIGTOL * grid_sig over PA_SIGTOL_PATIENCE iters.
# Off by default: the stop is convergence (every row converged, stalled or on the noise floor). For a
# likelihood too rough for rows to converge or stall (they keep taking noise-level steps) it saves the
# iterations to PA_MAXIT; it certifies no row.
SIGTOL = float(os.environ.get("PA_SIGTOL", "0"))
SIGTOL_PATIENCE = int(os.environ.get("PA_SIGTOL_PATIENCE", "3"))
RTOL = float(os.environ.get("PA_RTOL", 1e-5))
# Save / LoS lna grid: "recomb" (nodes move smoothly with the cosmology's recombination, perturbations.py). em_dm:
# only "recomb" (ABCMB main's PE_solver default, fixediter_kvaerno5, is used as it is).
LNA_GRID = os.environ.get("PA_LNA_GRID", "recomb")
assert LNA_GRID == "recomb", LNA_GRID
TAG =os.environ.get("PA_TAG", "")
RESUME = os.environ.get("PA_RESUME", "1") != "0"
VAL_CHUNK = int(os.environ.get("PA_VAL_CHUNK", "256"))      # max cosmologies per call_batched value call
AD_BCHUNK = int(os.environ.get("PA_AD_BCHUNK", "64"))       # max rows per staged-AD call (16 per GPU ~ 9 GB)
KCHUNK_ADAPT = os.environ.get("PA_KCHUNK_ADAPT", "1") != "0"  # em_dm: k_chunk_size by batch size (see _kchunk)
_ls = os.environ.get("PA_LINX_SPECULATE")      # em_dm: LINX Jacobians behind the engine's value pass; default: on
LINX_SPECULATE = None if _ls is None else _ls != "0"   # without chi, off with chi (set once the LINX stage is built)
LINX_THREADS = int(os.environ.get("PA_LINX_THREADS", "1"))   # em_dm: LINX chunks run at once (host threads)
GRAD_SPECB = int(os.environ.get("PA_GRAD_SPECB", "4")) or None  # cosmologies per device per
    # spectrum-stage jvp call (the gradient's memory peak; sub-batching it costs no extra work); em_dm: ABCMB main's
    # run_parallel_cosmologies_jvp spectra_chunk
LINX_CHUNK = int(os.environ.get("PA_LINX_CHUNK", "64"))     # em_dm: cosmologies per vmapped LINX call (-k: 64)
PROF_MAXIT = int(os.environ.get("PA_PROF_MAXIT", "40"))   # em_dm: Levenberg-Marquardt iterations of the nuisance fits
# Multimodality (lm_tools): MS_K extra starts per row at MS_NPTS grid points per POI (0 = none),
# +-MS_SPREAD profile sigmas along the softest warm Gauss-Newton directions; converged starts more
# than MS_DX (scaled sigma, max-norm) apart are distinct minima, closer ones must agree in chi2 to
# MS_DCHI2; the interval stop waits for the extra starts (MS_WAIT). Branch seeds: every distinct
# minimum a spread start found (not the warm start's one at that point), at most MS_BRANCH_MAX per
# POI, each an ordinary LM run of BR_MAXIT iterations at every grid point of its POI.
MS_K = int(os.environ.get("PA_MS_K", "3"))
MS_NPTS = int(os.environ.get("PA_MS_NPTS", "6"))
MS_SPREAD = float(os.environ.get("PA_MS_SPREAD", "2.0"))
MS_DX = float(os.environ.get("PA_MS_DX", "0.5"))
MS_DCHI2 = float(os.environ.get("PA_MS_DCHI2", "0.1"))
MS_WAIT = os.environ.get("PA_MS_WAIT", "1") != "0"
MS_BRANCH_MAX = int(os.environ.get("PA_MS_BRANCH_MAX", "4"))
# a spread start more than MS_START_DCHI2 above its row's start (the quadratic puts it at MS_SPREAD^2) is pulled
# back toward it (_cap_spread)
MS_START_DCHI2 = float(os.environ.get("PA_MS_START_DCHI2", str(4.0 * MS_SPREAD ** 2)))
BR_MAXIT = int(os.environ.get("PA_BR_MAXIT", "10"))
# Branch starts and early stop (em_dm, 2026-12-11; the old scheme, every branch row at the seed's own values for BR_MAXIT
# iterations, cost the Planck emwimp_neff_1d runs 2-3 h of wall time for one moved interval end). PA_BR_LR=1: each branch row
# starts at the lowest-chi2 of the seed's values, the linear response from the seed (the curvature AT the seed: one gradient
# per seed with every parameter free; the warm point's curvature describes the other basin) and, in chi runs, the LINX-exact
# surrogate fit from that (_surrogate_start on the engine model captured at the seed). PA_BR_DROP=k > 0: after
# PA_BR_DROP_AFTER iterations a branch row stops once chi2 - k x (its Newton decrement, the Gauss-Newton model's remaining gain)
# is still above its grid point's pre-branch envelope: it can no longer lower the profile. Not in the run signature (the
# phases before the branches are unchanged).
BR_LR = os.environ.get("PA_BR_LR", "1") != "0"
BR_DROP = float(os.environ.get("PA_BR_DROP", "3"))
BR_DROP_AFTER = int(os.environ.get("PA_BR_DROP_AFTER", "2"))
# em_dm (2026-12-15): the warm rows' minima also seed branches where neighbouring warm rows sit in different basins (a step that
# misses the warm track's extrapolation from both sides by more than PA_BR_JUMP of chi2 in the rows' quadratic models; 0 = off).
# See the branches phase. With it off the same test still runs, at threshold BR_JUMP_TOL, and only reports (2026-12-18): a
# ** BASIN CHANGE warning on the POI's summary line and the npz key basin_change.
BR_JUMP = float(os.environ.get("PA_BR_JUMP", "0"))
BR_JUMP_TOL = BR_JUMP if BR_JUMP > 0 else 1.0
# em_dm (orchestration audit 2026-12-21): each minimum of a branch grid point runs once. Two points are the same minimum
# within BR_DX (max-norm in scaled sigma, as cluster_points; default the multistart's own resolution MS_DX). A branch row is
# not started when its start lies within BR_DX of a lower start of another seed at its grid point, or of a converged usual /
# spread row there that is no higher; in the branch LM a row stops (counted as dropped) once it comes within BR_DX of a lower
# row of its grid point (branch, or converged usual / spread). A/B (Planck emwimp_neff_1d, 2026-12-21): branch rows 116 -> 69
# (h) and 87 -> 45 (omega_cdm), branch wall -25% / -9%, profiles within 0.0013, interval ends within 5e-7. Not in the run
# signature (as PA_BR_DROP).
BR_DX = float(os.environ.get("PA_BR_DX", str(MS_DX)))
_BR_DUP = [None]          # em_dm: (group (N,), {group: X of converged usual / spread rows}, {group: their chi2}) for lm_rows
# MLE PRE-PASS: solve the joint D-dim fit first (same optimizer, all parameters free), recenter
# every POI grid on it with a span from its Gauss-Newton errors, and warm-start there.
MLE_PREPASS = os.environ.get("PA_MLE_PREPASS", "0") != "0"
MLE_MAXITER = int(os.environ.get("PA_MLE_MAXITER", "40"))
MLE_SURROGATE = os.environ.get("PA_MLE_SURROGATE", "0") != "0"    # em_dm: surrogate start for the joint fit (chi runs)
MLE_SIG_CLIP = float(os.environ.get("PA_MLE_SIG_CLIP", "3.0"))  # grid sigma clamped to [1/clip, clip] x prior
POI_SLICE = os.environ.get("PA_POI_SLICE", "0") != "0"   # multi-node scale-out: each
# rank owns a DISJOINT subset of POIs (POIS[RANK::NPROC]) and runs its own lockstep,
# writing only its own per-POI npz -> no shared-file clobber, no MPI gather.
XBOX = float(os.environ.get("PA_XBOX", "5.0"))         # default free-dim box (scaled sigmas)
BOXLO = np.array([-XBOX if _BOX.get(k, (None, None))[0] is None else float(_BOX[k][0]) for k in ORDER])
BOXHI = np.array([XBOX if _BOX.get(k, (None, None))[1] is None else float(_BOX[k][1]) for k in ORDER])
if not ((BOXLO <= 0) & (BOXHI >= 0) & (BOXLO < BOXHI)).all():
    raise ValueError(f"{CONFIG_ABS}: each box must contain 0 (the config cen): "
                     f"{ {k: (BOXLO[i], BOXHI[i]) for i, k in enumerate(ORDER)} }")
WARM_LR = os.environ.get("PA_WARM_LR", "0") != "0"     # rows start at the warm-point linear response
# Levenberg-Marquardt: STEP_MAX caps each step (max-norm, sigma units): a far row's first steps can
# otherwise reach cosmologies where an ODE solve hits max_steps. LM_K damping values per iteration,
# a decade apart around the row's current lambda; a step is taken when its actual chi2 drop is at
# least LM_ETA of the Gauss-Newton prediction. A row whose LM_K candidates all fail keeps its point
# (and its gradient) and raises its lambda 1000x, so its next ladder starts at the most-damped step that just failed; STALL_MAX such iterations in a row, or
# lambda > LM_LAMBDA_MAX, stops it as stalled.
STEP_MAX = float(os.environ.get("PA_STEP_MAX", "1.0"))
LM_K = int(os.environ.get("PA_LM_K", "4"))
LM_LADDER = 10.0 ** (np.arange(LM_K) - 1)
LM_LAMBDA0, LM_LAMBDA_MIN, LM_LAMBDA_MAX = 1e-3, 1e-7, 1e8
LM_ETA = 1e-4
STALL_MAX = int(os.environ.get("PA_STALL_MAX", "3"))
TRACE_EVALS = os.environ.get("PA_TRACE_EVALS", "0") != "0"   # log every batch before evaluating it, so
#   a run that aborts inside ABCMB leaves the offending cosmologies as its last log lines

POIS = os.environ.get("PA_POIS", ",".join(k for k in ORDER if k not in BBN_NUIS)).split(",")
POIS = [p.strip() for p in POIS if p.strip() in ORDER]
# PA_POI2D="a,b": a 2D profile of the pair (profile_2d) instead of the 1D profiles; PA_NPTS2D points per axis unless
# the config gives grid2d = {name: (lo, hi, n)}
POI2D = [p.strip() for p in os.environ.get("PA_POI2D", "").split(",") if p.strip()]
NPTS2D = int(os.environ.get("PA_NPTS2D", "11"))
# PA_GRID2D='{"name": [v, ...]}' (JSON, explicit values) overrides the config grid2d per axis, e.g. one more row
# of an existing 2D profile under a new PA_TAG (the notebook merges tags by coordinate)
GRID2D_ENV = os.environ.get("PA_GRID2D", "")
# em_dm: PA_GRID='{"name": [lo, hi], ...}' (JSON) sets or overrides the config's fixed 1D spans (config "grid"), e.g. a profile
# whose Fisher-width grid ended below the 95% level on one side (with PA_NPTS for the same spacing)
if os.environ.get("PA_GRID"):
    import json as _json
    CFG["grid"] = {**(CFG.get("grid") or {}), **{k: tuple(v) for k, v in _json.loads(os.environ["PA_GRID"]).items()}}
if POI2D and (len(POI2D) != 2 or POI2D[0] == POI2D[1] or not set(POI2D) <= set(ORDER)):
    raise ValueError(f"PA_POI2D needs two distinct parameters of the order {ORDER}, got {POI2D}")
RANK = int(os.environ.get("SLURM_PROCID", 0))
NPROC = int(os.environ.get("SLURM_NPROCS", 1))

# A config may carry toy = {"chi2": f(theta_D) -> chi2 (jax)}: a toy objective in place of ABCMB and the
# likelihoods (scan/configs/toy_bimodal.py, pytests/test_profile_toy.py). Only values_rows / grad_gn_rows
# change (gradient by AD, curvature = the Hessian with its eigenvalues floored, standing in for J^T W J);
# the row machinery, the phases and the outputs are the production code.
TOY = CFG.get("toy", None)
# YHe: config bbn = "linx" (the LINX stage below), "table" (ABCMB's sBBN table, YHe(omega_b) with its tangent), or
# absent (fixed YHe / ABCMB's default)
BBN_TYPE = str(CFG.get("bbn", "")).lower()
if BBN_TYPE not in ("", "linx", "table"):
    raise ValueError(f"{CONFIG_ABS}: bbn must be 'linx', 'table' or absent, not {BBN_TYPE!r}")
if TOY is None:
    # em_dm: the likelihood combination (presets.COMBINATIONS[COMBO]: Planck PR3 plik / P-ACT / SPT-3G, low-ell TT
    # and EE, Planck lensing, DESI) and em_dm's Profiler, which fits its nuisances per cosmology at fixed theory and
    # gives the chi2, gradient and Gauss-Newton matrix with them profiled out (Schur complement). Engine settings:
    # presets.engine (l_max, hierarchy, lensing, halofit, j_l), plus the tolerances and lna grid below.
    if COMBO not in COMBINATIONS:
        raise ValueError(f"PA_COMBO must be one of {sorted(COMBINATIONS)}, not {COMBO!r}")
    if MOCK is not None and (COMBO != "pliklite" or BBN_LIKE is None):
        raise ValueError(f"PA_MOCK needs PA_COMBO=pliklite and bbn_like (the mock has plik_lite and BBN data), not {COMBO!r}")
    combo = COMBINATIONS[COMBO](**({"mock": MOCK} if MOCK is not None else {}))
    if MOCK is not None:
        print(f"[mock] {os.environ['PA_MOCK']}: clik {MOCK['clik']}; tau_reion {MOCK['tau_reion']}, A_planck prior "
              f"{combo.nuisance_prior['A_planck']}; Yp {BBN_LIKE['Yp']}, DH {BBN_LIKE['DH']}; LINX nuisance prior means "
              + ", ".join(f"{k} {v:.4g}" for k, v in BBN_PRIOR_MEAN.items()), flush=True)
    if set(combo.nuisance_default) & {"tau_n_fac"}:
        raise ValueError("the combination must not hold the BBN likelihoods: their nuisances are LINX inputs, "
                         "fitted with the cosmology (config bbn_like), not by the Profiler")
    prof = Profiler(combo, maxit=PROF_MAXIT, gn_chunk=int(os.environ.get("PA_GN_CHUNK", "16")))   # em_dm: rows per
    #   vmapped Gauss-Newton call (a 64-row Planck block: loop 122 s, 16 rows/call 42 s, 64 rows/call 13 s)
    ENGINE = dict(_engine_settings(COMBO, combo))
    ENGINE.setdefault("PE_solver", "fixediter_kvaerno5")   # ABCMB main's fixed-iteration Kvaerno5 (#94), stated
    ENGINE.update(CFG.get("engine", {}) or {})          # config overrides
    
    KGRID = os.environ.get("KGRID", "")
    ENGINE.pop("ksets", None)
    if KGRID:
        ENGINE.update(k_grid="sparse", ksets=os.path.abspath(KGRID))
    else:
        ENGINE["k_grid"] = "dense"

    LMAX = int(ENGINE["l_max"])
    model = Model(user_species=USER_SPECIES,
                  rtol_large_k_PE=RTOL, atol_large_k_PE=RTOL * 1e-2,
                  rtol_small_k_PE=min(1e-5, RTOL), max_steps_PE=16384, lna_grid_mode="recomb",
                  **({"bbn_type": "table"} if BBN_TYPE == "table" else {"bbn_type": ""}), **ENGINE)
    print(f"[engine] ABCMB {os.path.dirname(abcmb.__file__)}: {COMBO}, " + ", ".join(f"{k} {v}" for k, v in
          ENGINE.items()) + f" (model PE_solver {model.specs.get('PE_solver')}); {len(prof.names)} nuisances profiled"
          + (", YHe from the sBBN table" if BBN_TYPE == "table" else ""), flush=True)
else:
    prof = model = None
    _toy_f = TOY["chi2"]
    _toy_chi2_B = jax.jit(jax.vmap(_toy_f))
    _toy_cgh_B = jax.jit(jax.vmap(lambda t: (_toy_f(t), jax.grad(_toy_f)(t), jax.hessian(_toy_f)(t))))
# BBN stage (bbn = "linx"): LINX per row gives YHe / Neff / T_nu_massless from omega_b and Delta_Neff_init.
# Delta_Neff_init is Delta Neff at the START of BBN, not the cosmology's (scan/bbn_stage.py).
BBN = None
LINX_ONLY = set()          # LINX inputs that are not ABCMB parameters (Delta_Neff_init, log10_m_chi, BBN nuisances)
class LinxStage:
    """em_dm: -k's scan/bbn_stage.LinxStage interface on em_dm's LinxBatch (LINX main; LINX-emwimp for chi). Inputs
    in_names = (omega_b, Delta_Neff_init[, log10_m_chi], tau_n_fac, q0..); outputs (YHe (CMB mass fraction), Neff,
    T_nu_massless / T_CMB, YHe_BBN, 1e5 D/H), D/H scaled by 1e5 as -k's stage gives it. With g_chi != 0 an EM-coupled
    thermal relic chi of mass 10**log10_m_chi MeV (the EM-WIMP model); curv: the background inputs whose second-order
    rows hessian_rows() gives (chi only)."""

    def __init__(self, reaction_net, g_chi=0., chi_is_boson=False, curv=()):
        self.lb = LinxBatch(reaction_net=reaction_net, chunk=LINX_CHUNK, g_chi=g_chi, chi_is_boson=chi_is_boson,
                            curv=tuple(curv), threads=LINX_THREADS,
                            row_threads=int(os.environ.get("PA_LINX_ROW_THREADS", "32")))
        self.chi, self.curv, self.b_chunk = self.lb.chi, self.lb.curv, LINX_CHUNK
        self.in_names = tuple(self.lb.IN)
        self.i_tau = self.lb.i_tau
        self.n_in, self.nq = len(self.in_names), self.lb.n_rates
        self.reaction_names = tuple(self.lb.network.nuclear_net.reactions_names)
        self.n_fallback = 0

    def x_default(self, omega_b, dneff):
        """(N, n_in) inputs with LINX's nuisances at their reference values (tau_n_fac 1, q 0); with chi,
        log10_m_chi 3 (1 GeV: decoupled; a run sets its own)."""
        ob = np.asarray(omega_b, float).reshape(-1); dn = np.asarray(dneff, float).reshape(-1)
        x = np.zeros((len(ob), self.n_in)); x[:, 0] = ob; x[:, 1] = dn; x[:, self.i_tau] = 1.0
        if self.chi:
            x[:, 2] = 3.0
        return x

    def values(self, x):
        y = self.lb.values(x)
        y[:, 4] *= 1e5
        return y

    def values_and_jac(self, x):
        y, J = self.lb.values_and_jac(x)
        y[:, 4] *= 1e5
        J[:, 4] *= 1e5
        return y, J

    def hessian_rows(self, x):
        K = self.lb.hessian_rows(x)
        K[:, 4] *= 1e5
        return K


if TOY is None and BBN_TYPE == "linx":
    if "omega_b" not in ORDER:
        raise ValueError(f"{CONFIG_ABS}: bbn=linx needs omega_b in order")
    # em_dm: without Delta_Neff_init in the order (lcdm), LINX runs at Delta_Neff_init = 0
    for _k in ("YHe", "Neff", "N_nu_massless", "T_nu_massless"):
        if _k in FIXED:
            raise ValueError(f"{CONFIG_ABS}: bbn=linx sets {_k}; remove it from fixed")
    # config linx_chi = {"g_chi": 4.0, "boson": False}: an EM-coupled thermal relic chi of mass 10**log10_m_chi MeV
    # in the plasma (the EM-WIMP model; abcmb/linx thermo.rho_chi); log10_m_chi is then a parameter of the run
    _chi = CFG.get("linx_chi") or {}
    # LINX's exact second-order term in the curvature (_gn_block_linx) for the background inputs in config linx_curv
    # (default: log10_m_chi when chi is on, else none; PA_LINX_CURV=a,b or none overrides): Gauss-Newton drops it,
    # and along a decoupling input it is the leading curvature (TODO item 2)
    _lc = os.environ.get("PA_LINX_CURV", None)
    LINX_CURV = ([] if _lc.strip().lower() in ("", "none") else [s.strip() for s in _lc.split(",")]) if _lc is not None \
        else list(CFG.get("linx_curv", ["log10_m_chi"] if _chi.get("g_chi", 0.) else []))
    BBN = LinxStage(CFG.get("linx_reaction_net", "key_PRIMAT_2023"), g_chi=float(_chi.get("g_chi", 0.)),
                    chi_is_boson=bool(_chi.get("boson", False)), curv=LINX_CURV)
    if BBN_LIKE is not None and list(BBN.in_names[BBN.i_tau:]) != BBN_NUIS:
        raise ValueError(f"LINX's nuisances {BBN.in_names[BBN.i_tau:]} vs the BBN likelihoods' {BBN_NUIS}")
    if BBN.chi != ("log10_m_chi" in ORDER):
        raise ValueError(f"{CONFIG_ABS}: log10_m_chi in order needs linx_chi with g_chi != 0, and vice versa")
    # em_dm: with chi a LINX Jacobian costs ~8x more, so speculating all of a value pass's candidates (4 per row) would
    # outlast the engine's pass; instead the derivative block computes its rows' Jacobians next to the engine (_bbn_jac)
    if LINX_SPECULATE is None:
        LINX_SPECULATE = not BBN.chi
    _CURV_IDX = {ORDER.index(n) for n in LINX_CURV if n in ORDER}
    LINX_ONLY = set(BBN.in_names) - {"omega_b"}
    I_OB = ORDER.index("omega_b")
    I_DN = ORDER.index("Delta_Neff_init") if "Delta_Neff_init" in ORDER else None
    # the stage inputs that are parameters of this run (global index -> stage column); the others stay at
    # their reference values (tau_n_fac 1, q 0)
    BBN_IDX = [ORDER.index(n) for n in BBN.in_names if n in ORDER]
    BBN_COLS = [BBN.in_names.index(ORDER[i]) for i in BBN_IDX]
    print(f"[bbn] LINX stage ({CFG.get('linx_reaction_net', 'key_PRIMAT_2023')}) on one host device, vmapped in "
          f"chunks of {BBN.b_chunk}" + (f", m_chi = 10**log10_m_chi MeV (g_chi {_chi['g_chi']})" if BBN.chi else "")
          + f"; {BBN.nq} reactions" + (": BBN likelihood on, nuisances " + ", ".join(
              f"{n} = {r}" for n, r in zip(BBN_NUIS[1:], BBN.reaction_names)) + f" and tau_n_fac (sigma "
              f"{BBN_LIKE['tau_n_sig']}); data Yp {BBN_LIKE['Yp']}, DH {BBN_LIKE['DH']}" if BBN_LIKE else ""),
          flush=True)
    if not set(LINX_CURV) <= set(ORDER):
        raise ValueError(f"{CONFIG_ABS}: linx_curv {LINX_CURV} must name parameters of the run")
    # the engine's inputs in a LINX run, pushed by _gn_block_linx instead of the parameters: the direct parameters
    # (not LINX-only) and the three LINX outputs the engine reads
    U_DIRECT = [i for i in range(D) if ORDER[i] not in LINX_ONLY]
    # em_dm: the u directions pushed through the engine; Neff and T_nu_massless move only with Delta_Neff_init
    # (LINX's background), so without it in the order only YHe of the three is pushed
    U_PUSH = list(range(len(U_DIRECT))) + ([len(U_DIRECT), len(U_DIRECT) + 1, len(U_DIRECT) + 2]
                                           if I_DN is not None or BBN.chi else [len(U_DIRECT)])
    print(f"[bbn] gradients: {len(U_PUSH)} engine directions ({', '.join(ORDER[i] for i in U_DIRECT)}, "
          f"{'YHe, Neff, T_nu' if len(U_PUSH) > len(U_DIRECT) + 1 else 'YHe'}) chained with LINX's Jacobian"
          + (f"; LINX second-order term along {', '.join(LINX_CURV)}" if LINX_CURV else ""), flush=True)
CEN = jnp.asarray(CENTER); SIG = jnp.asarray(SIGMA)
try:
    NDEV = len(jax.devices('gpu'))
except Exception:
    NDEV = 1
DO_SHARD = NDEV > 1


def _kchunk(B, B_max):
    """em_dm: k_chunk_size for an ABCMB call on B cosmologies whose largest bucket is B_max
    (ABCMB/.pr_review/gravitax_bench/KCHUNK_SCALING.md). The per-chunk vmapped solve runs in lockstep, so chunk 100
    pays off only once chunk x cosmologies-per-GPU fills the GPU; with fewer cosmologies per GPU, larger chunks win.
    Each GPU is filled up to the lane count of the B_max bucket at chunk 100, so peak memory never grows. Chunks are
    k slices without padding (a chunk >= n_k is one all-k kernel); results move only at XLA noise, so resume-safe."""
    if not KCHUNK_ADAPT:
        return 100
    per_dev = lambda b: max(1, -(-b // NDEV))
    return max(100, 100 * per_dev(B_max) // per_dev(B))


# ======================================================================
# rows: BASE (N,D) physical point with the fixed dims set, FREE (N,P') free-dim indices,
# X (N,P') free dims in scaled coords x = (theta - CENTER) / SIGMA
# ======================================================================
def nuis_idx_of(poi_idx):
    """global param indices (length P) that are FREE for a row with this POI."""
    return [i for i in range(D) if i != poi_idx]


def theta_of(base, free, x):
    """physical D-vector of one row (numpy)."""
    theta = np.array(base, float)
    theta[free] = CENTER[free] + SIGMA[free] * np.asarray(x, float)
    return theta


def phys_box(free):
    """(lo, hi) of the physical bounds of free dims in scaled coords (+-inf where open)."""
    return (BLO[free] - CENTER[free]) / SIGMA[free], (BHI[free] - CENTER[free]) / SIGMA[free]


def scaled_box(free):
    """(lo, hi) of a row's free dims in scaled coords: the box (config 'box', else +-XBOX) inside the
    physical bounds."""
    plo, phi = phys_box(free)
    return np.maximum(plo, BOXLO[free]), np.minimum(phi, BOXHI[free])


def build_dict(theta, bbn_y=None):
    """physical D-vector (ORDER) -> ABCMB param dict (host floats, call_batched).
    ln10As is stored as A_s; everything else passes through by name. With the BBN stage, bbn_y =
    (YHe, Neff, T_nu_massless) of this row replaces Delta_Neff_init."""
    p = dict(FIXED)
    for i, name in enumerate(ORDER):
        if name == "ln10As":
            p["A_s"] = float(np.exp(theta[i]) / 1e10)
        elif name in LINX_ONLY:
            continue
        else:
            p[name] = float(theta[i])
    if bbn_y is not None:
        p["YHe"], p["Neff"], p["T_nu_massless"] = (float(v) for v in bbn_y[:3])
    return {k: float(v) for k, v in p.items()}       # em_dm: no integer leaves (N_nu_massive) into ABCMB main


def _bbn_X(thetas):
    """(N, n_in) LINX-stage inputs of physical D-vectors: omega_b, Delta_Neff_init and whichever BBN
    nuisances are parameters of this run; the rest at their reference values."""
    th = np.asarray(thetas, float).reshape(-1, D)
    X = BBN.x_default(th[:, I_OB], np.zeros(len(th)) if I_DN is None else th[:, I_DN])
    for i, c in zip(BBN_IDX, BBN_COLS):
        X[:, c] = th[:, i]
    return X


_LINX_VALS = [{}]   # em_dm (chi): {LINX-input row bytes: y} of the last _bbn_values call (a value pass's candidates)
_NU_VALS = [{}]     # em_dm: {theta bytes: best-fit nuisances (n,)} of the last value pass's cosmologies (_nu_of)


def _bbn_values(thetas):
    """(N, 5) [YHe, Neff, T_nu_massless, YHe_BBN, DH] of physical D-vectors through the LINX stage; None
    without it."""
    if BBN is None:
        return None
    X = _bbn_X(thetas)
    t0 = time.perf_counter()
    ys = BBN.values(X)
    if TRACE_EVALS:                            # on the critical path: the engine waits for these
        print(f"[time] linx values {len(X)} rows {time.perf_counter() - t0:.1f}s (before the engine)", flush=True)
    if BBN.chi:
        _LINX_VALS[0] = {X[k].tobytes(): ys[k] for k in range(len(X))}
    return ys


def _bbn_chi2(thetas, ys):
    """(N,) the BBN likelihood of the rows: the Gaussian terms on Y_p(BBN) and D/H plus the Gaussian priors on
    the BBN nuisances, ((theta - prior mean) / prior sigma)^2; 0 without bbn_like."""
    if BBN_LIKE is None:
        return 0.0
    th = np.asarray(thetas, float).reshape(-1, D)
    c = (((ys[:, 3] - BBN_LIKE["Yp"][0]) / BBN_LIKE["Yp"][1]) ** 2
         + ((ys[:, 4] - BBN_LIKE["DH"][0]) / BBN_LIKE["DH"][1]) ** 2)
    for k in BBN_NUIS:
        i = ORDER.index(k)
        c = c + ((th[:, i] - BBN_PRIOR_MEAN[k]) / SIGMA[i]) ** 2
    return c


_BUCKETS = sorted(int(v) for v in os.environ.get("PA_BUCKETS", "").split(",") if v.strip())


def _bucket(n, cap):
    """batch size for n rows: the smallest NDEV * 2^k >= n, at most cap (few compiled shapes, padding <= 2x).
    em_dm: PA_BUCKETS=4,32,256 (optional) allows only these sizes (the smallest >= n, at most cap; cap itself is always
    allowed): every size compiles its own engine programs (per gradient size ~10 min: perturbation jvp 387 s + spectra
    jvp 179 s, bbn_tests/shakeout/cprobe_*.log), so on a cold cache padding an in-between block up is cheaper than
    compiling for it. Off by default; UNTESTED on GPU as of 2026-12-09."""
    if _BUCKETS:
        return min([v for v in _BUCKETS if v >= n and v <= cap] + [cap])
    b = NDEV
    while b < n and b < cap:
        b *= 2
    return min(b, cap)


def _padded(n, cap, *arrs):
    """split range(n) into chunks of <= cap rows, each padded (last row repeated) to its bucket;
    yields (start, stop, padded arrays)."""
    for s in range(0, n, cap):
        e = min(s + cap, n); m = _bucket(e - s, cap)
        idx = np.concatenate([np.arange(s, e), np.full(m - (e - s), e - 1)])
        yield s, e, [a[idx] for a in arrs]


# ======================================================================
# values via call_batched (no AD): every acceptance test uses these
# ======================================================================
def _chi2_from_out(out, keys=None):
    """em_dm: the combination's chi2 (B,) on a batched Output, its nuisances profiled (profiling.Profiler: fitted per
    cosmology at fixed theory; the likelihoods without nuisances, e.g. DESI, added). keys (B,), optional: the
    cosmologies' theta bytes, under which their best-fit nuisances are kept for the gradient pass (_nu_of)"""
    chi2, nu = prof.values(out)
    if keys is not None:
        _NU_VALS[0].update(zip(keys, nu))
    chi2 = np.asarray(chi2, dtype=float)
    return np.where(np.isfinite(chi2), chi2, 1e6)


def _trace(tag, BASE, FREE, X):
    if TRACE_EVALS:
        print(f"[eval] {tag} BEGIN {time.strftime('%H:%M:%S')} N={len(X)} ({' '.join(ORDER)})", flush=True)
        for b in range(len(X)):
            print(f"[eval]   row{b:3d} " + " ".join(f"{v:.7g}" for v in theta_of(BASE[b], FREE[b], X[b])),
                  flush=True)


def _toy_values(BASE, FREE, X):
    th = np.array([theta_of(BASE[b], FREE[b], X[b]) for b in range(len(X))])
    return np.array(_toy_chi2_B(jnp.asarray(th)), dtype=float)      # a copy: lm_rows updates it in place


def _toy_gn(BASE, FREE, X):
    """chi2, gradient and a PSD curvature of the toy objective in each row's scaled free coordinates:
    the Hessian with its eigenvalues floored stands in for the Gauss-Newton matrix (PSD like J^T W J,
    so a saddle is as invisible to it as to the production curvature)."""
    N, Pp = X.shape
    th = np.array([theta_of(BASE[b], FREE[b], X[b]) for b in range(N)])
    c, g, H = (np.array(v, dtype=float) for v in _toy_cgh_B(jnp.asarray(th)))
    G = np.empty((N, Pp)); HH = np.empty((N, Pp, Pp))
    for b in range(N):
        f = FREE[b]; s = SIGMA[f]
        G[b] = g[b, f] * s
        Hb = H[b][np.ix_(f, f)] * s[:, None] * s[None, :]
        ev, V = np.linalg.eigh(0.5 * (Hb + Hb.T))
        HH[b] = (V * np.maximum(ev, 1e-6 * max(float(ev.max()), 1e-12))) @ V.T
    return c, G, HH


def values_rows(BASE, FREE, X):
    """(N,) total chi^2 (profiled + low-ell) of the rows, through call_batched in bucketed chunks of
    <= VAL_CHUNK cosmologies (the per-device working set is set by the chunk, not by N)."""
    if TOY is not None:
        return _toy_values(BASE, FREE, X)
    N = len(X); out = np.empty(N); t_val = time.perf_counter()
    _trace("value", BASE, FREE, X)
    th_all = [theta_of(BASE[k], FREE[k], X[k]) for k in range(N)]
    _NU_VALS[0] = {}                          # em_dm: this pass's best-fit nuisances, for the next gradient pass
    ys_all = _bbn_values(th_all)              # em_dm: LINX for every row first (one CPU pass), then their Jacobians
    _bbn_speculate(th_all)                    # in the worker thread while the GPUs run the engine (_bbn_speculate)
    for s, e, (ix,) in _padded(N, VAL_CHUNK, np.arange(N)):
        th = [th_all[k] for k in ix]
        ys = None if ys_all is None else ys_all[ix]
        batch = [build_dict(th[k], None if ys is None else ys[k]) for k in range(len(ix))]
        c = _chi2_from_out(model.run_parallel_cosmologies(batch, k_chunk_size=_kchunk(len(batch), VAL_CHUNK),
                                                          shard=DO_SHARD), keys=[t.tobytes() for t in th])
        if ys is not None:
            c = c + _bbn_chi2(th, ys)
        out[s:e] = np.where(np.isfinite(c), c, 1e6)[:e - s]     # a failed solve (CMB or BBN) is rejected
    if TRACE_EVALS:
        print(f"[time] value pass {N} rows {time.perf_counter() - t_val:.1f}s", flush=True)
        print(f"[eval] value END {time.strftime('%H:%M:%S')} chi2 " + " ".join(f"{v:.3f}" for v in out), flush=True)
    return out


# ======================================================================
# gradient + Gauss-Newton curvature (AD only)
# ======================================================================
def _phys_to_derived(thD, bbn=None):
    """physical D-vector -> derived param dict, _to_float'd so the jvp tangent's
    inexact-array tree matches staged_cl_and_grad's _to_float'd primal. With the BBN stage, bbn =
    (y, J, th0) of the row: YHe / Neff / T_nu_massless enter as y + J (thD - th0)[omega_b, Delta_Neff_init],
    exact at th0 with the exact first derivative, so the jvp carries LINX's tangent without re-running it."""
    p = dict(FIXED)
    for i, name in enumerate(ORDER):
        if name == "ln10As":
            p["A_s"] = jnp.exp(thD[i]) / 1e10
        elif name in LINX_ONLY:
            continue
        else:
            p[name] = thD[i]
    if bbn is not None:
        y, J, th0 = bbn
        dx = jnp.stack([thD[i] - th0[i] for i in BBN_IDX])
        lin = jnp.asarray(y)[:3] + jnp.asarray(J)[:3][:, BBN_COLS] @ dx
        p["YHe"], p["Neff"], p["T_nu_massless"] = lin[0], lin[1], lin[2]
    return _bg_to_float(model.add_derived_parameters(p))


def _engine_gn(full_ps, per, nu=None):
    """chi2 (B,), gradient (B, n) and Gauss-Newton matrix (B, n, n) of the combination (its nuisances profiled: the
    Profiler fits them at each row's theory, then the Schur complement; envelope-theorem gradient) along n tangent
    directions per row: full_ps the rows' derived dicts, per[b][j] the filtered tangent dict of row b along direction
    j. em_dm: one ABCMB main run_parallel_cosmologies_jvp call (for -k's staged_cl_and_grad) and profiling.Profiler
    (for -k's plik / low-ell Gauss-Newton). nu (B, n), optional: the rows' best-fit nuisances from the value pass
    (_nu_of), where gauss_newton then evaluates instead of refitting them."""
    B, n = len(per), len(per[0])
    params_dots = [jax.tree.map(lambda *xs: jnp.stack(xs), *[per[b][j] for b in range(B)]) for j in range(n)]
    out = model.run_parallel_cosmologies_jvp(full_ps, params_dots, k_chunk_size=_kchunk(B, AD_BCHUNK), shard=DO_SHARD,
                                             spectra_chunk=GRAD_SPECB)
    c, g, H = prof.gauss_newton(out, nu)
    return np.array(c, float), np.array(g, float), np.array(H, float)   # copies: written by the callers


def _nu_of(th_np):
    """em_dm: the best-fit nuisances (B, n) the last value pass found for the rows th_np (B, D) (its accepted
    candidates, matched on their theta bytes), for prof.gauss_newton; None unless it fitted every row."""
    keys = [np.asarray(t, float).tobytes() for t in th_np]
    cache = _NU_VALS[0]
    return np.stack([cache[k] for k in keys]) if keys and all(k in cache for k in keys) else None


def _bbn_like_gn(c, g, H, th_np, ys, Js, FREE):
    """add the BBN likelihood (config bbn_like) to the rows' chi2, gradient and curvature (in place): its residuals'
    Gauss-Newton terms and the nuisance priors, in the rows' scaled coordinates (direction j = SIGMA[i] e_i)."""
    if BBN_LIKE is None:
        return c, g, H
    c = c + _bbn_chi2(th_np, ys)
    col_of = dict(zip(BBN_IDX, BBN_COLS))
    sY, sDH = BBN_LIKE["Yp"][1], BBN_LIKE["DH"][1]
    for b in range(len(c)):
        r = np.array([(ys[b, 3] - BBN_LIKE["Yp"][0]) / sY, (ys[b, 4] - BBN_LIKE["DH"][0]) / sDH])
        Jr = np.zeros((2, FREE.shape[1]))
        for j in range(FREE.shape[1]):
            i = int(FREE[b, j])
            if i in col_of:
                Jr[0, j] = Js[b, 3, col_of[i]] * SIGMA[i] / sY
                Jr[1, j] = Js[b, 4, col_of[i]] * SIGMA[i] / sDH
            if ORDER[i] in BBN_NUIS:
                xj = (th_np[b, i] - BBN_PRIOR_MEAN[ORDER[i]]) / SIGMA[i]
                g[b, j] += 2.0 * xj; H[b, j, j] += 2.0
        g[b] += 2.0 * Jr.T @ r; H[b] += 2.0 * Jr.T @ Jr
    return c, g, H


_LINX_KPOOL = concurrent.futures.ThreadPoolExecutor(max_workers=1)   # em_dm (chi): Hessian rows next to the Jacobians
_LINX_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1)   # LINX's Hessian rows next to the engine
_LINX_SPEC_FUT = [None]   # em_dm: future of {LINX-input row bytes: (y, J)} from the last value pass (_bbn_speculate)


def _bbn_speculate(thetas):
    """em_dm: LINX's values + Jacobians of a value pass's rows, computed on the host CPU in the worker thread while
    the GPUs run that pass's engine and nuisance fit; the next derivative block (_bbn_jac) takes its rows (the
    accepted candidates) from here instead of computing them on the critical path. Measured on the Planck value
    pass (232 rows): the engine is not slowed (331.3 vs 330.7 s), the results are bitwise the same, no recompile.
    Rows are matched exactly on their LINX inputs; a row not found is computed as before."""
    if BBN is None or not LINX_SPECULATE or len(thetas) == 0:
        return
    X = _bbn_X(np.asarray(thetas))

    def work():
        ys, Js = BBN.values_and_jac(X)
        return {X[k].tobytes(): (ys[k], Js[k]) for k in range(len(X))}
    _LINX_SPEC_FUT[0] = _LINX_POOL.submit(work)


def _bbn_jac_deferred(th_np, curv, krows):
    """em_dm, chi without speculation: values (B, 5) now (from the last value pass where the rows are its accepted
    candidates, else LINX), and FUTURES of the Jacobians (B, 5, n_in) and, with curv, of the Hessian rows (B, 5,
    n_curv, n_in; NaN where krows is False: rows with no curvature input free never use them), computed on the host
    CPU (two worker threads) while the caller runs the engine, which needs only the values."""
    X = _bbn_X(th_np); t0 = time.perf_counter()
    cache = _LINX_VALS[0]
    hit = np.array([X[k].tobytes() in cache for k in range(len(X))], bool)
    ys = np.empty((len(X), 5))
    if (~hit).any():
        ys[~hit] = BBN.values(X[~hit])
    for k in np.flatnonzero(hit):
        ys[k] = cache[X[k].tobytes()]
    if TRACE_EVALS:
        print(f"[eval] bbn values {len(X)} rows ({int(hit.sum())} from the value pass) {time.perf_counter() - t0:.0f}s",
              flush=True)

    def jac():
        t1 = time.perf_counter()
        J = BBN.values_and_jac(X)[1]
        if TRACE_EVALS:
            print(f"[eval] bbn jac {len(X)} rows (next to the engine) {time.perf_counter() - t1:.0f}s", flush=True)
        return J

    def hess():
        t1 = time.perf_counter()
        K = np.full((len(X), 5, len(BBN.curv), BBN.n_in), np.nan)
        K[krows] = BBN.hessian_rows(X[krows])
        if TRACE_EVALS:
            print(f"[eval] bbn hessian rows ({', '.join(LINX_CURV)}) {int(krows.sum())} of {len(X)} rows (next to the "
                  f"engine) {time.perf_counter() - t1:.0f}s", flush=True)
        return K
    Kf = _LINX_KPOOL.submit(hess) if (curv and krows is not None and krows.any()) else None
    return ys, _LINX_POOL.submit(jac), Kf


def _bbn_jac(th_np, curv=False):
    """the LINX stage at the rows: values (B, 5), Jacobians (B, 5, n_in) and, with curv, a future of the Hessian rows
    (B, 5, n_curv, n_in) of LINX_CURV (else None). The rows' second-order program (~3.5x the Jacobian's cost) runs on
    the host CPU in a worker thread while the caller runs the engine's GPU stages, which need only y and J."""
    X = _bbn_X(th_np)
    n0 = BBN.n_fallback; t0 = time.perf_counter()
    try:
        spec = _LINX_SPEC_FUT[0].result() if _LINX_SPEC_FUT[0] is not None else {}   # done a value pass ago
    except Exception as ex:                    # a failed speculation only costs the recomputation below
        print(f"[bbn] speculative LINX rows failed ({ex!r}); computing them here", flush=True)
        spec = {}
    hit = np.array([X[k].tobytes() in spec for k in range(len(X))], bool)
    if hit.all():
        ys = np.stack([spec[X[k].tobytes()][0] for k in range(len(X))])
        Js = np.stack([spec[X[k].tobytes()][1] for k in range(len(X))])
    else:
        ys_m, Js_m = BBN.values_and_jac(X[~hit])
        ys = np.empty((len(X),) + ys_m.shape[1:]); Js = np.empty((len(X),) + Js_m.shape[1:])
        ys[~hit], Js[~hit] = ys_m, Js_m
        for k in np.flatnonzero(hit):
            ys[k], Js[k] = spec[X[k].tobytes()]
    if TRACE_EVALS:
        print(f"[eval] bbn jac {len(th_np)} rows ({int(hit.sum())} from the speculative worker) "
              f"{time.perf_counter() - t0:.0f}s, {BBN.n_fallback - n0} lanes recomputed without vmap", flush=True)

    def hess_rows():
        t1 = time.perf_counter()
        K = BBN.hessian_rows(X)
        if TRACE_EVALS:
            print(f"[eval] bbn hessian rows ({', '.join(LINX_CURV)}) {len(th_np)} rows {time.perf_counter() - t1:.0f}s",
                  flush=True)
        return K
    return ys, Js, (_LINX_POOL.submit(hess_rows) if curv else None)


_U_CAPTURE = [None]       # em_dm: "arm" -> the next _gn_block_linx call stores its first row's engine-space chi2 /
#                           gradient / Gauss-Newton matrix (in u = direct parameters, YHe, Neff, T_nu) and u itself


def _surrogate_start(BASE, FREE, XLO, XHI, X0, nit=10, ftol=0.05, patience=1):
    """em_dm: starting points for rows far from the centre in a LINX input (the 2D EM-WIMP grid: a light chi moves Neff
    by up to -1, and the linear-response start linearises LINX where Neff barely depends on the mass). The engine's
    chi2 is modelled as quadratic in ITS inputs u about the captured point (_U_CAPTURE: c + gu.s + s'Hu s / 2, s the
    scaled change of u), LINX and the BBN likelihood are exact, and each row's free parameters are fitted to that
    model by damped Gauss-Newton on the host CPU (LINX only: no engine call). Returns the fitted X (N, P').
    Stops after `patience` iterations in a row whose best gain is below ftol (the rows' defaults: the first one). The
    joint fit runs it to convergence (nit 200, ftol 1e-4, patience 3): along a chi mass that trades against Neff the
    gains are 0.01-0.1 per iteration for tens of iterations (SPA, 2026-12-10: 41 iterations, 9 min, 32 -> 13.7 MeV)."""
    cap = _U_CAPTURE[0]
    gu, Hu, U0 = cap["gu"], cap["Hu"], cap["U0"]
    N, Pp = X0.shape
    dirs = np.concatenate([SIGMA[U_DIRECT], np.ones(3)])
    upos = {i: k for k, i in enumerate(U_DIRECT)}
    col_of = dict(zip(BBN_IDX, BBN_COLS))
    nu_ = len(dirs)

    def model(X, jac):
        th = np.array([theta_of(BASE[b % N], FREE[b % N], X[b]) for b in range(len(X))])   # X: N rows, or k x N
        if jac:
            ys, Js = BBN.values_and_jac(_bbn_X(th))
        else:
            ys, Js = BBN.values(_bbn_X(th)), None
        sv = (np.concatenate([th[:, U_DIRECT], ys[:, :3]], axis=1) - U0) / dirs
        F = cap["c"] + sv @ gu + 0.5 * np.einsum("bu,uv,bv->b", sv, Hu, sv) + _bbn_chi2(th, ys)
        return th, ys, Js, sv, np.where(np.isfinite(F), F, np.inf)

    X = X0.copy()
    lam = np.full(N, 1e-2)
    t0 = time.perf_counter(); small = 0
    for it in range(nit):
        th, ys, Js, sv, F = model(X, True)
        M = np.zeros((N, nu_, Pp))
        for b in range(N):
            for j in range(Pp):
                i = int(FREE[b, j])
                if i in upos:
                    M[b, upos[i], j] = 1.0
                if i in col_of:
                    M[b, -3:, j] += Js[b, :3, col_of[i]] * SIGMA[i]
        g = np.einsum("bu,buj->bj", gu[None] + sv @ Hu, M)
        H = np.einsum("buj,uv,bvk->bjk", M, Hu, M)
        _, g, H = _bbn_like_gn(np.zeros(N), g, H, th, ys, Js, FREE)
        ladder = (1.0, 30.0, 1e3)
        cand = np.array([[X[b] + lm_step(g[b], H[b], X[b], XLO[b], XHI[b], lam[b] * f, 3.0)[0] for b in range(N)]
                         for f in ladder])                                  # (3, N, P')
        Fc = model(cand.reshape(-1, Pp), False)[4].reshape(len(ladder), N)
        k = np.argmin(Fc, axis=0)
        better = Fc[k, np.arange(N)] < F
        X = np.where(better[:, None], cand[k, np.arange(N)], X)
        lam = np.where(better, np.maximum(lam * np.array(ladder)[k] / 10.0, 1e-6), lam * 1e3)
        Fn = np.where(better, Fc[k, np.arange(N)], F)
        print(f"[warm-sur] it{it}: model chi2 min {Fn.min():.2f} median {np.median(Fn):.2f} max {Fn.max():.2f}; "
              f"{int(better.sum())}/{N} rows moved ({time.perf_counter() - t0:.0f}s)", flush=True)
        small = small + 1 if (not better.any() or np.max(F - Fn) < ftol) else 0
        if small >= patience:
            break
    return X


_LINX_UBASIS = True       # False: the per-parameter path for a LINX run (kept to check _gn_block_linx against it)


def _phys_to_derived_nobbn(t):
    """_phys_to_derived without the BBN stage (one function object: _derived_and_tangents caches its program by it)."""
    return _phys_to_derived(t)


_DT_JIT = {}


def _derived_and_tangents(fn, P, E):
    """em_dm (2026-12-20): fn's derived dicts at the rows P (B, n) and their tangents along the directions E[b, j]
    (B, m, n), as _engine_gn takes them: [B] dicts and [B][m] dicts of the inexact leaves. One jitted, vmapped call
    instead of B x m op-by-op jax.jvp calls (27 s per 32-row Planck block on jax 0.12.1, more while LINX's workers load
    the CPU; compiled ~0.01 s: bbn_tests/stack012/glue_probe.py). One program per (fn, B, m)."""
    f = _DT_JIT.get(fn)
    if f is None:
        tan = jax.vmap(jax.vmap(lambda p, e: jax.jvp(fn, (p,), (e,))[1], (None, 0)), (0, 0))
        f = _DT_JIT[fn] = jax.jit(lambda P, E: (jax.vmap(fn)(P), tan(P, E)))
    prim, tang = jax.tree.map(np.asarray, f(jnp.asarray(P), jnp.asarray(E)))
    B, m = E.shape[:2]
    full = [jax.tree.map(lambda x: x[b], prim) for b in range(B)]
    per = [[eqx.filter(jax.tree.map(lambda x: x[b, j], tang), eqx.is_inexact_array) for j in range(m)]
           for b in range(B)]
    return full, per


def _gn_block(BASE, FREE, X):
    """One staged AD call over a block of rows: (chi2 (B,), grad (B,P'), GN (B,P',P')). Direction j
    of row b is SIGMA[i] e_i, i = FREE[b, j] (so gradient and curvature are in scaled coords)."""
    if BBN is not None and _LINX_UBASIS:
        return _gn_block_linx(BASE, FREE, X)
    B, Pp = X.shape
    th_np = np.array([theta_of(BASE[b], FREE[b], X[b]) for b in range(B)])
    thetas = [jnp.asarray(t) for t in th_np]
    bbn = [None] * B
    if BBN is not None:                            # one batched LINX call (values + Jacobians) per block
        ys, Js, _ = _bbn_jac(th_np)
        bbn = [(ys[b], Js[b], th_np[b]) for b in range(B)]
    if BBN is None:                                # em_dm: one jitted, vmapped call (_derived_and_tangents)
        E = np.zeros((B, Pp, D))
        for b in range(B):
            E[b, np.arange(Pp), FREE[b]] = SIGMA[FREE[b]]
        full_ps, per = _derived_and_tangents(_phys_to_derived_nobbn, th_np, E)
    else:                                          # the per-parameter LINX check path (_LINX_UBASIS False)
        full_ps = [_phys_to_derived(t, bb) for t, bb in zip(thetas, bbn)]
        per = []                                       # [B][P'] filtered tangent dicts
        for b in range(B):
            dots = []
            for j in range(Pp):
                i = int(FREE[b, j])
                _, fd = jax.jvp(lambda t: _phys_to_derived(t, bbn[b]), (thetas[b],),
                                (jnp.zeros(D).at[i].set(SIG[i]),))
                dots.append(eqx.filter(fd, eqx.is_inexact_array))
            per.append(dots)
    c, g, H = _engine_gn(full_ps, per, _nu_of(th_np))
    if BBN is not None:
        c, g, H = _bbn_like_gn(c, g, H, th_np, ys, Js, FREE)
    return c, g, H


def _u_to_derived(u):
    """derived param dict of a LINX run from the engine's inputs u = (the U_DIRECT parameters, YHe, Neff,
    T_nu_massless), _to_float'd like _phys_to_derived."""
    p = dict(FIXED)
    for k, i in enumerate(U_DIRECT):
        if ORDER[i] == "ln10As":
            p["A_s"] = jnp.exp(u[k]) / 1e10
        else:
            p[ORDER[i]] = u[k]
    p["YHe"], p["Neff"], p["T_nu_massless"] = u[-3], u[-2], u[-1]
    return _bg_to_float(model.add_derived_parameters(p))


def _gn_block_linx(BASE, FREE, X):
    """_gn_block for a LINX run. The engine is differentiated along its own inputs u: the direct parameters U_DIRECT
    (direction SIGMA[i] e_i) and YHe, Neff, T_nu_massless (unit directions), len(U_DIRECT) + 3 directions per row
    whatever the row's free parameters (the BBN nuisances, Delta_Neff_init and log10_m_chi act only through the
    three). The rows' gradients and Gauss-Newton matrices follow by the chain rule through LINX's Jacobian,
    g = M^T g_u, H = M^T H_u M with M = du/dx in scaled coordinates (the high-ell nuisances' Schur complement is a
    congruence too). With LINX_CURV, LINX's second-order term sum_k (dchi2/dy_k) d2y_k/dx_a dx_b (a a curvature
    input, b any LINX input; y = YHe, Neff, T_nu through the engine and Y_p, D/H through the BBN likelihood) is
    added: Gauss-Newton drops it, and along a decoupling input (log10_m_chi: effect ~ eps, gradient and true
    curvature ~ eps, J^T J ~ eps^2) it is the leading curvature. It can make the matrix indefinite, so the matrix
    is then replaced by its absolute value (eigenvalues |lambda|): a descent step whose length along a direction of
    negative curvature is set by that curvature."""
    B, Pp = X.shape
    th_np = np.array([theta_of(BASE[b], FREE[b], X[b]) for b in range(B)])
    if BBN.chi and not LINX_SPECULATE:          # em_dm: LINX's derivatives run next to the engine (futures)
        krows = (np.array([any(int(i) in _CURV_IDX for i in FREE[b]) for b in range(B)], bool) if BBN.curv else None)
        ys, Js, Kf = _bbn_jac_deferred(th_np, bool(BBN.curv), krows)
    else:
        ys, Js, Kf = _bbn_jac(th_np, curv=bool(BBN.curv))
    nu_ = len(U_DIRECT) + 3
    U0 = np.concatenate([th_np[:, U_DIRECT], ys[:, :3]], axis=1)
    dirs = np.concatenate([SIGMA[U_DIRECT], np.ones(3)])
    # em_dm: push only the directions some free parameter moves (U_PUSH): without Delta_Neff_init in the order (lcdm)
    # Neff and T_nu_massless are constant, so their two directions are skipped (their rows of M are zero)
    E = np.zeros((len(U_PUSH), nu_)); E[np.arange(len(U_PUSH)), U_PUSH] = dirs[U_PUSH]
    full_ps, per = _derived_and_tangents(_u_to_derived, U0, np.broadcast_to(E, (B,) + E.shape))
    t_eng = time.perf_counter()
    c, gu_s, Hu_s = _engine_gn(full_ps, per, _nu_of(th_np))
    t_eng = time.perf_counter() - t_eng; t_wj = time.perf_counter()
    if isinstance(Js, concurrent.futures.Future):
        Js = Js.result()
    t_wj = time.perf_counter() - t_wj; t_wk = 0.0
    gu = np.zeros((B, nu_)); Hu = np.zeros((B, nu_, nu_))
    gu[:, U_PUSH] = gu_s
    Hu[:, np.array(U_PUSH)[:, None], np.array(U_PUSH)[None, :]] = Hu_s
    if _U_CAPTURE[0] == "arm":                 # em_dm: the engine's response at this point, for _surrogate_start
        _U_CAPTURE[0] = dict(c=float(c[0]), gu=gu[0].copy(), Hu=Hu[0].copy(), U0=U0[0].copy())
    upos = {i: k for k, i in enumerate(U_DIRECT)}
    col_of = dict(zip(BBN_IDX, BBN_COLS))
    M = np.zeros((B, nu_, Pp))
    for b in range(B):
        for j in range(Pp):
            i = int(FREE[b, j])
            if i in upos:
                M[b, upos[i], j] = 1.0
            if i in col_of:
                M[b, -3:, j] += Js[b, :3, col_of[i]] * SIGMA[i]
    skipped = [k for k in range(nu_) if k not in U_PUSH]
    assert not np.any(M[:, skipped, :]), "a skipped engine direction is moved by a free parameter"
    g = np.einsum("bu,buj->bj", gu, M)
    H = np.einsum("buj,buv,bvk->bjk", M, Hu, M)
    c, g, H = _bbn_like_gn(c, g, H, th_np, ys, Js, FREE)
    if Kf is not None:
        t_wk = time.perf_counter()
        Ks = Kf.result()
        t_wk = time.perf_counter() - t_wk
        w = np.zeros((B, 5))                       # dchi2/dy: the engine's (per unit y) and the BBN likelihood's
        w[:, :3] = gu[:, -3:]
        if BBN_LIKE is not None:
            w[:, 3] = 2.0 * (ys[:, 3] - BBN_LIKE["Yp"][0]) / BBN_LIKE["Yp"][1] ** 2
            w[:, 4] = 2.0 * (ys[:, 4] - BBN_LIKE["DH"][0]) / BBN_LIKE["DH"][1] ** 2
        for b in range(B):
            if not np.isfinite(Ks[b]).all():          # LINX's second-order program failed for this row
                continue
            Sx = np.zeros((BBN.n_in, BBN.n_in))
            for cc, a in enumerate(BBN.curv):
                row = w[b] @ Ks[b, :, cc, :]
                Sx[a, :] = row
                Sx[:, a] = row
            jj = [j for j in range(Pp) if int(FREE[b, j]) in col_of]
            cols = [col_of[int(FREE[b, j])] for j in jj]
            s = SIGMA[FREE[b, jj]]
            Hb = H[b]
            Hb[np.ix_(jj, jj)] += Sx[np.ix_(cols, cols)] * s[:, None] * s[None, :]
            ev, V = np.linalg.eigh(0.5 * (Hb + Hb.T))
            H[b] = (V * np.abs(ev)) @ V.T
    if TRACE_EVALS:                            # what the engine did, and how long it then stood waiting for LINX
        print(f"[time] gradient block {B} rows: engine {t_eng:.1f}s, then waited {t_wj:.1f}s for LINX's Jacobians, "
              f"{t_wk:.1f}s for its second-order rows", flush=True)
    return c, g, H


def grad_gn_rows(BASE, FREE, X):
    """(chi2 (N,), grad (N,P'), GN (N,P',P')) for every row, in bucketed blocks of <= AD_BCHUNK."""
    if TOY is not None:
        return _toy_gn(BASE, FREE, X)
    N, Pp = X.shape
    c = np.empty(N); G = np.empty((N, Pp)); H = np.empty((N, Pp, Pp))
    _trace("adgrad", BASE, FREE, X)
    for s, e, (b, f, x) in _padded(N, AD_BCHUNK, BASE, FREE, X):
        cb, gb, hb = _gn_block(b, f, x)
        c[s:e], G[s:e], H[s:e] = cb[:e - s], gb[:e - s], hb[:e - s]
    if TRACE_EVALS:
        print(f"[eval] adgrad END {time.strftime('%H:%M:%S')} |g|max " +
              " ".join(f"{v:.3g}" for v in np.abs(G).max(1)), flush=True)
    return c, G, H


# ======================================================================
# Levenberg-Marquardt over the row set (lockstep), inside the +-XBOX box
# ======================================================================
def _row_dec(G, H, X, XLO, XHI):
    """(N,) Newton decrement of every row (lm_tools.newton_decrement)."""
    return np.array([newton_decrement(G[b], H[b], X[b], XLO[b], XHI[b]) for b in range(len(X))])


def _envelope(pv, f):
    """(unique POI values, lowest chi2 at each): the profile of a row set with several starts per
    grid point."""
    u, inv = np.unique(np.asarray(pv, float), return_inverse=True)
    m = np.full(len(u), np.inf)
    np.minimum.at(m, inv, np.asarray(f, float))
    return u, m


def lm_rows(BASE, FREE, XLO, XHI, X0, POI_IDX=None, PV=None, maxit=MAXIT, gtol=None,
            log_prefix="", ckpt_path=None, resume_state=None, EXTRA=None, ceiling=None, F0=None):
    """Levenberg-Marquardt over a flat row set. BASE (N,D), FREE (N,P'), XLO/XHI/X0 (N,P'); POI_IDX/PV
    (N,) group the rows into profiles for the interval-stability stop (None: no early stop); several
    rows at one PV are starts of the same point and the profile takes their lowest chi2. EXTRA (N,)
    marks the multistart rows: with MS_WAIT the stop waits until none is active. Returns a dict of
    per-row arrays: X, F (values-path chi2), G, H (at X), gnorm (projected, exact AD), stalled, floor
    (stopped on the noise floor: a stall with Newton decrement < DTOL; not in stalled), lam, it, and stop
    (why the loop ended: "converged" | "sigtol" | "maxit"), dropped (ceiling (N,), the branch rows: stopped
    above the ceiling by more than BR_DROP Newton decrements, after BR_DROP_AFTER iterations). The full
    state is checkpointed every iteration (ckpt_path); resume_state restarts from such a checkpoint.
    gtol None = GTOL at call time. F0 (N,), optional: the rows' values-path chi2 at X0 when the caller has just
    computed them (a start choice), so the first value pass is not repeated."""
    gtol = GTOL if gtol is None else gtol
    N, Pp = X0.shape
    if resume_state is not None:
        S = {k: np.array(resume_state[k]) for k in ("X", "F", "G", "H", "lam", "nfail", "stalled", "floor")}
        it0 = int(resume_state["it"])
        print(f"  {log_prefix} RESUME from it{it0}: min={S['F'].min():.2f}", flush=True)
    else:
        X = np.array(X0, float)
        F = values_rows(BASE, FREE, X) if F0 is None else np.where(np.isfinite(F0), F0, 1e6).astype(float)
        _, G, H = grad_gn_rows(BASE, FREE, X)
        bad = ~(np.isfinite(G).all(1) & np.isfinite(H).all((1, 2)))
        if bad.any():
            print(f"  {log_prefix} non-finite gradient/curvature at the start of rows "
                  f"{np.where(bad)[0].tolist()} -> stalled", flush=True)
        S = dict(X=X, F=F, G=np.where(bad[:, None], 0.0, G), H=np.where(bad[:, None, None], 0.0, H),
                 lam=np.full(N, LM_LAMBDA0), nfail=np.zeros(N, int), stalled=bad, floor=np.zeros(N, bool))
        it0 = 0
    X, F, G, H, lam, nfail, stalled, floor = (S[k] for k in ("X", "F", "G", "H", "lam", "nfail", "stalled",
                                                            "floor"))
    gproj = proj_grad(G, X, XLO, XHI)
    dropped = np.zeros(N, bool)
    groups = {} if POI_IDX is None else {int(p): np.where(POI_IDX == p)[0] for p in np.unique(POI_IDX)}
    def _ends():
        out = {}
        for p, r in groups.items():
            pv, f = _envelope(PV[r], F[r])
            lo, _, hi, reg = poi_interval(pv, f, CL1, (BLO[p], BHI[p]))
            out[p] = (lo, hi, len(reg))
        return out
    hist = [_ends()]
    it = it0
    stop = "maxit"
    for it in range(it0, maxit):
        act = (np.abs(gproj).max(1) > gtol) & ~stalled & ~floor & ~dropped
        if not act.any():
            stop = "converged"
            break
        A = np.where(act)[0]
        cand = np.empty((LM_K, len(A), Pp)); pred = np.empty((LM_K, len(A)))
        for k in range(LM_K):
            for a, b in enumerate(A):
                d, pred[k, a] = lm_step(G[b], H[b], X[b], XLO[b], XHI[b], lam[b] * LM_LADDER[k], STEP_MAX)
                cand[k, a] = X[b] + d
        Fc = values_rows(np.tile(BASE[A], (LM_K, 1)), np.tile(FREE[A], (LM_K, 1)),
                         cand.reshape(-1, Pp)).reshape(LM_K, len(A))
        drop = F[A][None] - Fc
        ok = np.isfinite(Fc) & (drop > 0) & (drop >= LM_ETA * pred)
        kb = np.where(ok, Fc, np.inf).argmin(0)
        got = ok.any(0); ia = np.where(got)[0]
        moved, failed = A[got], A[~got]
        Xold, Fold = X[moved].copy(), F[moved].copy()
        X[moved] = cand[kb[ia], ia]; F[moved] = Fc[kb[ia], ia]
        lam[moved] = np.maximum(lam[moved] * LM_LADDER[kb[ia]], LM_LAMBDA_MIN)
        lam[failed] *= LM_LADDER[-1] * 10.0
        nfail[moved] = 0; nfail[failed] += 1
        if len(moved):
            _, Gm, Hm = grad_gn_rows(BASE[moved], FREE[moved], X[moved])
            fin = np.isfinite(Gm).all(1) & np.isfinite(Hm).all((1, 2))
            if not fin.all():                      # step back; treat as a failed step
                bb = moved[~fin]
                print(f"  {log_prefix} non-finite gradient at rows {bb.tolist()}: step undone", flush=True)
                X[bb], F[bb] = Xold[~fin], Fold[~fin]
                lam[bb] *= LM_LADDER[-1] * 10.0; nfail[bb] += 1
            G[moved[fin]], H[moved[fin]] = Gm[fin], Hm[fin]
        new = ((nfail >= STALL_MAX) | (lam > LM_LAMBDA_MAX)) & ~stalled & ~floor
        if new.any():                              # a stall with no gain left to find is on the noise floor
            nb = np.where(new)[0]
            low = _row_dec(G[nb], H[nb], X[nb], XLO[nb], XHI[nb]) < DTOL
            floor[nb[low]] = True; stalled[nb[~low]] = True
        gproj = proj_grad(G, X, XLO, XHI)
        if ceiling is not None and BR_DROP > 0 and it + 1 >= BR_DROP_AFTER:
            live = np.where((np.abs(gproj).max(1) > gtol) & ~stalled & ~floor & ~dropped)[0]
            if len(live):
                dec = _row_dec(G[live], H[live], X[live], XLO[live], XHI[live])
                dropped[live[F[live] - BR_DROP * dec > ceiling[live]]] = True
        if ceiling is not None and _BR_DUP[0] is not None:   # em_dm (PA_BR_DX): one minimum per grid point runs once
            grp, refX, refF = _BR_DUP[0]
            idx = np.arange(N)
            for b in np.where((np.abs(gproj).max(1) > gtol) & ~stalled & ~floor & ~dropped)[0]:
                o = np.where((grp == grp[b]) & ((F < F[b]) | ((F == F[b]) & (idx < b))))[0]
                g = int(grp[b])
                near = np.concatenate([X[o]] + ([refX[g][refF[g] <= F[b]]] if g in refX else []))
                if len(near) and (np.abs(near - X[b]).max(1) <= BR_DX).any():
                    dropped[b] = True
        if log_prefix:
            print(f"  {log_prefix} it{it}: min={F.min():.2f} ||g||max(active)="
                  f"{np.abs(gproj[act]).max():.2e} active={len(A)} moved={len(moved)} "
                  f"stalled={int(stalled.sum())} floor={int(floor.sum())} lam_med={np.median(lam[A]):.1e} "
                  + (f"dropped={int(dropped.sum())} " if ceiling is not None else "")
                  + f"({time.strftime('%H:%M:%S')})", flush=True)
        if ckpt_path:
            tmp = ckpt_path + ".tmp.npz"
            np.savez(tmp, BASE=BASE, FREE=FREE, X0=X0, X=X, F=F, G=G, H=H, lam=lam, nfail=nfail,
                     stalled=stalled, floor=floor, it=it + 1, gtol=gtol, run_sig=_run_signature())
            os.replace(tmp, ckpt_path)
        # ---- interval-stability early stop: every POI's 68% interval ends moved by < SIGTOL*grid_sig
        # over the window. A POI with active rows that took no step stalled rather than converged:
        # restart its window. Ends that stay NaN (off-grid) do not block. ----
        if not groups:
            continue
        stuck = [ORDER[p] for p, r in groups.items()
                 if act[r].any() and not np.isin(r, moved).any()]
        if stuck:
            print(f"  {log_prefix} no accepted step for {stuck} at it{it}; window restarted", flush=True)
            hist = [_ends()]
        else:
            hist.append(_ends())
        if SIGTOL > 0 and len(hist) > SIGTOL_PATIENCE:
            prev, cur = hist[-1 - SIGTOL_PATIENCE], hist[-1]
            worst, ready, nfin = 0.0, True, 0
            for p in groups:
                if prev[p][2] != cur[p][2]:                # the number of regions changed
                    ready = False
                for a, b in zip(prev[p][:2], cur[p][:2]):
                    if np.isfinite(a) and np.isfinite(b):
                        worst = max(worst, abs(b - a) / GRID_SIG[p]); nfin += 1
                    elif np.isfinite(a) != np.isfinite(b):
                        ready = False
            if ready and nfin and worst < SIGTOL:
                nx = 0 if EXTRA is None or not MS_WAIT else \
                    int(((np.abs(gproj).max(1) > gtol) & ~stalled & ~floor & ~dropped & EXTRA).sum())
                if nx:
                    print(f"  {log_prefix} intervals stable (worst move {worst:.2e} grid_sig) but "
                          f"{nx} extra starts still active -> continuing", flush=True)
                else:
                    print(f"  {log_prefix} intervals stable: worst move {worst:.2e} grid_sig < SIGTOL "
                          f"{SIGTOL:.0e} over {SIGTOL_PATIENCE} iters -> stop at it{it}", flush=True)
                    stop = "sigtol"
                    break
    nact = int(((np.abs(gproj).max(1) > gtol) & ~stalled & ~floor & ~dropped).sum())
    if stop == "maxit" and nact == 0:                 # the last iteration finished the rows
        stop = "converged"
    if log_prefix:
        why = {"converged": "no active row (each one converged, stalled, on the noise floor, held by the box or dropped)",
               "sigtol": f"68% intervals stable (PA_SIGTOL {SIGTOL:.0e}) with {nact} rows active",
               "maxit": f"MAXIT {maxit} reached with {nact} rows active"}[stop]
        print(f"  {log_prefix} stop at it{it}: {why}", flush=True)
    return dict(X=X, F=F, G=G, H=H, gnorm=np.abs(gproj).max(1), stalled=stalled, floor=floor, lam=lam, it=it,
                stop=stop, dropped=dropped)


# ======================================================================
# joint fit (MLE pre-pass) and the warm point
# ======================================================================
def _fisher_grid_sigma(H):
    """Per-parameter profile 1sigma from the joint scaled Gauss-Newton matrix H (= d2chi2/dxs2):
    cov = 2 H^-1, physical sigma_i = sqrt(2 (H^-1)_ii) SIGMA_i, clamped to [1/MLE_SIG_CLIP,
    MLE_SIG_CLIP] x SIGMA."""
    ev, V = np.linalg.eigh(0.5 * (H + H.T))
    Hinv = (V * (1.0 / np.maximum(ev, 1e-6))) @ V.T
    sig_scaled = np.sqrt(np.maximum(2.0 * np.diag(Hinv), 1e-12))
    return SIGMA * np.clip(sig_scaled, 1.0 / MLE_SIG_CLIP, MLE_SIG_CLIP)


def joint_fit(theta_start, maxit):
    """All D parameters free from theta_start: (theta, chi2, scaled GN matrix (D,D)) at the result.
    maxit=0 just evaluates the curvature at theta_start."""
    BASE = np.array(CENTER)[None]; FREE = np.arange(D)[None]
    xlo, xhi = scaled_box(FREE[0])
    X0 = np.clip((np.asarray(theta_start, float) - CENTER) / SIGMA, xlo, xhi)[None]
    if maxit == 0:
        c, _, H = grad_gn_rows(BASE, FREE, X0)
        return theta_of(BASE[0], FREE[0], X0[0]), float(c[0]), H[0]
    # em_dm, chi runs, PA_MLE_SURROGATE=1: start the fit at the LINX-exact surrogate's fit (_surrogate_start, as the
    # profile rows do) when the true chi2 is lower there. For a best fit away from the start in a LINX-nonlinear
    # direction (EM-WIMP on SPA: a finite chi mass; LM alone took 13 iterations for 0.6 in chi2, 2026-12-10). One
    # gradient at the start captures the engine's response; the surrogate fit is host CPU only.
    F0 = None
    if MLE_SURROGATE and BBN is not None and BBN.chi and _LINX_UBASIS:
        try:
            _U_CAPTURE[0] = "arm"
            c0, _, _ = grad_gn_rows(BASE, FREE, X0)
            if isinstance(_U_CAPTURE[0], dict):
                Xs = np.clip(_surrogate_start(BASE, FREE, xlo[None], xhi[None], X0, nit=200, ftol=1e-4, patience=3),
                             xlo, xhi)
                fs = values_rows(BASE, FREE, Xs)
                use = bool(np.isfinite(fs[0]) and fs[0] < c0[0])
                print(f"[mle-sur] chi2 at the start {c0[0]:.3f}, at the surrogate's fit {fs[0]:.3f}: "
                      f"{'taken as the start' if use else 'not taken'}", flush=True)
                if use:
                    X0, F0 = Xs, fs
        except Exception as ex:                        # a start heuristic must not stop the run
            print(f"[mle-sur] failed ({ex!r}); starting at the centre", flush=True)
        _U_CAPTURE[0] = None
    S = lm_rows(BASE, FREE, xlo[None], xhi[None], X0, maxit=maxit, log_prefix="[mle]", F0=F0)
    return theta_of(BASE[0], FREE[0], S["X"][0]), float(S["F"][0]), S["H"][0]


# em_dm: compile-time accounting from JAX's monitoring events (cold vs warm persistent cache). backend_compile_duration
# covers every XLA compile request, a persistent-cache retrieval included; cache_retrieval_time_sec is the retrieval
# part. Summed over all threads of this process (the LINX worker compiles too).
_COMPILE = {"backend_s": 0.0, "requests": 0, "retrieval_s": 0.0, "hits": 0, "misses": 0, "trace_s": 0.0,
            "lower_s": 0.0}
_COMPILE_LOCK = threading.Lock()


COMPILE_LOG_S = float(os.environ.get("PA_COMPILE_LOG_S", "20"))   # log every compile / trace at least this long


def _on_duration(event, duration, **kw):
    key = {"/jax/core/compile/backend_compile_duration": "backend_s",
           "/jax/compilation_cache/cache_retrieval_time_sec": "retrieval_s",
           "/jax/core/compile/jaxpr_trace_duration": "trace_s",
           "/jax/core/compile/jaxpr_to_mlir_module_duration": "lower_s"}.get(event)
    if key in ("backend_s", "trace_s") and duration >= COMPILE_LOG_S:
        print(f"[compile] {'XLA' if key == 'backend_s' else 'trace'} {kw.get('fun_name', '?')} {duration:.0f}s "
              f"({time.strftime('%H:%M:%S')})", flush=True)
    if key is not None:
        with _COMPILE_LOCK:
            _COMPILE[key] += float(duration)
            if key == "backend_s":
                _COMPILE["requests"] += 1


def _on_event(event, **kw):
    key = {"/jax/compilation_cache/cache_hits": "hits", "/jax/compilation_cache/cache_misses": "misses"}.get(event)
    if key is not None:
        with _COMPILE_LOCK:
            _COMPILE[key] += 1


_jax_monitoring.register_event_duration_secs_listener(_on_duration)
_jax_monitoring.register_event_listener(_on_event)


def _compile_summary():
    with _COMPILE_LOCK:
        c = dict(_COMPILE)
    return (f"[compile] {c['requests']} XLA compile requests {c['backend_s']:.0f}s (persistent-cache hits {c['hits']}, "
            f"retrieval {c['retrieval_s']:.0f}s; misses {c['misses']}, so compiling ~{c['backend_s'] - c['retrieval_s']:.0f}s); "
            f"tracing {c['trace_s']:.0f}s, lowering {c['lower_s']:.0f}s; cache {os.environ.get('JAX_COMPILATION_CACHE_DIR', '-')}")


def rss_gb():
    try:
        with open("/proc/self/status") as fh:
            for ln in fh:
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) / 1e6
    except Exception:
        pass
    return float('nan')


# ======================================================================
# lockstep driver across ALL POIs: base + multistart rows, flags, branches, envelope
# ======================================================================
KINDS = ("warm", "spread", "branch")      # row kinds, T["KIND"] = index into this


def _grid_for(poi):
    """NPTS points over GRID_CEN +- NSIG*GRID_SIG, inside the POI's physical bounds: a span that crosses a
    bound is shifted to start on it, keeping its width (the points past the bound go where a one-sided
    limit needs them), then clipped if the bounds are narrower than the span."""
    i = ORDER.index(poi)
    if poi in (CFG.get("grid") or {}):                 # em_dm: config grid = {poi: (lo, hi)}: a fixed span, for a POI
        lo, hi = map(float, CFG["grid"][poi])          # whose Fisher width means nothing (log10_m_chi: flat above)
        return np.linspace(lo, hi, NPTS)
    lo, hi = GRID_CEN[i] - NSIG * GRID_SIG[i], GRID_CEN[i] + NSIG * GRID_SIG[i]
    if lo < BLO[i]:
        lo, hi = BLO[i], hi + (BLO[i] - lo)
    if hi > BHI[i]:
        lo, hi = lo - (hi - BHI[i]), BHI[i]
    return np.linspace(max(lo, BLO[i]), min(hi, BHI[i]), NPTS)


def _ckpt_path(outdir, what):
    return os.path.join(outdir, f"profile_prod_ad_{what}{TAG}{'_r%d' % RANK if POI_SLICE else ''}.npz")


def _stage_rank(stage):
    """lm -> 0, branch -> 1 (the order of the phases)."""
    return 1 if stage.startswith("branch") else 0


def _run_signature():
    """What makes two runs the same run: the config file's bytes and the knobs that set the chi2 surface,
    the grids and the convergence test (not the code version). Stored in every npz and checkpoint;
    resuming or skipping a finished POI requires a match, so a changed setup under an old PA_TAG stops
    instead of silently skipping or mixing."""
    import hashlib
    h = hashlib.sha1(open(CONFIG_ABS, "rb").read())
    knobs = dict(COMBO=COMBO, ENGINE=sorted((ENGINE or {}).items()) if TOY is None else None, RTOL=RTOL, NPTS=NPTS,
                 NSIG=NSIG, XBOX=XBOX, GTOL=GTOL, DTOL=DTOL, MS_K=MS_K, MS_NPTS=MS_NPTS, MS_SPREAD=MS_SPREAD,
                 PROF_MAXIT=PROF_MAXIT, LNA_GRID=LNA_GRID, BBN_LIKE=BBN_LIKE,
                 MLE=(MLE_PREPASS, MLE_MAXITER, MLE_SIG_CLIP) if MLE_PREPASS else None)
    if MOCK is not None:
        knobs["MOCK"] = sorted(MOCK.items(), key=str)
    if POI2D:
        knobs["NPTS2D"] = NPTS2D
        if GRID2D_ENV:
            knobs["GRID2D"] = GRID2D_ENV
    h.update(repr(sorted(knobs.items())).encode())
    return h.hexdigest()[:16]


def _same_run(st):
    """does a loaded npz / checkpoint carry this run's signature?"""
    return "run_sig" in st.files and str(st["run_sig"]) == _run_signature()


def _save_table(path, T, stage):
    """checkpoint the row table after a phase."""
    tmp = path + ".tmp.npz"
    np.savez(tmp, stage=stage, gtol=GTOL, run_sig=_run_signature(), **T)
    os.replace(tmp, path)


def _load_table(path, BASE, FREE):
    """(row table, stage) from a checkpoint whose base rows (the first len(BASE)) match this run's,
    else (None, None)."""
    if not (RESUME and os.path.exists(path)):
        return None, None
    try:
        st = np.load(path)
        n = len(BASE)
        if (st["BASE"].shape[0] >= n and np.allclose(st["BASE"][:n], BASE)
                and np.array_equal(st["FREE"][:n], FREE) and _same_run(st)):
            T = {k: st[k] for k in st.files if k not in ("stage", "gtol", "run_sig")}
            print(f"[resume] row table after stage {st['stage']} matches; continuing ({path})", flush=True)
            return T, str(st["stage"])
        print("[resume] row table from a different grid or setup (run_sig) -> fresh start", flush=True)
    except Exception as ex:
        print(f"[resume] could not load the row table ({ex}) -> fresh start", flush=True)
    return None, None


def _append(T, **rows):
    for k, v in rows.items():
        T[k] = np.concatenate([T[k], np.asarray(v, dtype=T[k].dtype)])


def _row_conv(T):
    """(converged, at_box) per row: converged = ||g||_AD < GTOL (projected) or stopped on the noise floor,
    not stalled and not held by the box. at_box = held by the box rather than the likelihood: a free dim on
    a box face (config 'box' / +-XBOX; a physical bound is a real limit and never counts) with chi2 still
    falling outward by more than GTOL per scaled sigma. On a face where chi2 is flat outward (a direction
    the data leave open) the row is converged."""
    plo, phi = phys_box(T["FREE"])
    X, G = T["X"], T["G"]
    on_lo = (X <= T["XLO"] + 1e-9) & (T["XLO"] > plo)
    on_hi = (X >= T["XHI"] - 1e-9) & (T["XHI"] < phi)
    at_box = (on_lo & (G > GTOL)).any(1) | (on_hi & (-G > GTOL)).any(1)
    return ((T["gnorm"] < GTOL) | T["floor"]) & ~at_box & ~T["stalled"], at_box


_BARRIER = {}             # (row i, row j), i < j, of the row table -> chi2 rise along their segment (_barriers)
BAR_T = (0.25, 0.5, 0.75)


def _barriers(T, pois_idx):
    """For every pair of distinct converged points at one grid point (cluster representatives > MS_DX apart), the
    rise of chi2 along the straight segment between them above the higher end, from values at BAR_T (one batched
    value call for the pairs not yet in _BARRIER). It tells a flat valley (no rise: one minimum, whatever the
    distance; _v1emwimp's starts along a heavy m_chi) from minima a barrier separates. Returns barrier(i, j)."""
    conv, _ = _row_conv(T)
    need = set()
    for p in pois_idx:
        for j in range(NPTS):
            r = np.where((T["POI"] == p) & (T["J"] == j) & conv)[0]
            if len(r) > 1:
                _, reps = cluster_points(T["X"][r], T["F"][r], MS_DX)
                need |= {(int(min(r[a], r[b])), int(max(r[a], r[b]))) for k, a in enumerate(reps) for b in reps[k + 1:]}
    need = sorted(need - set(_BARRIER))
    if need:
        X = np.array([(1 - t) * T["X"][i] + t * T["X"][k] for i, k in need for t in BAR_T])
        rr = np.repeat([i for i, _ in need], len(BAR_T))
        f = values_rows(T["BASE"][rr], T["FREE"][rr], X).reshape(len(need), len(BAR_T))
        for (i, k), fk in zip(need, f):
            _BARRIER[(i, k)] = float(fk.max() - max(T["F"][i], T["F"][k]))
        nb = sum(_BARRIER[q] > MS_DCHI2 for q in need)
        print(f"[flags] barrier test on {len(need)} pairs of distinct converged points: {nb} with a rise > "
              f"MS_DCHI2 {MS_DCHI2} between them", flush=True)
    return lambda i, k: _BARRIER[(min(i, k), max(i, k))]


def _cap_spread(BASE, FREE, X0, Xe, f0=None):
    """Spread starts Xe whose chi2 lies more than MS_START_DCHI2 above their row's start X0 (chi2 f0; computed if
    None) are pulled back toward it, halving the displacement up to 8 times (values only). Gauss-Newton's quadratic
    puts a start MS_SPREAD^2 above; along a direction where it underestimates the curvature by orders of magnitude
    the start otherwise lands on the box face far up the likelihood (_v1emwimp: m_chi 1.8 MeV, chi2 +1700). Returns
    the starts and their values-path chi2."""
    f0 = values_rows(BASE, FREE, X0) if f0 is None else f0
    X = Xe.copy(); f = values_rows(BASE, FREE, X); t = np.ones(len(X))
    for _ in range(8):
        bad = np.where(f - f0 > MS_START_DCHI2)[0]
        if not len(bad):
            break
        t[bad] *= 0.5
        X[bad] = X0[bad] + t[bad, None] * (Xe[bad] - X0[bad])
        f[bad] = values_rows(BASE[bad], FREE[bad], X[bad])
    if (t < 1).any():
        print(f"[multistart] {int((t < 1).sum())} of {len(X)} spread starts more than {MS_START_DCHI2:g} above their "
              f"row's start pulled back toward it (to {t.min():.3g} of the spread at most); now at most "
              f"{np.max(f - f0):.1f} above", flush=True)
    return X, f


def _flags(T, pois_idx, barrier=None):
    """{(poi index, j): (flag, reason, reps, rows)} over the grid points: lm_tools.flag_point on the
    point's rows, with the barrier test (_barriers); reps = row indices of its distinct converged minima,
    lowest chi2 first."""
    conv, _ = _row_conv(T)
    barrier = barrier or _barriers(T, pois_idx)
    out = {}
    for p in pois_idx:
        for j in range(NPTS):
            r = np.where((T["POI"] == p) & (T["J"] == j))[0]
            f, why, reps = flag_point(T["X"][r], T["F"][r], conv[r], T["stalled"][r], MS_DX, MS_DCHI2,
                                      barrier=lambda a, b: barrier(int(r[a]), int(r[b])))
            out[(p, j)] = (f, why, [int(r[i]) for i in reps], r)
    return out


def profile_lockstep(pois, outdir):
    """Build the row set (every POI x grid point, plus MS_K spread starts at MS_NPTS points per POI),
    warm-start, run LM in lockstep, then flags -> branches, and write one npz/png per POI from the
    lower envelope over every row. Each phase checkpoints the row table (resumable)."""
    global GRID_CEN, GRID_SIG
    _BARRIER.clear()                                   # keyed by this row table's indices
    theta_warm = CENTER.copy(); Hwarm = [None]
    if MLE_PREPASS:
        # em_dm: the joint fit is checkpointed (per rank, with the run signature), so a resubmitted job reuses it: the
        # grids it places must not move between submissions, or the row table no longer matches and restarts.
        mpath = _ckpt_path(outdir, "MLE")
        st = None
        if RESUME and os.path.exists(mpath):
            try:
                st = np.load(mpath)
                st = st if _same_run(st) else None
            except Exception:
                st = None
        if st is not None:
            theta_warm, chi2_mle, Hw = np.array(st["theta"]), float(st["chi2"]), np.array(st["H"])
            print(f"[mle] resume: the joint fit from {mpath}", flush=True)
        else:
            theta_warm, chi2_mle, Hw = joint_fit(CENTER, MLE_MAXITER)
            np.savez(mpath, theta=theta_warm, chi2=chi2_mle, H=Hw, run_sig=_run_signature())
        Hwarm[0] = Hw
        GRID_CEN = theta_warm.copy(); GRID_SIG = _fisher_grid_sigma(Hw)
        print("[mle] recentered grids on the joint fit (chi2_min=%.3f):" % chi2_mle, flush=True)
        for i, nm in enumerate(ORDER):
            print(f"[mle]   {nm:>10}: cen {CENTER[i]:.5g} -> {GRID_CEN[i]:.5g}; grid-sig "
                  f"{GRID_SIG[i]:.3g}", flush=True)

    def _hwarm():
        if Hwarm[0] is None:
            _, _, Hwarm[0] = joint_fit(theta_warm, 0)
        return Hwarm[0]

    # ---- the base rows: one per (POI, grid point) ----
    pois_idx = [ORDER.index(p) for p in pois]
    rows_poi, rows_j, rows_pv, grid_of = [], [], [], {}
    for i in pois_idx:
        grid = _grid_for(ORDER[i]); grid_of[i] = grid
        rows_poi += [i] * NPTS; rows_j += list(range(NPTS)); rows_pv += list(grid)
    POI_IDX = np.array(rows_poi, int); J = np.array(rows_j, int); PV = np.array(rows_pv, float); N = len(PV)
    FREE = np.array([nuis_idx_of(i) for i in POI_IDX], int)
    BASE = np.tile(CENTER, (N, 1)); BASE[np.arange(N), POI_IDX] = PV
    XLO, XHI = map(np.array, zip(*[scaled_box(f) for f in FREE]))
    xw = (theta_warm - CENTER) / SIGMA
    print(f"[lockstep] N={N} base rows ({len(pois)} POIs x {NPTS}) P={P} D={D} shard={DO_SHARD} "
          f"warm={'joint fit' if MLE_PREPASS else 'config centre'}", flush=True)
    t0 = time.perf_counter()
    tpath = _ckpt_path(outdir, "TABLE")
    T, stage = _load_table(tpath, BASE, FREE)

    def _done_line(what):
        conv, at_box = _row_conv(T)
        print(f"[lockstep] {what} {time.perf_counter() - t0:.0f}s RSS={rss_gb():.1f}GB; rows "
              f"{len(T['PV'])} (" + ", ".join(f"{k} {int((T['KIND'] == i).sum())}" for i, k in enumerate(KINDS))
              + f"); converged {int(conv.sum())} (||g||_AD<{GTOL:.1e}, or a stall with 0.5g'H^-1g<{DTOL:.0e}: "
              f"{int((conv & T['floor']).sum())}); stalled {int(T['stalled'].sum())}; "
              f"held by the box {int(at_box.sum())}; max||g||_AD={T['gnorm'].max():.2e}; "
              f"lockstep stop: {str(T.get('lock_stop', '?'))}", flush=True)
        print(_compile_summary(), flush=True)

    # ================= phase 1: lockstep LM over the base + spread rows =================
    if T is None:
        # the multistart rows copy their base row's structure; the spread itself needs X0 (below)
        KIND = np.zeros(N, int); START = np.zeros(N, int); ext = np.zeros(0, int); rep = np.zeros(0, int)
        if MS_K > 0:
            jsel = sorted(set(np.round(np.linspace(0, NPTS - 1, min(MS_NPTS, NPTS))).astype(int).tolist()))
            ext = np.array([b for b in range(N) if J[b] in jsel], int)
            rep = np.repeat(ext, MS_K)
            KIND = np.concatenate([KIND, np.ones(len(rep), int)])
            START = np.concatenate([START, np.tile(np.arange(1, MS_K + 1), len(ext))])
        BASE_f, FREE_f, XLO_f, XHI_f, POI_f, J_f, PV_f = (np.concatenate([a, a[rep]]) for a in
                                                         (BASE, FREE, XLO, XHI, POI_IDX, J, PV))
        Nf = len(PV_f)
        ckpt = _ckpt_path(outdir, "STATE")
        resume_state = None
        if RESUME and os.path.exists(ckpt):
            try:
                st = np.load(ckpt)
                if (st["BASE"].shape == BASE_f.shape and np.allclose(st["BASE"], BASE_f)
                        and np.array_equal(st["FREE"], FREE_f) and _same_run(st)):
                    resume_state = {k: st[k] for k in st.files}
                    print(f"[resume] LM checkpoint @ it{int(st['it'])} matches; continuing ({ckpt})", flush=True)
                else:
                    print("[resume] LM checkpoint from a different grid or setup (run_sig) -> fresh start", flush=True)
            except Exception as ex:
                print(f"[resume] could not load the LM checkpoint ({ex}) -> fresh start", flush=True)
        F0_f = None                                    # em_dm: the start choice's values of X0_f (lm_rows F0)
        if resume_state is not None:
            X0_f = np.array(resume_state["X0"], float)
        else:
            X0 = np.clip(xw[FREE], XLO, XHI)
            # ---- linear-response warm start: each row starts at the Gaussian conditional optimum of
            # the warm point's Gauss-Newton matrix (rows far along a degeneracy need not walk there at
            # STEP_MAX per iteration); one batched value call scores both starts, each row keeps the
            # lower chi2. ----
            if WARM_LR:
                Hw = _hwarm(); Xlr = X0.copy()
                for b in range(N):
                    i, f = POI_IDX[b], FREE[b]
                    dpoi = (PV[b] - theta_warm[i]) / SIGMA[i]
                    Xlr[b] = np.clip(xw[f] - np.linalg.lstsq(Hw[np.ix_(f, f)], Hw[f, i] * dpoi,
                                                             rcond=None)[0], XLO[b], XHI[b])
                cands = [X0, Xlr]
                # em_dm, chi runs only: third candidate = exact LINX + quadratic engine model (_surrogate_start); the
                # light-mass rows of the log10_m_chi profile are far outside the linear response of LINX
                if (BBN is not None and BBN.chi and _LINX_UBASIS
                        and os.environ.get("PA_WARM_SURROGATE", "1") != "0"):
                    try:
                        _U_CAPTURE[0] = "arm"
                        joint_fit(theta_warm, 0)               # one gradient at the warm point: the engine's response
                        if isinstance(_U_CAPTURE[0], dict):
                            cands.append(np.clip(_surrogate_start(BASE, FREE, XLO, XHI, Xlr), XLO, XHI))
                    except Exception as ex:                    # a start heuristic must not stop the run
                        print(f"[warm-sur] failed ({ex!r}); keeping the centre / linear-response starts", flush=True)
                    _U_CAPTURE[0] = None
                fk = values_rows(np.tile(BASE, (len(cands), 1)), np.tile(FREE, (len(cands), 1)),
                                 np.concatenate(cands)).reshape(len(cands), N)
                fk = np.where(np.isfinite(fk), fk, np.inf)
                pick = np.argmin(fk, axis=0)
                X0 = np.stack(cands)[pick, np.arange(N)]
                print(f"[warm-lr] linear-response start kept for {int((pick == 1).sum())}/{N} rows"
                      + (f", LINX-exact surrogate for {int((pick == 2).sum())}" if len(cands) > 2 else "")
                      + f"; chi2 median {np.median(fk[0]):.1f} -> {np.median(fk[pick, np.arange(N)]):.1f}, max "
                      f"{fk[0][np.isfinite(fk[0])].max():.1f} -> {fk[pick, np.arange(N)].max():.1f}", flush=True)
                F0_f = fk[pick, np.arange(N)]
            # ---- multistart: MS_K spread starts around each selected row's start, +-MS_SPREAD profile
            # sigmas along the softest eigen-directions of the warm GN matrix on the row's free dims, pulled
            # back where their chi2 says the quadratic was wrong (_cap_spread) ----
            X0_f = X0
            if len(ext):
                Hw = _hwarm()
                Xe = np.concatenate([spread_starts(X0[b], Hw[np.ix_(FREE[b], FREE[b])], XLO[b], XHI[b],
                                                   MS_K, MS_SPREAD) for b in ext])
                Xe, fe = _cap_spread(BASE[rep], FREE[rep], X0[rep], Xe,
                                     fk.min(axis=0)[rep] if WARM_LR else None)   # fk: (candidates, N) since the surrogate start
                X0_f = np.concatenate([X0, Xe])
                F0_f = None if F0_f is None else np.concatenate([F0_f, fe])
                print(f"[multistart] {len(rep)} spread starts: {MS_K} per row at {len(jsel)} grid points per "
                      f"POI (indices {jsel}), +-{MS_SPREAD} profile sigma along the softest warm GN "
                      f"directions; max|dx| {np.abs(Xe - X0[rep]).max(1).mean():.2f} scaled sigma (mean)",
                      flush=True)
        S = lm_rows(BASE_f, FREE_f, XLO_f, XHI_f, X0_f, POI_IDX=POI_f, PV=PV_f, EXTRA=(KIND == 1),
                    log_prefix="[lock]", ckpt_path=ckpt, resume_state=resume_state, F0=F0_f)
        T = dict(BASE=BASE_f, FREE=FREE_f, XLO=XLO_f, XHI=XHI_f, POI=POI_f, J=J_f, PV=PV_f, KIND=KIND,
                 START=START, X0=X0_f, X=S["X"], F=S["F"], G=S["G"], H=S["H"],
                 gnorm=S["gnorm"], stalled=S["stalled"], floor=S["floor"],
                 lock_stop=np.array(S["stop"]))          # why the lockstep LM ended (not per row)
        stage = "lm"
        _save_table(tpath, T, stage)
        try:
            os.remove(ckpt)
        except Exception:
            pass
        _done_line("LM done")

    # ================= flags -> branches =================
    basin_jumps = {}           # em_dm: POI index -> the warm rows' basin changes between grid points (** BASIN CHANGE)
    if _stage_rank(stage) < 1:
        flags = _flags(T, pois_idx)
        nflag = sum(v[0] for v in flags.values())
        print(f"[flags] {nflag} flagged grid points of {len(flags)}", flush=True)
        for (p, j), (f, why, reps, r) in flags.items():
            if f:
                print(f"  [{ORDER[p]}@{grid_of[p][j]:.5g}] {why}; known minima: "
                      + (", ".join(f"chi2={T['F'][i]:.3f}" for i in reps) or "none"), flush=True)
        # ---- branches: at each grid point every distinct minimum (lm_tools.distinct_minima with the barrier
        # test) other than the warm start's that is lower than it by more than MS_DCHI2 or separated from it by a
        # barrier (a higher point with no barrier lies on the warm minimum's slope or plateau: nothing to follow),
        # clustered across the POI's grid points by MS_DX so each branch is seeded once, at most MS_BRANCH_MAX per
        # POI (lowest chi2 first); each seed is an ordinary LM run from its point at every grid point of its POI ----
        conv, _ = _row_conv(T)
        barrier = _barriers(T, pois_idx)               # cached by _flags above
        seeds = []
        for p in pois_idx:
            cand = []
            for j in range(NPTS):
                r = np.where((T["POI"] == p) & (T["J"] == j))[0]
                c = r[conv[r]]
                if not len(c):
                    continue
                labels, reps = distinct_minima(T["X"][c], T["F"][c], MS_DX, MS_DCHI2,
                                               lambda a, b: barrier(int(c[a]), int(c[b])))
                w = np.where(T["KIND"][c] == 0)[0]
                wg = labels[w[0]] if len(w) else None          # the warm start's minimum (None: not converged)
                for g, k in enumerate(reps):
                    i = int(c[k])
                    if g == wg:
                        continue
                    iw = None if wg is None else int(c[reps[wg]])
                    if iw is None or T["F"][i] < T["F"][iw] - MS_DCHI2 or barrier(i, iw) > MS_DCHI2:
                        cand.append(i)
            if cand:
                cand = np.array(cand, int)
                _, reps = cluster_points(T["X"][cand], T["F"][cand], MS_DX)
                seeds += [(p, int(cand[i])) for i in reps[:MS_BRANCH_MAX]]
            # em_dm (2026-12-15): the warm rows' own minimum is excluded above, on the assumption that the warm rows
            # cover their basin at every grid point. Where they change basin between neighbouring grid points (the
            # Planck emwimp_neff_1d omega_b profile: light chi at j <= 8, heavy at j = 9-10, where the light minimum
            # was lower and never found), each side's basin is missing on the other side: seed both. A change = the
            # step from j to j+1 misses the warm track's straight-line extrapolation from BOTH sides (from j-1, j and
            # from j+2, j+1; one side at the grid ends) by more than BR_JUMP of chi2 in either row's quadratic model
            # (0.5 r^T H r). The nuisances' steady drift with the POI is not a change (a plain step costs 1-9 on the
            # 2026-12-11 SPA tables, the extrapolation misses <= 0.002 there), nor is drift along a flat direction (a
            # decoupled chi mass: H ~ 0). bbn_tests/br_jump_realdata2.py, checks/check_branch_warm_switch.py.
            # The test runs always; only PA_BR_JUMP > 0 seeds from it (otherwise ** BASIN CHANGE is reported).
            wrows = []
            for j in range(NPTS):
                w = np.where((T["POI"] == p) & (T["J"] == j) & (T["KIND"] == 0))[0]
                wrows.append(int(w[0]) if len(w) and conv[w[0]] else None)
            wcand, jumps = [], []
            X_, H_ = T["X"], T["H"]
            for j in range(NPTS - 1):
                a, b = wrows[j], wrows[j + 1]
                if a is None or b is None:
                    continue
                miss = [r for r in ((X_[b] - (2 * X_[a] - X_[wrows[j - 1]])) if j > 0 and wrows[j - 1] is not None else None,
                                    (X_[a] - (2 * X_[b] - X_[wrows[j + 2]])) if j + 2 < NPTS and wrows[j + 2] is not None else None)
                        if r is not None]
                if not miss:
                    continue
                q = min(0.5 * max(float(r @ H_[a] @ r), float(r @ H_[b] @ r)) for r in miss)
                if q > BR_JUMP_TOL:
                    wcand += [a, b]; jumps.append(f"{grid_of[p][j]:.5g}|{grid_of[p][j + 1]:.5g} ({q:.3g})")
            if jumps:
                basin_jumps[p] = jumps
            if wcand and BR_JUMP <= 0:
                print(f"[branches] {ORDER[p]}: the warm rows change basin between grid points " + ", ".join(jumps)
                      + f" (model chi2 > {BR_JUMP_TOL:g}); PA_BR_JUMP=0: not reseeded (** BASIN CHANGE)", flush=True)
            if wcand and BR_JUMP > 0:
                wcand = np.array(sorted(set(wcand)), int)
                _, reps = cluster_points(T["X"][wcand], T["F"][wcand], MS_DX)
                new = [(p, int(wcand[i])) for i in reps[:MS_BRANCH_MAX] if (p, int(wcand[i])) not in seeds]
                seeds += new
                print(f"[branches] {ORDER[p]}: the warm rows change basin between grid points " + ", ".join(jumps)
                      + f" (model chi2 > PA_BR_JUMP {BR_JUMP:g}): {len(new)} more seed(s)", flush=True)
        if seeds:
            # the curvature at each seed, every parameter free (one batched gradient): for the linear-response starts
            # (one seed per call: the joint fit's program, and each call captures its seed's engine response for the
            # LINX-exact surrogate starts below)
            th_s = np.array([theta_of(T["BASE"][c], T["FREE"][c], T["X"][c]) for _, c in seeds])
            Hs, caps = None, [None] * len(seeds)
            sur = (BBN is not None and BBN.chi and _LINX_UBASIS and os.environ.get("PA_WARM_SURROGATE", "1") != "0")
            if BR_LR:
                try:
                    lo_all, hi_all = scaled_box(np.arange(D))
                    xs_all = np.clip((th_s - CENTER) / SIGMA, lo_all, hi_all)
                    Hs = np.empty((len(seeds), D, D))
                    for s_i in range(len(seeds)):
                        _U_CAPTURE[0] = "arm" if sur else None
                        _, _, Hs[s_i:s_i + 1] = grad_gn_rows(CENTER[None], np.arange(D)[None], xs_all[s_i:s_i + 1])
                        caps[s_i] = _U_CAPTURE[0] if isinstance(_U_CAPTURE[0], dict) else None
                except Exception as ex:                  # a start heuristic must not stop the run
                    print(f"[branches] curvature at the seeds failed ({ex!r}); seed-value starts only", flush=True)
                    Hs, caps = None, [None] * len(seeds)
                _U_CAPTURE[0] = None
            bB, bFR, bLO, bHI, bX0, bP, bJ, bPV, bST, bLR, bCE = ([] for _ in range(11))
            for s_i, (p, c) in enumerate(seeds):
                for j in range(NPTS):
                    b0 = int(np.where((T["POI"] == p) & (T["J"] == j) & (T["KIND"] == 0))[0][0])
                    f, lo, hi = T["FREE"][b0], T["XLO"][b0], T["XHI"][b0]
                    bB.append(T["BASE"][b0]); bFR.append(f); bLO.append(lo); bHI.append(hi)
                    bX0.append(np.clip(T["X"][c], lo, hi)); bP.append(p); bJ.append(j)
                    bPV.append(T["PV"][b0]); bST.append(s_i)
                    bCE.append(T["F"][(T["POI"] == p) & (T["J"] == j) & (T["KIND"] < 2)].min())   # pre-branch envelope
                    if Hs is not None and np.isfinite(Hs[s_i]).all():
                        xs = (th_s[s_i] - CENTER) / SIGMA
                        dpoi = (T["PV"][b0] - th_s[s_i][p]) / SIGMA[p]
                        bLR.append(np.clip(xs[f] - np.linalg.lstsq(Hs[s_i][np.ix_(f, f)], Hs[s_i][f, p] * dpoi,
                                                                   rcond=None)[0], lo, hi))
                    else:
                        bLR.append(bX0[-1])
            bB, bFR, bLO, bHI, bX0, bLR, bCE, bSTa = (np.array(a) for a in (bB, bFR, bLO, bHI, bX0, bLR, bCE, bST))
            bF0 = None                                 # em_dm: the branch rows' start values (lm_rows F0)
            if Hs is not None:
                # candidates per row: the seed's values, the linear response from the seed and (chi runs) the LINX-exact
                # surrogate fit from it (_surrogate_start on the seed's captured engine model, 10 iterations, host CPU);
                # each row keeps the lowest true chi2 (one values call)
                cands = [bX0, bLR]
                if any(cp is not None for cp in caps):
                    bSU = bLR.copy()
                    for s_i, cp in enumerate(caps):
                        r = np.where(bSTa == s_i)[0]
                        if cp is None or not len(r):
                            continue
                        try:
                            _U_CAPTURE[0] = cp
                            bSU[r] = np.clip(_surrogate_start(bB[r], bFR[r], bLO[r], bHI[r], bLR[r]), bLO[r], bHI[r])
                        except Exception as ex:          # a start heuristic must not stop the run
                            print(f"[branches] surrogate starts for seed {s_i} failed ({ex!r})", flush=True)
                        finally:
                            _U_CAPTURE[0] = None
                    cands.append(bSU)
                nc = len(cands)
                fk = values_rows(np.tile(bB, (nc, 1)), np.tile(bFR, (nc, 1)), np.concatenate(cands)).reshape(nc, len(bX0))
                fk = np.where(np.isfinite(fk), fk, np.inf)
                pick = fk.argmin(0)
                bX0 = np.stack(cands)[pick, np.arange(len(bX0))]
                bF0 = fk[pick, np.arange(len(bX0))]
                print(f"[branches] starts: seed values {int((pick == 0).sum())}, linear response from the seed "
                      f"{int((pick == 1).sum())}" + (f", LINX-exact surrogate {int((pick == 2).sum())}" if nc > 2 else "")
                      + f" of {len(bX0)} rows; start chi2 above the envelope: median {np.median(fk.min(0) - bCE):.2f}",
                      flush=True)
            nrow0 = len(bX0)
            # em_dm (PA_BR_DX): duplicate starts are not run
            if bF0 is None:
                bF0 = values_rows(bB, bFR, bX0)
            conv0, _ = _row_conv(T)
            bPa, bJa = np.array(bP, int), np.array(bJ, int)
            keep = np.ones(len(bX0), bool); nseed = nenv = 0
            for p, j in sorted(set(zip(bP, bJ))):
                r = np.where((bPa == p) & (bJa == j))[0]
                c = np.where((T["POI"] == p) & (T["J"] == j) & (T["KIND"] < 2) & conv0)[0]
                kept = []
                for b in r[np.argsort(bF0[r], kind="stable")]:
                    if any(np.abs(bX0[k] - bX0[b]).max() <= BR_DX for k in kept):
                        keep[b] = False; nseed += 1
                    elif any(T["F"][k] <= bF0[b] and np.abs(T["X"][k] - bX0[b]).max() <= BR_DX for k in c):
                        keep[b] = False; nenv += 1
                    else:
                        kept.append(b)
            bB, bFR, bLO, bHI, bX0, bCE, bSTa, bF0 = (a[keep] for a in (bB, bFR, bLO, bHI, bX0, bCE, bSTa, bF0))
            bP, bJ, bPV, bST = ([v for v, k in zip(a, keep) if k] for a in (bP, bJ, bPV, bST))
            ref = np.where((T["KIND"] < 2) & conv0)[0]
            gref = T["POI"][ref] * NPTS + T["J"][ref]
            _BR_DUP[0] = (np.array(bP, int) * NPTS + np.array(bJ, int),
                          {int(g): T["X"][ref[gref == g]] for g in np.unique(gref)},
                          {int(g): T["F"][ref[gref == g]] for g in np.unique(gref)})
            print(f"[branches] dedup (PA_BR_DX {BR_DX:g}): {len(bX0)} of {nrow0} rows run ({nseed} duplicate a lower "
                  f"start of another seed, {nenv} a converged usual / spread row no higher)", flush=True)
            print(f"[branches] {len(seeds)} seeds -> {len(bX0)} rows: "
                  + ", ".join(f"{ORDER[p]}@{grid_of[p][T['J'][c]]:.5g} chi2={T['F'][c]:.3f}" for p, c in seeds),
                  flush=True)
            S3 = lm_rows(bB, bFR, bLO, bHI, bX0, POI_IDX=np.array(bP, int), PV=np.array(bPV, float),
                         maxit=BR_MAXIT, log_prefix="[branch]", ceiling=bCE if BR_DROP > 0 else None, F0=bF0)
            _BR_DUP[0] = None
            _append(T, BASE=bB, FREE=bFR, XLO=bLO, XHI=bHI, POI=np.array(bP, int), J=np.array(bJ, int),
                    PV=np.array(bPV, float), KIND=np.full(len(bX0), 2, int), START=np.array(bST, int),
                    X0=bX0, X=S3["X"], F=S3["F"], G=S3["G"], H=S3["H"], gnorm=S3["gnorm"], stalled=S3["stalled"],
                    floor=S3["floor"])
            for s_i, (p, c) in enumerate(seeds):
                rb = np.where((T["KIND"] == 2) & (T["START"] == s_i) & (T["POI"] == p))[0]
                base = np.array([T["F"][(T["POI"] == p) & (T["J"] == j) & (T["KIND"] < 2)].min() for j in T["J"][rb]])
                below = T["F"][rb] < base - MS_DCHI2
                nd = int(S3["dropped"][bSTa == s_i].sum())
                print(f"  branch {s_i} ({ORDER[p]}): converged {int(_row_conv(T)[0][rb].sum())}/{len(rb)}, dropped {nd}, "
                      f"below the earlier envelope at {int(below.sum())} grid points"
                      + (f" (by up to {float((base - T['F'][rb]).max()):.3f})" if below.any() else ""), flush=True)
        else:
            print("[branches] no distinct minimum beyond the warm starts' -> no branches", flush=True)
        stage = "branch"
        _save_table(tpath, T, stage)
    _done_line("all phases done")

    # ================= envelope + outputs =================
    conv, at_box = _row_conv(T)
    decT = _row_dec(T["G"], T["H"], T["X"], T["XLO"], T["XHI"])
    flags = _flags(T, pois_idx)
    ev = np.linalg.eigvalsh(T["H"])
    for poi in pois:
        i = ORDER.index(poi); grid = grid_of[i]
        rows = np.where(T["POI"] == i)[0]
        e = np.array([r[np.argmin(T["F"][r])] for r in (rows[T["J"][rows] == j] for j in range(NPTS))], int)
        chi2 = T["F"][e]
        bnd = (BLO[i], BHI[i])
        lo1, mid, hi1, reg1 = poi_interval(grid, chi2, CL1, bnd)
        lo2, _, hi2, reg2 = poi_interval(grid, chi2, CL2, bnd)
        lo95, _, hi95, reg95 = poi_interval(grid, chi2, CL95, bnd)
        thr1, thr2, thr95 = (float(_chi2_dist.ppf(cl, 1)) for cl in (CL1, CL2, CL95))
        if poi in LIMITS:                            # always a limit: the one-sided reading on that side
            lo1, hi1, reg1, thr1 = limit_interval(grid, chi2, bnd, CL1, LIMITS[poi])
            lo2, hi2, reg2, thr2 = limit_interval(grid, chi2, bnd, CL2, LIMITS[poi])
            lo95, hi95, reg95, thr95 = limit_interval(grid, chi2, bnd, CL95, LIMITS[poi])
        ends1, ends2, ends95 = (end_kinds(a, b, bnd, r) for a, b, r in
                                ((lo1, hi1, reg1), (lo2, hi2, reg2), (lo95, hi95, reg95)))
        kind1, kind95 = interval_kind(ends1), interval_kind(ends95)
        sw, mw, dw = wald_fit(grid, chi2)
        extra = {"basin_change": np.array(basin_jumps.get(i, []), dtype="U64")}   # em_dm: "x_j|x_j+1 (model chi2)"
        if BBN is not None:                          # BBN outputs of the envelope rows; the Delta_Neff_init
            yb = _bbn_values(np.array([theta_of(T["BASE"][r], T["FREE"][r], T["X"][r]) for r in e]))
            extra["derived_bbn"] = yb                # profile also mapped to Neff (monotone in the input)
            if poi == "Delta_Neff_init":
                neff = yb[:, 1]
                fn = lambda v: float(np.interp(v, grid, neff)) if np.isfinite(v) else np.nan
                extra.update(derived_neff=neff, sigma1_neff=np.array([fn(lo1), fn(mid), fn(hi1)]),
                             cl95_neff=np.array([fn(lo95), fn(hi95)]))
                print(f"[{poi}] as Neff: best {fn(mid):.4f}; 68% [{fn(lo1):.4f},{fn(hi1):.4f}]; "
                      f"95% [{fn(lo95):.4f},{fn(hi95):.4f}]; at the best fit YHe {np.interp(mid, grid, yb[:, 0]):.5f}, "
                      f"Yp(BBN) {np.interp(mid, grid, yb[:, 3]):.5f}, D/H {np.interp(mid, grid, yb[:, 4]):.3f}e-5",
                      flush=True)
        mmax = max(1, max(len(flags[(i, j)][2]) for j in range(NPTS)))
        minima_x = np.full((NPTS, mmax, P), np.nan); minima_chi2 = np.full((NPTS, mmax), np.nan)
        minima_kind = np.full((NPTS, mmax), "", dtype="U12")
        for j in range(NPTS):
            for m, rr in enumerate(flags[(i, j)][2]):
                minima_x[j, m] = T["X"][rr]; minima_chi2[j, m] = T["F"][rr]; minima_kind[j, m] = KINDS[T["KIND"][rr]]
        flag = np.array([flags[(i, j)][0] for j in range(NPTS)], bool)
        reason = np.array([flags[(i, j)][1] for j in range(NPTS)], dtype="U96")
        npz = os.path.join(outdir, f"profile_prod_ad_{poi}{TAG}.npz")
        np.savez(npz, poi=poi, run_sig=_run_signature(), poi_grid=grid, chi2=chi2, xstar=T["X"][e], gnorm=T["gnorm"][e],
                 converged=conv[e], stalled=T["stalled"][e], floor=T["floor"][e], dec=decT[e], at_box=at_box[e],
                 gn_eig=ev[e], hess_pd=ev[e].min(1) > 0,
                 nuis=np.array([ORDER[k] for k in nuis_idx_of(i)]), done=True,
                 sigma1=np.array([lo1, mid, hi1]), sigma2=np.array([lo2, hi2]),
                 cl95=np.array([lo95, hi95]), thr1=thr1, thr2=thr2, thr95=thr95,   # two-sided 1 / 4 / 3.84, one-sided 0.23 / 2.86 / 2.71
                 bound=np.array([b if np.isfinite(b) else np.nan for b in bnd]),     # NaN = open
                 ends1=np.array(ends1), ends2=np.array(ends2), ends95=np.array(ends95), kind1=kind1,
                 kind95=kind95, stop_reason=str(T.get("lock_stop", "")),
                 regions1=np.array(reg1, float).reshape(-1, 2), regions2=np.array(reg2, float).reshape(-1, 2),
                 regions95=np.array(reg95, float).reshape(-1, 2),
                 sigma_wald=sw, wald_vertex=mw, wald_misfit=dw, interval_mode="linear",
                 n_starts=np.array([int((T["J"][rows] == j).sum()) for j in range(NPTS)]),
                 n_minima=np.array([len(flags[(i, j)][2]) for j in range(NPTS)]), flag=flag, flag_reason=reason,
                 minima_x=minima_x, minima_chi2=minima_chi2, minima_kind=minima_kind,
                 rows_j=T["J"][rows], rows_kind=T["KIND"][rows], rows_start=T["START"][rows],
                 rows_x0=T["X0"][rows],
                 rows_x=T["X"][rows], rows_chi2=T["F"][rows], rows_gnorm=T["gnorm"][rows],
                 rows_converged=conv[rows], rows_stalled=T["stalled"][rows], rows_floor=T["floor"][rows],
                 rows_dec=decT[rows], rows_at_box=at_box[rows],
                 kinds=np.array(KINDS), ms=np.array([MS_K, MS_NPTS, MS_SPREAD, MS_DX, MS_DCHI2]),
                 gtol=GTOL, dtol=DTOL, combo=COMBO, config=CONFIG_ABS, **extra)
        j = int(np.nanargmin(chi2)); nval = int(np.isfinite(chi2).sum())
        edge = (j <= 1 and grid[0] != BLO[i]) or (j >= NPTS - 2 and grid[-1] != BHI[i])
        warn = ""
        if edge:
            warn = (f"  ** CENTERING: min at grid index {j}, not a physical bound (widen PA_NSIG / the config "
                    f"grid_sig, or PA_MLE_PREPASS=1)")
        for side, k, gend in (("lower", ends1[0], grid[0]), ("upper", ends1[1], grid[-1])):
            if k == "open":
                warn += (f"  ** OPEN {side} 68% end: below threshold up to the grid end {gend:.5g} (the data "
                         f"leave {poi} open there, or the grid is too narrow)")
        if i in basin_jumps:                         # em_dm: neighbouring warm rows in different basins (branches phase)
            warn += (f"  ** BASIN CHANGE between grid points {', '.join(basin_jumps[i])}: "
                     + ("both basins reseeded (PA_BR_JUMP)" if BR_JUMP > 0 else
                        "the rows on one side may be stuck in the higher basin; rerun with PA_BR_JUMP=1"))

        def _iv(lo, hi, ends):
            f = lambda v, k, g, s: f"{s}{g:.5f} (open)" if k == "open" else f"{v:.5f}" + (" (bound)" if k == "bound" else "")
            return f"[{f(lo, ends[0], grid[0], '<')}, {f(hi, ends[1], grid[-1], '>')}]"
        multi = f"; 68% UNION of {len(reg1)} regions {[(round(a, 5), round(b, 5)) for a, b in reg1]}" if len(reg1) > 1 else ""
        print(f"[{poi}] minchi2={chi2[j]:.2f} at {poi}={grid[j]:.5f}; 68% {_iv(lo1, hi1, ends1)} ({kind1}, "
              f"best {mid:.5f}, at Delta chi2 {thr1:.2f}); 95% {_iv(lo95, hi95, ends95)} ({kind95}, at Delta chi2 {thr95:.2f}); wald sigma {sw:.5f} (misfit {dw:.2f}); "
              f"converged {int(conv[e].sum())}/{nval} ({int((conv[e] & T['floor'][e]).sum())} on the noise floor), "
              f"stalled {int(T['stalled'][e].sum())}; "
              f"max||g||_AD={np.nanmax(T['gnorm'][e]):.2e}; {len(rows)} rows ("
              + ", ".join(f"{k} {int((T['KIND'][rows] == ki).sum())}" for ki, k in enumerate(KINDS))
              + f"); flagged {int(flag.sum())}/{NPTS} points; envelope from "
              + ", ".join(f"{k} {int((T['KIND'][e] == ki).sum())}" for ki, k in enumerate(KINDS)
                          if (T["KIND"][e] == ki).any())
              + f"{multi} -> {npz}{warn}", flush=True)
        _plot(poi, grid, chi2, npz, rows=(T["PV"][rows], T["F"][rows], T["KIND"][rows]), regions=reg1,
              bnd=bnd, ends=ends1)
    try:
        if os.path.exists(tpath):
            os.remove(tpath)                           # run finished cleanly
    except Exception:
        pass


# ======================================================================
# 2D profile (PA_POI2D="a,b"): both POIs fixed on a grid, every other parameter free
# ======================================================================
def _grid2d_for(poi):
    """the 2D grid of one POI: PA_GRID2D or config grid2d[poi] as a tuple (lo, hi, n) or a list of values, else
    PA_NPTS2D points over the POI's 1D span (inside its bounds)."""
    import json
    spec = dict(CFG.get("grid2d") or {}); spec.update(json.loads(GRID2D_ENV) if GRID2D_ENV else {})
    g = spec.get(poi)
    if isinstance(g, list):
        return np.asarray(g, float)
    if g is not None:
        return np.linspace(float(g[0]), float(g[1]), int(g[2]))
    full = _grid_for(poi)
    return np.linspace(full[0], full[-1], NPTS2D)


def _npz2d(outdir, pa, pb):
    part = f"_part{RANK}of{NPROC}" if (POI_SLICE and NPROC > 1) else ""
    return os.path.join(outdir, f"profile_prod_ad_2d_{pa}_{pb}{TAG}{part}.npz")


def profile_2d(pa, pb, outdir):
    """chi2 profiled over every other parameter on the (pa, pb) grid: one LM row per point, started at the
    config centre (with PA_WARM_LR at the better of it and the warm point's linear response). No spread
    starts or branches. With PA_POI_SLICE each rank takes every NPROC-th pa value and writes its own part
    npz (part<rank>of<nproc>); the parts together are the grid. npz: grid_a, grid_b, ja (this part's pa
    indices), chi2 / converged / at_box / stalled / floor (n_ja, n_b), xstar (n_ja, n_b, D-2), derived_bbn."""
    ia, ib = ORDER.index(pa), ORDER.index(pb)
    ga, gb = _grid2d_for(pa), _grid2d_for(pb)
    ja = np.arange(len(ga))[RANK::NPROC] if (POI_SLICE and NPROC > 1) else np.arange(len(ga))
    A, Bm = np.meshgrid(ga[ja], gb, indexing="ij")
    N, shape = A.size, A.shape
    free = np.array([k for k in range(D) if k not in (ia, ib)])
    FREE = np.tile(free, (N, 1))
    BASE = np.tile(CENTER, (N, 1)); BASE[:, ia] = A.ravel(); BASE[:, ib] = Bm.ravel()
    XLO, XHI = map(np.array, zip(*[scaled_box(f) for f in FREE]))
    print(f"[2d] {pa} x {pb}: {len(ga)} x {len(gb)} grid, this rank {len(ja)} x {len(gb)} = {N} rows, "
          f"{len(free)} free dims", flush=True)
    ckpt = _ckpt_path(outdir, f"STATE_2d_{pa}_{pb}")
    resume_state = None
    if RESUME and os.path.exists(ckpt):
        st = np.load(ckpt)
        if st["BASE"].shape == BASE.shape and np.allclose(st["BASE"], BASE) and _same_run(st):
            resume_state = {k: st[k] for k in st.files}
            print(f"[resume] 2d LM checkpoint @ it{int(st['it'])} matches; continuing", flush=True)
    if resume_state is not None:
        X0 = np.array(resume_state["X0"], float)
    else:
        X0 = np.clip(np.zeros((N, len(free))), XLO, XHI)
        F0 = None                                      # em_dm: the start choice's values of X0 (lm_rows F0)
        if WARM_LR:
            sur = BBN is not None and _LINX_UBASIS and os.environ.get("PA_WARM_SURROGATE", "1") != "0"
            if sur:
                _U_CAPTURE[0] = "arm"
            _, _, Hw = joint_fit(CENTER, 0)
            dab = (BASE[:, [ia, ib]] - CENTER[[ia, ib]]) / SIGMA[[ia, ib]]
            resp = np.linalg.lstsq(Hw[np.ix_(free, free)], Hw[np.ix_(free, [ia, ib])], rcond=None)[0]
            Xlr = np.clip(-(dab @ resp.T), XLO, XHI)
            cands = [X0, Xlr]
            if sur and isinstance(_U_CAPTURE[0], dict):      # em_dm: exact LINX + quadratic engine model (see above)
                try:
                    cands.append(np.clip(_surrogate_start(BASE, FREE, XLO, XHI, Xlr), XLO, XHI))
                except Exception as ex:                      # a start heuristic must not stop the run
                    print(f"[warm-sur] failed ({ex!r}); keeping the centre / linear-response starts", flush=True)
            _U_CAPTURE[0] = None
            fk = values_rows(np.tile(BASE, (len(cands), 1)), np.tile(FREE, (len(cands), 1)),
                             np.concatenate(cands)).reshape(len(cands), N)
            fk = np.where(np.isfinite(fk), fk, np.inf)
            pick = np.argmin(fk, axis=0)
            X0 = np.stack(cands)[pick, np.arange(N)]
            F0 = fk[pick, np.arange(N)]
            print(f"[warm-lr] start per row: centre {int((pick == 0).sum())}, linear response {int((pick == 1).sum())}"
                  + (f", LINX-exact surrogate {int((pick == 2).sum())}" if len(cands) > 2 else "") + f" of {N}; "
                  f"start chi2 median {np.median(fk[pick, np.arange(N)]):.1f} max {fk[pick, np.arange(N)].max():.1f} "
                  f"(centre: median {np.median(fk[0]):.1f} max {fk[0][np.isfinite(fk[0])].max():.1f})", flush=True)
    S = lm_rows(BASE, FREE, XLO, XHI, X0, log_prefix="[2d]", ckpt_path=ckpt, resume_state=resume_state,
                F0=None if resume_state is not None else F0)
    T = dict(X=S["X"], G=S["G"], gnorm=S["gnorm"], floor=S["floor"], stalled=S["stalled"], FREE=FREE,
             XLO=XLO, XHI=XHI)
    conv, at_box = _row_conv(T)
    th = np.array([theta_of(BASE[b], FREE[b], S["X"][b]) for b in range(N)])
    extra = {}
    if BBN is not None:
        extra["derived_bbn"] = _bbn_values(th).reshape(shape + (-1,))
    rs = lambda v: np.asarray(v).reshape(shape)
    npz = _npz2d(outdir, pa, pb)
    np.savez(npz, poi=np.array([pa, pb]), run_sig=_run_signature(), grid_a=ga, grid_b=gb, ja=ja,
             chi2=rs(S["F"]), converged=rs(conv), at_box=rs(at_box), stalled=rs(S["stalled"]), floor=rs(S["floor"]),
             gnorm=rs(S["gnorm"]), xstar=S["X"].reshape(shape + (-1,)), theta=th.reshape(shape + (-1,)),
             nuis=np.array([ORDER[k] for k in free]), order=np.array(ORDER),
             bound=np.array([[b if np.isfinite(b) else np.nan for b in (BLO[i], BHI[i])] for i in (ia, ib)]),
             stop_reason=S["stop"], gtol=GTOL, dtol=DTOL, config=CONFIG_ABS, done=True, **extra)
    k = int(np.argmin(S["F"]))
    print(f"[2d] {pa} x {pb}: min chi2 {S['F'][k]:.3f} at {pa}={BASE[k, ia]:.5g}, {pb}={BASE[k, ib]:.5g}; converged "
          f"{int(conv.sum())}/{N} ({int((conv & S['floor']).sum())} on the noise floor), stalled "
          f"{int(S['stalled'].sum())}, held by the box {int(at_box.sum())} -> {npz}", flush=True)
    print(_compile_summary(), flush=True)
    try:
        os.remove(ckpt)
    except Exception:
        pass


def _plot(poi, grid, chi2, npz, rows=None, regions=None, bnd=(-np.inf, np.inf), ends=None):
    """Delta-chi2 of the envelope; with rows = (pv, chi2, kind) every other row's end point too
    (starts, branches), and the 68% union regions shaded when there are several. Next to a physical
    bound (bnd) the thresholds are the boundary-aware ones and the bound is drawn; an open 68% end
    (ends from end_kinds) gets an arrow off the grid."""
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        i = ORDER.index(poi)
        c0 = np.nanmin(chi2); d = chi2 - c0
        fig, ax = plt.subplots(figsize=(6, 4.3))
        if rows is not None:
            pv, f, kind = rows
            env = np.interp(pv, grid, chi2)
            for ki, (mk, col, lab) in enumerate((("s", "0.65", "warm start"), ("^", "0.65", "spread start"),
                                                 ("+", "tab:purple", "branch"))):
                m = (kind == ki) & (f > env + 1e-9)
                if m.any():
                    ax.scatter(pv[m], f[m] - c0, s=16, marker=mk, c=col, label=lab, zorder=2)
        ax.plot(grid, d, "o-", label="profile (lower envelope)", zorder=3)
        if regions is not None and len(regions) > 1:
            for a, b in regions:
                ax.axvspan(grid[0] if not np.isfinite(a) else a, grid[-1] if not np.isfinite(b) else b,
                           color="g", alpha=0.08)
        xs = np.linspace(grid.min(), grid.max(), 400)
        sw = wald_fit(grid, chi2)[0]
        best = grid[int(np.nanargmin(chi2))]
        near = [(abs(best - b), sgn * (xs - b)) for b, sgn in ((bnd[0], 1), (bnd[1], -1)) if np.isfinite(b)]
        for cl, col, lab in ((CL1, "g", "68%"), (CL95, "orange", "95%")):
            thr = np.full_like(xs, _chi2_dist.ppf(cl, 1))
            if near and np.isfinite(sw):
                thr = t_threshold(cl, min(near, key=lambda t: t[0])[1] / sw)
            ax.plot(xs, thr, "--", lw=0.8, color=col, label=f"{lab} threshold")
        for b in bnd:
            if np.isfinite(b):
                ax.axvline(b, color="k", lw=1.0, label="physical bound")
        if ends is not None:
            thr1 = _chi2_dist.ppf(CL1, 1)
            for k, x0, dx in ((ends[0], grid[0], -1), (ends[1], grid[-1], 1)):
                if k == "open":
                    w = 0.08 * (grid[-1] - grid[0])
                    ax.annotate("", xy=(x0 + dx * w, 0.5 * thr1), xytext=(x0, 0.5 * thr1),
                                arrowprops=dict(arrowstyle="->", color="g", lw=1.2))
                    ax.text(x0, 0.62 * thr1, "68% open", color="g", fontsize=7,
                            ha="right" if dx < 0 else "left")
            ax.set_xlim(grid[0] - 0.1 * (grid[-1] - grid[0]), grid[-1] + 0.1 * (grid[-1] - grid[0]))
        ax.axvline(CENTER[i], ls=":", color="gray", lw=0.8, label=f"fiducial {poi}")
        ax.set_xlabel(poi); ax.set_ylabel(r"$\Delta\chi^2$ (profiled)")
        top = max(10, float(np.nanmax(d)) * 1.05)
        if rows is not None and np.isfinite(rows[1]).any():    # show the other rows too, within reason
            top = max(top, min(float(np.nanmax(rows[1])) - c0, 30.0) * 1.05)
        ax.set_ylim(0, top); ax.legend(fontsize=7)
        like = [f"{COMBO} (nuisances profiled)"] + ["BBN (Cooke D/H, LBT Yp)"] * (BBN_LIKE is not None)
        if TOY is not None:
            like = ["toy objective " + os.path.basename(CONFIG_ABS)]
        ax.set_title(f"profile of {poi}: {' + '.join(like)}")
        fig.tight_layout(); fig.savefig(npz.replace(".npz", ".png"), dpi=120)
    except Exception as e:
        print(f"[{poi}] plot skipped: {e}", flush=True)


def _resume_skip(pois, outdir):
    """drop POIs whose npz is already done by this same run (RESUME). A finished npz under this PA_TAG from a
    different setup (run signature, _run_signature) stops the run: choose a new PA_TAG or move the file."""
    out = []
    for poi in pois:
        npz = os.path.join(outdir, f"profile_prod_ad_{poi}{TAG}.npz")
        if RESUME and os.path.exists(npz):
            try:
                st = np.load(npz, allow_pickle=True)
                done, same = bool(st["done"]), _same_run(st)
            except Exception:
                done = same = False
            if done and same:
                print(f"[{poi}] resume: done, skip", flush=True); continue
            if done:
                raise SystemExit(f"[{poi}] {npz} is a finished run with a different setup (config or knobs; "
                                 f"run_sig here {_run_signature()}): use a new PA_TAG or move the old file")
        out.append(poi)
    return out


def main():
    outdir = os.environ["PA_OUTDIR"]                 # em_dm: the run directory (-k: scan/results)
    os.makedirs(outdir, exist_ok=True)
    print(f"rank {RANK}/{NPROC} devices={jax.devices()} config={CONFIG_ABS} combo={COMBO} "
          f"POIs={POIS} NPTS={NPTS} NSIG={NSIG} GTOL={GTOL} DTOL={DTOL} rtol={RTOL} shard={DO_SHARD} "
          f"bbn_like={BBN_LIKE} multistart={MS_K}x{MS_NPTS}pts "
          f"(spread {MS_SPREAD}, dx {MS_DX}, dchi2 {MS_DCHI2}, branch dx {BR_DX}) poi_slice={POI_SLICE} nproc={NPROC} "
          f"sigtol={SIGTOL} xbox={XBOX} bounds={_BOUNDS or None} box={_BOX or None}", flush=True)
    if POI2D:
        npz = _npz2d(outdir, *POI2D)
        if RESUME and os.path.exists(npz) and _same_run(np.load(npz, allow_pickle=True)):
            print(f"[2d] resume: {npz} done, skip", flush=True)
        else:
            profile_2d(*POI2D, outdir)
        print(f"rank {RANK}: done", flush=True)
        return
    if POI_SLICE and NPROC > 1:
        pois = _resume_skip(POIS[RANK::NPROC], outdir)     # each rank: a disjoint POI subset
    else:
        pois = _resume_skip(POIS, outdir) if RANK == 0 else []
    if pois:
        profile_lockstep(pois, outdir)
    print(f"rank {RANK}: done", flush=True)


if __name__ == "__main__":
    main()
