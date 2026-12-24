"""Input files.

A run is described by one YAML file, or by several that are merged (e.g. a model and a data set):

    theory:        the Einstein-Boltzmann solver and any stage ahead of it, each with its options
    likelihood:    the likelihoods, each with its options
    params:        the parameters: fixed, fitted or derived
    profile:       options of the profile likelihood (baishu.profiler), or
    sampler:       options of a blackjax sampler (baishu.sampler)
    output:        prefix of the output files

See configs/ for examples.
"""
import copy
import hashlib
import os

import jax
import jax.numpy as jnp
import yaml


def as_function(expr):
    """
    A function given in an input file.

    Parameters
    ----------
    expr : str or callable
        A lambda as a string, e.g. "lambda ln10As: jnp.exp(ln10As) / 1e10" (`jnp` and `jax` are available), or a
        callable, which is returned as it is.

    Returns
    -------
    callable
    """
    if callable(expr):
        return expr
    if not str(expr).lstrip().startswith("lambda"):
        raise ValueError(f"expected a lambda, got {expr!r}")
    return eval(expr, {"jnp": jnp, "np": jnp, "jax": jax})


def merge(base, new):
    """
    Merge two input dicts.

    Parameters
    ----------
    base, new : dict
        Nested dicts. Where both hold a dict under a key the two are merged; otherwise `new` wins.

    Returns
    -------
    dict
    """
    out = copy.deepcopy(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_input(*paths, overrides=()):
    """
    Read the input of a run.

    Parameters
    ----------
    *paths : str
        YAML files, merged in order: a later file adds to an earlier one and wins where both set a value.
    overrides : sequence of str, optional
        Single settings as "dotted.key=value", the value read as YAML, e.g. "profile.npts=7".

    Returns
    -------
    dict
        The input, with every option of its `profile` or `sampler` block filled in.
    """
    info = {}
    for path in paths:
        with open(path) as f:
            info = merge(info, yaml.safe_load(f) or {})
    for item in overrides:
        key, _, value = item.partition("=")
        *parents, last = key.split(".")
        node = info
        for parent in parents:
            node = node.setdefault(parent, {})
        node[last] = yaml.safe_load(value)
    return update_info(info)


def update_info(info):
    """
    Check an input dict and fill in its defaults.

    Parameters
    ----------
    info : dict
        The input of a run.

    Returns
    -------
    dict
        A copy with every option of its `profile` or `sampler` block filled in.
    """
    info = copy.deepcopy(info)
    unknown = set(info) - {"theory", "likelihood", "params", "profile", "sampler", "output"}
    if unknown:
        raise ValueError(f"unknown input blocks {sorted(unknown)}")
    if "params" not in info:
        raise ValueError("the input needs a params block")
    if ("profile" in info) == ("sampler" in info):
        raise ValueError("the input needs either a profile block or a sampler block")
    if "profile" in info:
        info["profile"] = load_profile_specs(info["profile"] or {})
    else:
        info["sampler"] = load_sampler_specs(info["sampler"] or {})
    info.setdefault("output", "baishu_output/run")
    return info


def load_profile_specs(input_specs):
    """
    Fill in the options of a profile likelihood.

    Parameters
    ----------
    input_specs : dict
        The `profile` block of an input file.

    Returns
    -------
    dict
        Every option, with its default where the input gives none.
    """
    specs = {}

    ### WHAT TO PROFILE ###
    # Parameters of interest: each gets a 1D profile. None: every fitted parameter of the params block.
    specs["pois"] = input_specs.get("pois", None)
    # A pair of parameters: a 2D profile of the pair in place of the 1D profiles.
    specs["poi_2d"] = input_specs.get("poi_2d", None)
    # Points per 1D grid, over +-nsig grid scales about the centre (a parameter's own `grid` replaces the span).
    specs["npts"] = int(input_specs.get("npts", 25))
    specs["nsig"] = float(input_specs.get("nsig", 3.0))
    # Points per axis of a 2D grid, for a parameter without its own `grid_2d`.
    specs["npts_2d"] = int(input_specs.get("npts_2d", 11))
    # Report a profile also in terms of a stage output, {parameter: output}: e.g. {Delta_Neff_init: Neff}.
    specs["report_as"] = dict(input_specs.get("report_as", None) or {})
    # With several MPI tasks: True gives each task its own subset of the parameters of interest (or of the first
    # axis of a 2D grid); False runs everything on task 0.
    specs["poi_slice"] = bool(input_specs.get("poi_slice", False))
    # Continue from the checkpoints and finished profiles under the same output prefix.
    specs["resume"] = bool(input_specs.get("resume", True))

    ### JOINT FIT ###
    # Fit all parameters first, centre every grid on the fit and size it from its Gauss-Newton errors.
    specs["mle_prepass"] = bool(input_specs.get("mle_prepass", False))
    specs["mle_maxit"] = int(input_specs.get("mle_maxit", 40))
    # A grid scale from the joint fit is kept within [1 / mle_sig_clip, mle_sig_clip] x the parameter's scale.
    specs["mle_sig_clip"] = float(input_specs.get("mle_sig_clip", 3.0))
    # Start the joint fit from the stage-exact surrogate's fit (objectives with a nonlinear stage only).
    specs["mle_surrogate"] = bool(input_specs.get("mle_surrogate", False))

    ### STARTING POINTS ###
    # Start each row at the better of the centre and the centre's linear response to the row's fixed value.
    specs["warm_lr"] = bool(input_specs.get("warm_lr", False))
    # With warm_lr, also try the stage-exact surrogate's fit (objectives with a nonlinear stage only).
    specs["warm_surrogate"] = bool(input_specs.get("warm_surrogate", True))

    ### LEVENBERG-MARQUARDT ###
    # Default box of a free parameter, in its scale, about the reference point.
    specs["xbox"] = float(input_specs.get("xbox", 5.0))
    specs["maxit"] = int(input_specs.get("maxit", 40))
    # A row is converged when its projected gradient, per parameter scale, is below gtol in every component.
    specs["gtol"] = float(input_specs.get("gtol", 3e-2))
    # A stalled row whose Newton decrement 0.5 g'H^-1 g is below dtol sits on the likelihood's noise floor and
    # counts as converged. 0 turns this off.
    specs["dtol"] = float(input_specs.get("dtol", 1e-3))
    # Stop once every 68% interval end moved by less than sigtol grid scales over sigtol_patience iterations.
    # 0 = off: the loop then stops when no row is active. It certifies no row.
    specs["sigtol"] = float(input_specs.get("sigtol", 0.0))
    specs["sigtol_patience"] = int(input_specs.get("sigtol_patience", 3))
    # Each iteration tries lm_k dampings per row, a decade apart around the row's current one, and takes the best
    # whose chi2 drop is at least lm_eta of the Gauss-Newton prediction.
    specs["lm_k"] = int(input_specs.get("lm_k", 4))
    specs["lm_eta"] = float(input_specs.get("lm_eta", 1e-4))
    specs["lm_lambda0"] = float(input_specs.get("lm_lambda0", 1e-3))
    specs["lm_lambda_min"] = float(input_specs.get("lm_lambda_min", 1e-7))
    specs["lm_lambda_max"] = float(input_specs.get("lm_lambda_max", 1e8))
    # Largest step, per parameter scale: a far row's first steps can otherwise reach cosmologies where a solve fails.
    specs["step_max"] = float(input_specs.get("step_max", 1.0))
    # A row with no accepted step for stall_max iterations in a row, or a damping above lm_lambda_max, is stalled.
    specs["stall_max"] = int(input_specs.get("stall_max", 3))

    ### BATCHING ###
    # Largest number of points per value call and per derivative call of the objective.
    specs["val_chunk"] = int(input_specs.get("val_chunk", 256))
    specs["ad_chunk"] = int(input_specs.get("ad_chunk", 64))
    # Allowed batch sizes (each compiles its own programs). None: the number of devices times a power of two.
    specs["buckets"] = input_specs.get("buckets", None)
    # Log every batch before it is evaluated, so a run that aborts leaves the offending points as its last lines.
    specs["trace_evals"] = bool(input_specs.get("trace_evals", False))

    ### NUISANCES ###
    # Levenberg-Marquardt iterations of the likelihood nuisance fits, and points per call of their curvature.
    specs["nuisance_maxit"] = int(input_specs.get("nuisance_maxit", 40))
    specs["gn_chunk"] = int(input_specs.get("gn_chunk", 16))

    ### MULTIMODALITY ###
    # ms_k extra starts at ms_npts grid points per parameter of interest (0 = none), +-ms_spread profile sigmas
    # along the softest directions of the centre's Gauss-Newton matrix.
    specs["ms_k"] = int(input_specs.get("ms_k", 3))
    specs["ms_npts"] = int(input_specs.get("ms_npts", 6))
    specs["ms_spread"] = float(input_specs.get("ms_spread", 2.0))
    # Converged starts more than ms_dx apart (per parameter scale, max-norm) are distinct minima unless they agree
    # in chi2 to ms_dchi2 with no barrier above ms_dchi2 between them.
    specs["ms_dx"] = float(input_specs.get("ms_dx", 0.5))
    specs["ms_dchi2"] = float(input_specs.get("ms_dchi2", 0.1))
    # The interval-stability stop waits for the extra starts.
    specs["ms_wait"] = bool(input_specs.get("ms_wait", True))
    # A spread start more than ms_start_dchi2 above its row's start is pulled back toward it.
    specs["ms_start_dchi2"] = float(input_specs.get("ms_start_dchi2", 4.0 * specs["ms_spread"] ** 2))
    # Branches: each distinct minimum found is followed along its parameter's whole grid, at most ms_branch_max
    # per parameter, for br_maxit iterations.
    specs["ms_branch_max"] = int(input_specs.get("ms_branch_max", 4))
    specs["br_maxit"] = int(input_specs.get("br_maxit", 10))
    # Start each branch row at the best of the seed's values and the seed's linear response (and surrogate fit).
    specs["br_lr"] = bool(input_specs.get("br_lr", True))
    # After br_drop_after iterations a branch row stops once chi2 - br_drop x (its Newton decrement) is still above
    # its grid point's profile: it can no longer lower it. 0 = off.
    specs["br_drop"] = float(input_specs.get("br_drop", 3.0))
    specs["br_drop_after"] = int(input_specs.get("br_drop_after", 2))
    # Seed branches also where neighbouring rows of the first pass sit in different basins: a step between them that
    # misses the track's extrapolation from both sides by more than br_jump of chi2. 0 = report only.
    specs["br_jump"] = float(input_specs.get("br_jump", 0.0))
    # A branch row within br_dx of a lower row at its grid point is the same minimum, and is not run.
    specs["br_dx"] = float(input_specs.get("br_dx", specs["ms_dx"]))

    unknown = set(input_specs) - set(specs)
    if unknown:
        raise ValueError(f"unknown profile options {sorted(unknown)}")
    return specs


def load_sampler_specs(input_specs):
    """
    Fill in the options of a blackjax sampler.

    Parameters
    ----------
    input_specs : dict
        The `sampler` block of an input file.

    Returns
    -------
    dict
        Every option, with its default where the input gives none.
    """
    specs = {}
    # A blackjax algorithm with window adaptation: "nuts" or "hmc".
    specs["algorithm"] = str(input_specs.get("algorithm", "nuts"))
    specs["num_warmup"] = int(input_specs.get("num_warmup", 500))
    specs["num_samples"] = int(input_specs.get("num_samples", 1000))
    specs["num_chains"] = int(input_specs.get("num_chains", 4))
    specs["seed"] = int(input_specs.get("seed", 0))
    # Spread of the chains' starting points about the reference point, per parameter scale.
    specs["init_spread"] = float(input_specs.get("init_spread", 0.1))
    # Further keyword arguments of the algorithm, e.g. {num_integration_steps: 10} for hmc.
    specs["options"] = dict(input_specs.get("options", None) or {})
    unknown = set(input_specs) - set(specs)
    if unknown:
        raise ValueError(f"unknown sampler options {sorted(unknown)}")
    return specs


def run_signature(info, keys):
    """
    What makes two runs the same run.

    Parameters
    ----------
    info : dict
        The input of the run.
    keys : sequence of str
        The options of its `profile` block that set the chi2 surface, the grids and the convergence test.

    Returns
    -------
    str
        A hash of the theory, likelihood and params blocks and of those options. It is stored in every output
        and checkpoint; resuming requires a match.
    """
    what = {block: info.get(block) for block in ("theory", "likelihood", "params")}
    what["profile"] = {k: info["profile"][k] for k in keys}
    return hashlib.sha1(yaml.safe_dump(what, sort_keys=True).encode()).hexdigest()[:16]


def output_path(info, name):
    """Path of an output file: the output prefix, a dot and `name`. Makes the prefix's folder."""
    prefix = info["output"]
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    return f"{prefix}.{name}"
