"""Run baishu from an input file.

    baishu input.yaml [more.yaml ...] [-o output_prefix] [-s profile.npts=7 ...]

or, from Python:

    from baishu.run import run
    run(load_input("input.yaml"))
"""
import argparse
import importlib
import os

import yaml

from baishu.input import load_input, output_path


def build_objective(info):
    """
    Build the objective an input describes.

    Parameters
    ----------
    info : dict
        The input of a run (`baishu.input.load_input`).

    Returns
    -------
    Objective
        A `FunctionObjective` if the likelihood block is `function: package.module.name` (a function of the
        parameter dict), else a `CosmologyObjective` of the theory and likelihood blocks.
    """
    from baishu.objective import CosmologyObjective, FunctionObjective
    from baishu.parameters import Parameters

    options = info.get("profile") or {}
    xbox = options.get("xbox", 5.0)
    likelihood_info = dict(info.get("likelihood") or {})
    if "function" in likelihood_info:
        module, _, name = likelihood_info["function"].rpartition(".")
        return FunctionObjective(Parameters(info["params"], xbox), getattr(importlib.import_module(module), name))

    from baishu.likelihoods.combination import LikelihoodCombination
    from baishu.theory import Theory, get_class

    solver_class, solver_options, stage, speculate = None, {}, None, None
    for name, block in (info.get("theory") or {}).items():
        cls, block = get_class(name), dict(block or {})
        if issubclass(cls, Theory):
            solver_class, solver_options = cls, block
        else:
            speculate = block.pop("speculate", None)
            stage = cls(**block)
    if solver_class is None:
        raise ValueError("the theory block names no Einstein-Boltzmann solver")

    # A likelihood whose nuisances are inputs of the stage reads the stage's outputs, and its nuisances are fitted
    # with the cosmology; the others read the solver's output, and their nuisances are profiled at fixed theory.
    combination = LikelihoodCombination.from_info(likelihood_info)
    on_stage = [like for like in combination.likelihoods if stage is not None and set(like.nuisance_default) & set(stage.inputs)]
    on_solver = [like for like in combination.likelihoods if not any(like is s for s in on_stage)]
    for like in on_stage:
        if set(like.nuisance_default) - set(stage.inputs):
            raise ValueError(f"{type(like).__name__} has nuisances that are inputs of the stage and others that are not")
    stage_likelihood = LikelihoodCombination(*on_stage) if on_stage else None
    likelihood = LikelihoodCombination(*on_solver)
    parameters = Parameters(info["params"], xbox, stage_likelihood.nuisance_prior if on_stage else None)

    if stage is not None:
        if solver_options.get("bbn_type"):
            raise ValueError("with a stage ahead of the solver, leave the solver's bbn_type unset")
        solver_options["bbn_type"] = ""
    theory = solver_class(likelihood=likelihood, **solver_options)
    if hasattr(theory, "check_fixed"):
        theory.check_fixed(parameters.fixed)
    batching = {k: options[k] for k in ("nuisance_maxit", "gn_chunk", "val_chunk", "ad_chunk", "buckets") if k in options}
    return CosmologyObjective(parameters, theory, likelihood, stage=stage, stage_likelihood=stage_likelihood,
                              speculate=speculate, trace=options.get("trace_evals", False), **batching)


def run(info):
    """
    Run the profile or the sampler an input describes.

    Parameters
    ----------
    info : dict
        The input of a run (`baishu.input.load_input`).
    """
    rank, nproc = int(os.environ.get("SLURM_PROCID", 0)), int(os.environ.get("SLURM_NPROCS", 1))
    if rank == 0:
        with open(output_path(info, "input.yaml"), "w") as f:
            yaml.safe_dump(info, f, sort_keys=False)
    objective = build_objective(info)
    if "profile" in info:
        from baishu.profiler import Profiler
        Profiler(objective, info, rank, nproc).run()
    else:
        from baishu.sampler import Posterior, run_sampler
        run_sampler(Posterior(objective), info)
    print(f"task {rank}: done", flush=True)


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(prog="baishu", description="Differentiable parameter estimation.")
    parser.add_argument("input", nargs="+", help="YAML input file(s); later files add to and override earlier ones")
    parser.add_argument("-o", "--output", help="prefix of the output files (overrides the input's)")
    parser.add_argument("-s", "--set", action="append", default=[], metavar="KEY=VALUE",
                        help="set one option, e.g. profile.npts=7 (may be repeated)")
    args = parser.parse_args(argv)
    overrides = list(args.set) + ([f"output={args.output}"] if args.output else [])
    run(load_input(*args.input, overrides=overrides))


if __name__ == "__main__":
    main()
