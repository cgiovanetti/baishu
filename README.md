# baishu

Differentiable parameter estimation.

Pardon our appearance while we get this space ready.

## Quickstart
Things will change rapidly here!

1. Set up `baishu/likelihoods/paths.yaml`.
2. Write an input file, or combine the [examples](https://github.com/cgiovanetti/baishu/tree/main/configs): a model
   (`configs/models`) and a data set (`configs/data`). A run is fully described by its YAML:
   ```yaml
   theory:
     abcmb: {lensing: true, nonlinear: halofit, user_species: [MassiveNeutrino]}
     linx: {reaction_net: key_recommended}        # optional: BBN ahead of the Boltzmann solver
   likelihood:
     cmb.Planck.PR3.highl_TTTEEE:
     cmb.Planck.PR3.lowl_TT:
     cmb.Planck.PR3.lowl_EE:
     cmb.Planck.PR3.lensing:
     bbn.Cooke_DH:
     bbn.LBT_Yp:
   params:
     h: {ref: 0.6736, scale: 0.0054}                # fitted
     ln10As: {ref: 3.044, scale: 0.014, drop: true}
     A_s: {value: "lambda ln10As: jnp.exp(ln10As) / 1e10"}
     TCMB0: 2.34865418e-4                           # fixed
     # ...
   profile:                                         # or `sampler:` for blackjax
     pois: [h]
     npts: 7
   output: chains/lcdm_planck
   ```
3. Run it:
   ```
   baishu configs/models/lcdm_bbn.yaml configs/data/planck.yaml -o chains/lcdm_planck
   ```
   Later files add to and override earlier ones, and `-s profile.npts=7` sets a single option. For a small test,
   pick the parameters of interest and the number of points, e.g. `-s profile.pois=[h] -s profile.npts=7`; turn
   multistarting off with `-s profile.ms_k=0`.
4. On a cluster, one task per node: on Perlmutter, `srun -N 1 -n 1 --gpus-per-node=4 -c 64 baishu ...`. Generally a
   full Planck profile fits on 2 40GB A100 GPUs. With several tasks, `profile.poi_slice: true` gives each its own
   parameters of interest (usually at most 4 per node for Planck and 2 for SPT+ACT+Planck).

For ABCMB, set `theory.abcmb.ksets` to a sparse k design; without it the dense k grid is used, ~2x slower. Set
`JAX_COMPILATION_CACHE_DIR` to keep compiled programs between runs.

Every option of the `profile` block is listed with its default in `baishu/input.py`. Each profiled parameter gets
`<output>.<name>.npz` and `.png`; a run resumes from its checkpoints under the same output prefix.

Any differentiable function can be profiled or sampled the same way, without a Boltzmann solver:

```python
from baishu.input import update_info
from baishu.objective import FunctionObjective
from baishu.parameters import Parameters
from baishu.profiler import Profiler

info = update_info({"params": {"a": {"ref": 0.0, "scale": 1.0}, "b": {"ref": 0.0, "scale": 1.0}},
                    "profile": {"pois": ["a"]}, "output": "out/toy"})
objective = FunctionObjective(Parameters(info["params"]), lambda p: (p["a"] - p["b"]) ** 2 + p["b"] ** 2)
Profiler(objective, info).run()
```
