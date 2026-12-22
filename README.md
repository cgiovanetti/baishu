# baishu

Differentiable parameter estimation.

Pardon our appearance while we get this space ready.

## Quickstart
things will change rapidly here!
1. set up `baishu/likelihoods/paths`
2. `export PA_CONFIG=path/to/config.py` with a [valid config](https://github.com/cgiovanetti/baishu/tree/main/configs)
3. `export PA_COMBO=` `planck`, `planck_desi`, `spa`, `spa_desi`, or `pliklite` are currently supported
4. Set `export KGRID=path/to/ABCMB/kgrid` to the desired kgrid.  Leaving this unset will use the ABCMB dense k grid, ~2x slower.
5. Set your output directory, `export PA_OUTDIR=path/to/outdir`
6. For a small test, set your parameters of interest and number of points, e.g. `export PA_POIS=h PA_NPTS=7`.  Unset these environment variables for a full run.
7. Turn multistarting on or off with `export PA_MS_K=0` (or nonzero)
8. Run on a cluster!  On Perlmutter to run on one node, you want `srun -N 1 -n 1 --gpus-per-node=4 -c 64 python -u baishu/profile_prod.py` after setting these vars.  Generally we can fit a full Planck profile on 2 40GB A100 GPUs.

Other useful environment vars are `PA_POI_SLICE` (number of parameters per node for multi-node runs, usually max 4 for Planck and max 2 for SPA)
