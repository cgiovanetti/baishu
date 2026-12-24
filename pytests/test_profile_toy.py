"""An end-to-end profile of a toy objective, and the branch seeding where the first pass changes basin. CPU.

The toy: parameter of interest a, two wells in b at -+BETA, the b > 0 well (H) lower for a > -0.114. Its depth fades
below a = A_F: there the warm rows, started in it, roll into the other well (L); above A_F they stay in H, also at
a = -0.6 and -0.3, where L is lower by ~2.3 and ~0.8. With no spread starts nothing else ever reaches L at those two
points.
  1. br_jump = 0: the profile is wrong by > 0.5 at a = -0.6 and -0.3, and the basin change is reported;
  2. br_jump = 1: the warm rows' change of basin seeds both basins, and the profile matches the exact one (< 2e-3).
"""
import jax.numpy as jnp
import numpy as np
import pytest

from baishu.input import update_info
from baishu.objective import FunctionObjective
from baishu.parameters import Parameters
from baishu.profiler import Profiler
from baishu.sampler import Posterior

DELTA, H_L, H_H, W, BETA, DOFF, K, A_F, TAU, BC, C0 = 1.1, 1.6, 1.6, 1.0, 3.0, 0.5, 0.02, -0.8, 0.1, 20.0, 0.3


def chi2_ab(a, b, xp):
    hh = H_H / (1.0 + xp.exp(-(a - A_F) / TAU))
    return ((a - DELTA * xp.tanh(b)) ** 2 - H_L * xp.exp(-(b + BETA) ** 2 / (2 * W ** 2))
            - hh * xp.exp(-(b - BETA) ** 2 / (2 * W ** 2)) + DOFF * (1.0 - xp.tanh(b)) / 2 + K * b ** 2)


def chi2(params):
    return chi2_ab(params["a"], params["b"], jnp) + BC * (params["c"] - C0) ** 2


def profile_exact(a, b=np.linspace(-9.0, 9.0, 180001)):
    return chi2_ab(np.atleast_1d(a)[:, None], b[None, :], np).min(1)


PARAMS = {"a": {"ref": 0.0, "scale": 1.0}, "b": {"ref": BETA, "scale": 1.0}, "c": {"ref": C0, "scale": 0.3}}


def run(tmp_path, **options):
    info = update_info({"params": PARAMS, "output": str(tmp_path / "toy"),
                        "profile": {"pois": ["a"], "npts": 21, "nsig": 3.0, "xbox": 10, "ms_k": 0, **options}})
    objective = FunctionObjective(Parameters(info["params"], info["profile"]["xbox"]), chi2)
    Profiler(objective, info).run()
    return np.load(str(tmp_path / "toy.a.npz"))


def test_basin_change(tmp_path, capsys):
    old = run(tmp_path / "old", br_jump=0)
    assert "** BASIN CHANGE" in capsys.readouterr().out and len(old["basin_change"]) > 0
    new = run(tmp_path / "new", br_jump=1)
    grid = old["poi_grid"]
    exact = profile_exact(grid)
    missed = [np.isclose(grid, a).argmax() for a in (-0.6, -0.3)]
    assert (old["chi2"][missed] - exact[missed] > 0.5).all()
    assert np.abs(new["chi2"] - exact).max() < 2e-3


def test_multistart_and_resume(tmp_path):
    first = run(tmp_path, ms_k=3, warm_lr=True, mle_prepass=True)
    assert np.abs(first["chi2"] - profile_exact(first["poi_grid"])).max() < 2e-3
    assert first["converged"].all()
    again = run(tmp_path, ms_k=3, warm_lr=True, mle_prepass=True)      # finished: skipped, the file is untouched
    np.testing.assert_array_equal(first["chi2"], again["chi2"])


def test_2d(tmp_path):
    info = update_info({"params": PARAMS, "output": str(tmp_path / "toy"),
                        "profile": {"poi_2d": ["a", "b"], "npts_2d": 5, "xbox": 10, "warm_lr": True}})
    objective = FunctionObjective(Parameters(info["params"], 10), chi2)
    Profiler(objective, info).run()
    out = np.load(str(tmp_path / "toy.2d.a.b.npz"))
    A, B = np.meshgrid(out["grid_a"], out["grid_b"], indexing="ij")
    np.testing.assert_allclose(out["chi2"], chi2_ab(A, B, np), atol=1e-6)        # c profiled to C0


def test_posterior():
    objective = FunctionObjective(Parameters(PARAMS), chi2)
    posterior = Posterior(objective)
    z = jnp.array([0.2, -0.1, 0.3])
    assert np.isclose(float(posterior(z)), -0.5 * float(chi2(dict(zip("abc", posterior.physical(z))))))
    assert not np.isfinite(float(Posterior(FunctionObjective(Parameters(PARAMS | {"a": {"ref": 0.0, "scale": 1.0,
                                 "bounds": [-0.1, 0.1]}}), chi2))(z)))


def test_blackjax(tmp_path):
    pytest.importorskip("blackjax")
    from baishu.sampler import run_sampler
    params = {"x": {"ref": 0.0, "scale": 1.0}, "y": {"ref": 1.0, "scale": 2.0}}
    objective = FunctionObjective(Parameters(params), lambda p: p["x"] ** 2 + ((p["y"] - 1.0) / 2.0) ** 2)
    info = update_info({"params": params, "output": str(tmp_path / "gauss"),
                        "sampler": {"num_warmup": 300, "num_samples": 1000, "num_chains": 2}})
    samples = run_sampler(Posterior(objective), info)["samples"].reshape(-1, 2)
    assert np.allclose(samples.mean(0), [0.0, 1.0], atol=0.2) and np.allclose(samples.std(0), [1.0, 2.0], rtol=0.2)
