"""Differentiable parameter estimation: profile likelihoods by Levenberg-Marquardt on forward-mode Gauss-Newton
curvature, or sampling with blackjax, on JAX CMB, BAO and BBN likelihoods. Run it as `baishu input.yaml`."""
import os
import sys
import threading
import warnings
from pathlib import Path

# equinox runtime errors become NaNs instead of aborting (read by equinox when it is imported): a failed ODE solve is
# then a NaN chi2, which a step test rejects. A vmapped solve needs it: under vmap a lax.cond runs both branches,
# and an error check inside an implicit solver's untaken branch would otherwise raise on discarded values.
os.environ.setdefault("EQX_ON_ERROR", "nan")
if "equinox" in sys.modules and os.environ["EQX_ON_ERROR"] != "nan":
    warnings.warn("baishu expects EQX_ON_ERROR=nan; set it before importing equinox, or import baishu first.")

from jax import monitoring as _monitoring

from .version import __version__

_MOUSE = (Path(__file__).parent / "mouse.txt").read_text()
_mouse_lock = threading.Lock()
_mouse_shown = False


def _print_mouse(event, duration, **kwargs):
    """Print mouse.txt the first time JAX traces a function for compilation in this process."""
    global _mouse_shown
    if event != "/jax/core/compile/jaxpr_trace_duration" or _mouse_shown:
        return
    with _mouse_lock:
        if _mouse_shown:
            return
        _mouse_shown = True
    print(_MOUSE, flush=True)


_monitoring.register_event_duration_secs_listener(_print_mouse)
