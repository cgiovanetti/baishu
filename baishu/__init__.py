"""Frequentist profile likelihoods with ABCMB: Levenberg-Marquardt on forward-mode Gauss-Newton curvature, with JAX
CMB, BAO and BBN likelihoods. The driver is profile_prod.py (run it as a script; its docstring lists the knobs)."""
import threading
from pathlib import Path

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
