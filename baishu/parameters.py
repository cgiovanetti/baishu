"""The parameters of a run: fitted, fixed and derived.

The `params` block of an input file gives one entry per parameter:

    params:
      h: {ref: 0.6736, scale: 0.0054}                          # fitted
      omega_b: {ref: 0.02237, scale: 0.00015, bounds: [0.0, null]}
      ln10As: {ref: 3.044, scale: 0.014, drop: true}           # fitted, not passed to the theory
      A_s: {value: "lambda ln10As: jnp.exp(ln10As) / 1e10"}    # derived from other parameters
      TCMB0: 2.34865418e-4                                     # fixed

Options of a fitted parameter:

    ref         starting value, and the origin of its scaled coordinate
    scale       unit of its scaled coordinate x = (value - ref) / scale: about one standard deviation
    grid_scale  unit of its profile grid (default: scale)
    grid        [lo, hi]: span of its profile grid, in place of ref +- nsig grid_scale
    grid_2d     [lo, hi, n] or {values: [...]}: its axis of a 2D profile
    bounds      [lo, hi], null = open: physical limits
    box         [lo, hi] in scaled coordinates, null = the default: the optimizer's box (inside the bounds)
    limit       "lower" or "upper": always report its interval as a one-sided limit
    drop        do not pass it to the theory (an argument of a derived parameter)
"""
import equinox as eqx
import numpy as np

from baishu.input import as_function

FITTED_OPTIONS = {"ref", "scale", "grid_scale", "grid", "grid_2d", "bounds", "box", "limit", "drop"}


class Parameters(eqx.Module):
    """
    The parameters of a run.

    The fitted parameters form a vector theta (D,), in the order of `names`. The optimizer works in the scaled
    coordinates x = (theta - ref) / scale.

    Attributes
    ----------
    names : tuple of str
        The fitted parameters.
    ref : numpy.ndarray
        (D,) reference point.
    scale : numpy.ndarray
        (D,) scales.
    grid_scale : numpy.ndarray
        (D,) units of the profile grids.
    lo, hi : numpy.ndarray
        (D,) physical bounds (-+inf where open).
    box_lo, box_hi : numpy.ndarray
        (D,) the optimizer's box in scaled coordinates.
    fixed : dict
        Value of each fixed parameter.
    derived : tuple
        (name, argument names, function) of each derived parameter.
    drop : tuple of str
        Fitted parameters that are not passed to the theory.
    nuisances : tuple of str
        Fitted parameters that are likelihood nuisances, added by `with_nuisances`.
    grid : dict
        Fixed span (lo, hi) of the profile grid of the parameters that give one.
    grid_2d : dict
        2D-profile axis of the parameters that give one.
    limits : dict
        "lower" or "upper" for the parameters always reported as a limit.
    """
    names : tuple
    ref : np.ndarray
    scale : np.ndarray
    grid_scale : np.ndarray
    lo : np.ndarray
    hi : np.ndarray
    box_lo : np.ndarray
    box_hi : np.ndarray
    fixed : dict
    derived : tuple = eqx.field(static=True)
    drop : tuple
    nuisances : tuple
    grid : dict
    grid_2d : dict
    limits : dict

    def __init__(self, info, xbox=5.0, nuisances=None):
        """
        Parameters
        ----------
        info : dict
            The `params` block of an input file.
        xbox : float, optional
            Half-width of the default box, in scaled coordinates. Default is 5.
        nuisances : dict, optional
            Likelihood nuisances to fit with the parameters, name -> Gaussian prior (mean, sigma). One that is
            not in `info` starts at its prior mean; all take their prior sigma as scale.
        """
        fitted, fixed, derived = {}, {}, []
        for name, entry in info.items():
            if isinstance(entry, dict) and "value" in entry:
                entry = entry["value"]
            if isinstance(entry, dict):
                if not {"ref", "scale"} <= set(entry) or set(entry) - FITTED_OPTIONS:
                    raise ValueError(f"parameter {name}: a fitted parameter needs ref and scale, and takes only "
                                     f"{sorted(FITTED_OPTIONS)}; got {sorted(entry)}")
                fitted[name] = dict(entry)
            elif isinstance(entry, str):
                fn = as_function(entry)
                derived.append((name, fn.__code__.co_varnames[:fn.__code__.co_argcount], fn))
            else:
                fixed[name] = float(entry)
        nuisances = {k: v for k, v in (nuisances or {}).items() if k not in fixed}
        for name, (mean, sigma) in nuisances.items():
            fitted[name] = {"ref": mean} | fitted.get(name, {}) | {"scale": sigma, "grid_scale": sigma}

        open_end = lambda pair, k, default: default if pair is None or pair[k] is None else float(pair[k])
        self.names = tuple(fitted)
        entries = list(fitted.values())
        self.ref = np.array([e["ref"] for e in entries], float)
        self.scale = np.array([e["scale"] for e in entries], float)
        self.grid_scale = np.array([e.get("grid_scale", e["scale"]) for e in entries], float)
        self.lo = np.array([open_end(e.get("bounds"), 0, -np.inf) for e in entries])
        self.hi = np.array([open_end(e.get("bounds"), 1, np.inf) for e in entries])
        self.box_lo = np.array([open_end(e.get("box"), 0, -xbox) for e in entries])
        self.box_hi = np.array([open_end(e.get("box"), 1, xbox) for e in entries])
        self.fixed = fixed
        self.derived = tuple(derived)
        self.drop = tuple(k for k, e in fitted.items() if e.get("drop", False))
        self.nuisances = tuple(nuisances)
        self.grid = {k: tuple(map(float, e["grid"])) for k, e in fitted.items() if e.get("grid") is not None}
        self.grid_2d = {k: e["grid_2d"] for k, e in fitted.items() if e.get("grid_2d") is not None}
        self.limits = {k: e["limit"] for k, e in fitted.items() if e.get("limit") is not None}

        if set(self.limits.values()) - {"lower", "upper"}:
            raise ValueError(f"a parameter's limit must be 'lower' or 'upper', got {self.limits}")
        outside = [k for i, k in enumerate(self.names) if not self.lo[i] <= self.ref[i] <= self.hi[i]]
        if outside:
            raise ValueError(f"ref outside the bounds for {outside}")
        if not ((self.box_lo <= 0) & (self.box_hi >= 0) & (self.box_lo < self.box_hi)).all():
            raise ValueError(f"each box must contain 0 (the parameter's ref): "
                             f"{dict(zip(self.names, zip(self.box_lo, self.box_hi)))}")

    def __len__(self):
        return len(self.names)

    def index(self, name):
        """Position of a fitted parameter in theta."""
        return self.names.index(name)

    def to_dict(self, values):
        """
        The theory's parameters from values of fitted parameters.

        Parameters
        ----------
        values : dict
            Fitted parameter -> value. Parameters left out are not passed on, and a derived parameter is
            computed only if all its arguments are known.

        Returns
        -------
        dict
            The fixed parameters, the given ones that are not dropped, and the derived ones.
        """
        params = {**self.fixed, **values}
        for name, args, fn in self.derived:
            if all(a in params for a in args):
                params[name] = fn(*(params[a] for a in args))
        return {k: v for k, v in params.items() if k not in self.drop}

    def theta(self, base, free, x):
        """
        The physical points of rows.

        Parameters
        ----------
        base : array
            (N, D) physical points holding each row's fixed coordinates.
        free : array
            (N, P) indices of each row's free coordinates.
        x : array
            (N, P) scaled values of the free coordinates.

        Returns
        -------
        numpy.ndarray
            (N, D) physical points.
        """
        theta = np.array(base, float)
        rows = np.arange(len(theta))[:, None]
        theta[rows, free] = self.ref[free] + self.scale[free] * np.asarray(x, float)
        return theta

    def physical_box(self, free):
        """(lo, hi) of the physical bounds of coordinates `free`, in scaled coordinates (-+inf where open)."""
        return (self.lo[free] - self.ref[free]) / self.scale[free], (self.hi[free] - self.ref[free]) / self.scale[free]

    def scaled_box(self, free):
        """(lo, hi) of the optimizer's box of coordinates `free`, in scaled coordinates: the parameter's box
        inside its physical bounds."""
        lo, hi = self.physical_box(free)
        return np.maximum(lo, self.box_lo[free]), np.minimum(hi, self.box_hi[free])


class ParameterMap(eqx.Module):
    """
    Maps a vector to the theory's parameter dict, as a function JAX can transform.

    Attributes
    ----------
    parameters : Parameters
        The parameters of the run.
    names : tuple of str
        Name of each entry of the vector: fitted parameters, or further inputs of the theory.
    exclude : tuple of str
        Entries that are not passed on.
    """
    parameters : Parameters
    names : tuple
    exclude : tuple = ()

    def __call__(self, u):
        return self.parameters.to_dict({name: u[k] for k, name in enumerate(self.names) if name not in self.exclude})
