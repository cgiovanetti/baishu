"""CMB likelihoods.

clipy with jax >= 0.12: clipy (0.15) passes the arrays of a clik file to jnp.array as astropy reads them from FITS,
big-endian; jax <= 0.11 byte-swapped them silently, jax 0.12 raises ("Dtype >i8 is not a valid JAX array type").
minicldf.File.__getitem__ is clipy's only FITS read (items() and `in` go through it), so its arrays are converted to
native byte order here, before any likelihood of this package builds a clipy object. No value changes, and an array
that reaches JAX another way still raises instead of being misread."""
try:
    import numpy as _np
    from clipy import minicldf as _minicldf
except ImportError:                     # no clipy: none of its likelihoods can be built anyway
    _minicldf = None

if _minicldf is not None and not getattr(_minicldf.File.__getitem__, "_native_byteorder", False):
    _getitem = _minicldf.File.__getitem__

    def _getitem_native(self, key):
        value = _getitem(self, key)
        if isinstance(value, _np.ndarray) and not value.dtype.isnative:
            value = value.astype(value.dtype.newbyteorder("="))
        return value

    _getitem_native._native_byteorder = True
    _minicldf.File.__getitem__ = _getitem_native
