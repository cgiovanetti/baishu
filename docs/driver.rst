Running baishu
==============

A run is described by one YAML input file, or by several that are merged::

    baishu model.yaml data.yaml -o chains/run -s profile.npts=7

.. automodule:: baishu.input
   :no-members:

The parameters
--------------

.. automodule:: baishu.parameters
   :no-members:

Profile options
---------------

The options of the ``profile`` block and their defaults:

.. literalinclude:: ../baishu/input.py
   :pyobject: load_profile_specs
   :language: python

Sampler options
---------------

.. literalinclude:: ../baishu/input.py
   :pyobject: load_sampler_specs
   :language: python
