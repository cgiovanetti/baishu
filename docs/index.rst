baishu
======

``baishu`` is differentiable parameter estimation for cosmology. Its main tool is the frequentist profile likelihood:
each profiled parameter is fixed at the points of a grid, and the other parameters and every likelihood nuisance are
fitted at each point. All rows of a job move together by Levenberg-Marquardt on the Gauss-Newton matrix, with
forward-mode derivatives through the Einstein-Boltzmann solver (ABCMB) and, optionally, LINX. The same input can be
sampled with blackjax instead. The likelihoods (Planck PR3, ACT DR6, P-ACT, SPT-3G D1, DESI DR2 BAO, D/H and Y_p)
are written in JAX.

Install with ``pip install baishu``. Add ``baishu[planck]`` for the Planck likelihoods (clipy) and ``baishu[candl]`` for
ACT and SPT (candl).

.. toctree::
   :maxdepth: 2

   driver
   api
