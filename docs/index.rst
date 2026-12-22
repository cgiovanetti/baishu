baishu
======

``baishu`` computes frequentist profile likelihoods with ABCMB. Each profiled parameter is fixed at the points of a
grid, and the other parameters and every likelihood nuisance are fitted at each point. All rows of a job move together
by Levenberg-Marquardt on the Gauss-Newton matrix. The derivatives are forward-mode AD through ABCMB and LINX. The
likelihoods (Planck PR3, ACT DR6, P-ACT, SPT-3G D1, DESI DR2 BAO, D/H and Y_p) are written in JAX and read ABCMB's
batched output.

Install with ``pip install baishu``. Add ``baishu[planck]`` for the Planck likelihoods (clipy) and ``baishu[candl]`` for
ACT and SPT (candl).

.. toctree::
   :maxdepth: 2

   driver
   api
