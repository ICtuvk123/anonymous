Welcome to SAPG's documentation!
================================

.. image:: _static/icon.svg
   :width: 140
   :alt: SAPG icon
   :align: right

SAPG is a scope-aware prior-guided framework for unpaired single-cell multi-omics integration. The implementation is kept under the ``scglue`` import path for compatibility with the upstream GLUE codebase and existing experiment scripts.

SAPG decomposes each cell representation into shared and private latent components. The signed and weighted biological prior graph guides only the shared branch, while private latents preserve modality-specific variation.

The API documentation below still contains inherited GLUE/scGLUE names where compatibility requires them. For SAPG-specific training notes, see `SAPG training <sapg_training.rst>`__.

To get started with the compatibility package, check out the `installation guide <install.rst>`__ and the SAPG training guide.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   install
   sapg_training
   api
   legacy_glue

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
