Installation Guide
==================

************
Main package
************

SAPG is implemented under the historical ``scglue`` import path. For this
repository, install from the local checkout so the SAPG modifications are used.

.. code-block:: bash
    :linenos:

    conda env create -f env.yaml
    conda activate scMRDR
    flit install -s

The environment name ``scMRDR`` is historical and is kept for compatibility with
existing experiment scripts.

The upstream ``scglue`` package can also be installed via conda using one of the
following commands, but that will not include the SAPG changes in this
repository:

.. code-block:: bash
    :linenos:

    conda install -c conda-forge -c bioconda scglue  # CPU only
    conda install -c conda-forge -c bioconda scglue pytorch-gpu  # With GPU support

Or, it can also be installed via pip:

.. code-block:: bash
    :linenos:

    pip install scglue

.. note::
    To avoid potential dependency conflicts, installing within a
    `conda environment <https://conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html>`__
    is recommended.


*********************
Optional dependencies
*********************

Some functions in the ``scglue`` package use metacell aggregation via k-Means clustering,
which can receive significant speed up with the `faiss <https://github.com/facebookresearch/faiss>`__ package.

You may install ``faiss`` following the official `guide <https://github.com/facebookresearch/faiss/blob/main/INSTALL.md>`__.

Now you are all set. Proceed to `SAPG training <sapg_training.rst>`__ for the
paper-facing workflow, or `legacy GLUE documentation <legacy_glue.rst>`__ for
inherited compatibility references.
