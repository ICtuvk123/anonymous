SAPG Training
=============

SAPG is implemented under the historical ``scglue`` import path. Use
``scglue.models.SAPGModel`` for paper-facing code examples and
``scglue.models.DisentangledSCGLUEModel`` only when maintaining old scripts.

Core behavior:

* shared/private latent decomposition
* biological prior graph guidance localized to the shared branch
* adversarial modality alignment on shared latents
* geometry preservation through ``lam_iso`` / ``lambda_geo``

Implementation-to-paper notation:

.. list-table::
   :header-rows: 1

   * - Implementation
     - Paper notation
   * - ``shared_dim``
     - ``K``
   * - ``private_dim``
     - ``H``
   * - ``lam_align``
     - ``lambda_adv``
   * - ``lam_iso``
     - ``lambda_geo``
   * - ``beta_private``
     - ``beta_private^(m)``

The full Markdown training note is kept at ``docs/SAPG_training.md``.
