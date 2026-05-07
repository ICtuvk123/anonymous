# Third-Party Baseline Dependencies

This directory contains optional third-party code and packaged dependencies for
legacy baseline reproduction. These files are not used by the SAPG model,
training objective, or selected SAPG evaluation scripts.

Contents:

- `Seurat_4.0.2.tar.gz`: modified Seurat package used by inherited GLUE-style
  baseline workflows.
- `pamona/`: local Pamona baseline implementation.
- `2020_mmdma_pytorch/`: local MMD-MA baseline implementation.
- `pack.sh`: helper script inherited from the upstream GLUE repository.
- `legacy_Rprofile`: archived root `.Rprofile` with packrat and R plotting
  helpers. It is not loaded by default because it can interfere with normal R
  sessions when the root-level `packrat/` directory is absent.

Keep this directory only if you need to reproduce legacy baseline comparisons.
