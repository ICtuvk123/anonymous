# SAPG Anonymous Submission Notes

This archive contains the SAPG implementation, training entrypoints, evaluation
wrappers, documentation, and environment specification for anonymous review.

- Public method name: SAPG.
- Python import path: `scglue`, retained for compatibility with the modified
  GLUE/scGLUE codebase.
- Public model alias: `scglue.models.SAPGModel`.
- Environment file: `env.yaml`, exported from the local `scMRDR` conda
  environment with the machine-specific `prefix` removed.
- Large generated outputs and local binary datasets are intentionally excluded
  from the anonymous code archive. Dataset download/preprocessing notes are in
  `docs/dataset_preprocessing.md`.

Run the selected reproduction entrypoints from the repository root:

```bash
python eval/run_best_muto.py
python eval/run_best_yao.py
python eval/run_best_bmmc_trimodal.py
```
