# BMMC Experiment Assets

This directory is kept minimal for SAPG BMMC reproduction.

Kept files:

- `s02_glue.py`: BMMC SAPG training entrypoint used by the evaluation wrappers.
- `s11_hparam_search.py`: helper functions reused by `eval/run_best_bmmc_trimodal.py`.
- `s06_eval.py` and `s09_eval_true_scmrdr.py`: BMMC evaluation helpers used by the reproduction scripts.
- `s01_preprocessing.py`: preprocessing utility retained for rebuilding BMMC artifacts when needed.
- `s01_preprocessing/`, `s11_long_search/preprocessed/`, `.h5ad`, `.gtf`, and mapping files: data and preprocessing artifacts.

Historical search launchers, ablation scripts, RNA-ATAC-only experiments, tmux runners, and Python cache files were removed from this directory.
