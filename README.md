# SAPG

SAPG is a scope-aware prior-guided framework for unpaired single-cell multi-omics integration. It decomposes each cell representation into shared and private latent components, applies signed and weighted biological prior graph guidance only to the shared branch, and leaves private latents available for modality-specific variation.

This repository contains the implementation and experiment scripts for the paper:

> SAPG: Scope-Aware Prior-Guided Integration for Unpaired Single-Cell Multi-Omics Data

## Implementation Note

SAPG is implemented as a modified GLUE/scGLUE codebase. The Python import path remains `scglue` so existing training, evaluation, and serialized-model workflows keep working:

```python
import scglue

model = scglue.models.SAPGModel(...)
```

`scglue.models.SAPGModel` is a public alias for the SAPG implementation class. Existing scripts that use `scglue.models.DisentangledSCGLUEModel` remain valid.

## Repository Layout

```text
.
├── scglue/                         # SAPG implementation, kept under scglue import path
├── train_scripts/SAPG/              # Dataset training entrypoints and best hyperparameter presets
├── eval/                           # Reproduction/evaluation scripts for selected runs
├── experiments/                    # Lightweight experiment helpers
├── BMMC/                           # BMMC preprocessing notebook and helper scripts
├── Muto/                           # Muto preprocessing notebook placeholder
├── Yao/                            # Yao preprocessing notebook placeholder
├── third_party/baselines/           # Optional legacy baseline dependencies
├── env.yaml                        # Conda environment
└── docs/                           # SAPG docs plus archived GLUE compatibility docs
```

The sibling directory `../scMRDR` is treated as a baseline reproduction/archive directory and is not part of the SAPG package.
The `custom/` directory is kept only as a compatibility pointer; its former third-party baseline contents now live under `third_party/baselines/`.

## Method Components

- Shared/private latent decomposition: shared latents capture cross-modal common biology, while private latents preserve modality-specific variation.
- Scope-aware prior guidance: graph-derived feature bases guide only the shared branch.
- Adversarial modality alignment: the modality discriminator sees shared latents only.
- Geometry-preserving regularization: implementation parameter `lam_iso` corresponds to the paper's `lambda_geo`.
- Implementation naming: `lam_align` corresponds to the paper's `lambda_adv`.

## Reproduce Selected Runs

Run from the repository root:

```bash
python eval/run_best_muto.py
python eval/run_best_yao.py
python eval/run_best_bmmc_trimodal.py
```

The `eval/` scripts are the paper-facing reproduction entrypoints: they train the selected configuration, run the corresponding evaluation pipeline, and write outputs under `eval/outputs/` by default. See `eval/README.md` for command-line overrides and output details.

Training-only presets are also available for producing model artifacts and embeddings without running the full evaluation pipeline:

```bash
python train_scripts/SAPG/hparams/train_muto_best.py
python train_scripts/SAPG/hparams/train_yao_best.py
python train_scripts/SAPG/hparams/train_bmmc_best.py
```

## Environment

Create the conda environment and install the package in editable mode:

```bash
conda env create -f env.yaml
conda activate scMRDR
flit install -s
```

The environment name is historical. The SAPG code does not require the `scMRDR` project to be installed as a package, except when explicitly reproducing baseline comparisons.

## Documentation

- SAPG training guide: `docs/sapg_training.rst`
- Detailed SAPG training note: `docs/SAPG_training.md`
- Evaluation guide: `eval/README.md`

Most generated API documentation is inherited from the upstream GLUE project and may still use GLUE/scGLUE terminology for compatibility-level APIs. Legacy GLUE tutorials and development notes are archived under `docs/legacy_glue/`.
