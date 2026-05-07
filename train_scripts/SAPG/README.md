# SAPG Training Scripts

These scripts train SAPG on the three benchmarks used in the paper:

- `train_muto.py`: standard two-omics Muto RNA + ATAC benchmark
- `train_yao.py`: large-scale two-omics Yao RNA + ATAC benchmark
- `train_bmmc.py`: triple-omics BMMC RNA + ATAC + protein benchmark

The implementation is kept under the historical `scglue` import path. Public-facing method text should use SAPG; existing code may still refer to `DisentangledSCGLUEModel`.

## Core Workflow

Shared logic lives in `common.py`:

- preprocessing and feature de-duplication
- HVG, PCA, and LSI preparation
- signed/weighted guidance graph construction
- SAPG model training through `scglue.models.SAPGModel`
- shared/private embedding export

## Run Examples

Run from the repository root:

```bash
python train_scripts/SAPG/train_bmmc.py --cpu-only
python train_scripts/SAPG/train_muto.py --cpu-only
python train_scripts/SAPG/train_yao.py --cpu-only
```

If `bedtools` is not on `PATH`, pass it explicitly:

```bash
python train_scripts/SAPG/train_muto.py \
  --bedtools-path /path/to/bedtools
```

## Outputs

Dataset-specific results are written under:

- `BMMC/disentangled_glue_runs/`
- `Muto/disentangled_glue_runs/`
- `Yao/disentangled_glue_runs/`

Typical outputs:

- `preprocessed/*.h5ad`
- `preprocessed/guidance.graphml.gz`
- `fit/pretrain/` and `fit/fine-tune/`
- `disentangled_glue.dill`
- `embeddings/*_shared.npy`
- `embeddings/*_private.npy`
- `embeddings/combined_shared.npy`
- `embeddings/combined_private.npy`

Output directory names retain `disentangled_glue` for compatibility with existing result paths.

## Best Hyperparameter Presets

Preset launchers live in `hparams/`. These are training-only presets for
model artifacts and embeddings. Use `eval/run_best_*.py` for paper-facing
training plus evaluation reproduction.

```bash
python train_scripts/SAPG/hparams/train_muto_best.py
python train_scripts/SAPG/hparams/train_yao_best.py
python train_scripts/SAPG/hparams/train_bmmc_best.py
```

Implementation-to-paper notation:

| Implementation tag | Meaning | Paper notation |
| --- | --- | --- |
| `sd`, `shared_dim` | shared latent dimension | `K` |
| `pd`, `private_dim` | private latent dimension | `H` |
| `bs`, `beta_shared` | shared KL weight | `beta_shared` |
| `bpr/bpa/bpp` | RNA/ATAC/protein private KL weights | `beta_private^(m)` |
| `la`, `lam_align` | adversarial modality alignment | `lambda_adv` |
| `li`, `lam_iso` | geometry-preserving regularization | `lambda_geo` |
| `lam_graph` | prior graph reconstruction weight | `lambda_graph` |

## Parallel Launch

The tmux launcher is `launchers/launch_parallel_hparam_tmux.sh`.

Default behavior:

- BMMC on `GPU 0`
- Muto on `GPU 1`
- Yao on `GPU 2`
- conda environment name `scMRDR` for historical compatibility
- logs under `logs/*.log`

```bash
bash train_scripts/SAPG/launchers/launch_parallel_hparam_tmux.sh
```

Override environment or GPUs:

```bash
CONDA_ENV_NAME=my_env GPU_BMMC=3 GPU_MUTO=4 GPU_YAO=5 \
  bash train_scripts/SAPG/launchers/launch_parallel_hparam_tmux.sh
```

Runtime self-check:

```bash
bash train_scripts/SAPG/launchers/check_runtime_env.sh scMRDR
```
