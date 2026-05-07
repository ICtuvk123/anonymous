# SAPG Training Guide

This note describes how to train SAPG in this repository. SAPG is implemented inside the modified GLUE/scGLUE codebase, so the import path remains `scglue` for compatibility.

## 1. Method Entry Points

- Public SAPG alias: `scglue.models.SAPGModel`
- Compatibility class name: `scglue.models.DisentangledSCGLUEModel`
- Recommended training helper: `scglue.models.fit_SCGLUE(..., model=scglue.models.SAPGModel, ...)`
- Main source files: `scglue/models/scglue.py`, `scglue/models/sc.py`

## 2. Model Behavior

SAPG follows the paper design:

- each modality encoder outputs `z_shared` and `z_private`
- the biological prior graph guides feature embeddings used by `z_shared`
- `z_private` bypasses prior-graph supervision and models modality-specific variation
- adversarial modality alignment uses only `z_shared`
- geometry preservation keeps shared-space distances close to full-latent distances
- cross-modal decoding uses `z_shared`; `z_private` is set to zero because it is not transferable

## 3. Prepare AnnData Inputs

Each modality must be configured before model initialization:

```python
import scglue

scglue.models.configure_dataset(
    rna,
    prob_model="NB",
    use_highly_variable=True,
    use_layer="counts",
    use_rep="X_pca",
    use_batch="batch",
)

scglue.models.configure_dataset(
    atac,
    prob_model="NB",
    use_highly_variable=True,
    use_layer="counts",
    use_rep="X_lsi",
    use_batch="batch",
)
```

The guidance graph must contain every retained feature node. For RNA-ATAC runs, use gene and peak/gene-activity nodes with signed and weighted prior edges. RNA modalities configured as `NB` are automatically upgraded to `ZINB` inside SAPG.

## 4. Recommended Training

```python
import scglue

sapg = scglue.models.fit_SCGLUE(
    {"rna": rna, "atac": atac},
    graph,
    model=scglue.models.SAPGModel,
    init_kws={
        "shared_dim": 32,
        "private_dim": 8,
        "h_depth": 2,
        "h_dim": 256,
        "dropout": 0.2,
        "shared_batches": False,
        "random_seed": 42,
    },
    compile_kws={
        "lam_data": 1.0,
        "beta_shared": 1.5,
        "beta_private": {"rna": 0.5, "atac": 0.5},
        "lam_graph": 0.02,
        "lam_align": 0.05,
        "lam_iso": 0.5,
        "dsc_steps": 1,
        "normalize_u": False,
        "lr": 2e-3,
    },
    fit_kws={
        "directory": "runs/sapg",
        "max_epochs": 200,
        "patience": 40,
        "reduce_lr_patience": 20,
    },
)
```

## 5. Extract Embeddings

```python
z_shared, z_private = sapg.encode_data("rna", rna, return_private=True)
z_atac_shared, z_atac_private = sapg.encode_data("atac", atac, return_private=True)
feature_basis = sapg.encode_graph(graph)
```

Use `z_shared` for cross-modal integration, visualization, clustering, and modality mixing metrics. Use `z_private` only for modality-specific analyses.

## 6. Paper Notation Mapping

| Implementation | Paper notation | Meaning |
| --- | --- | --- |
| `shared_dim` | `K` | shared latent dimension |
| `private_dim` | `H` | private latent dimension |
| `beta_shared` | `beta_shared` | shared KL bottleneck |
| `beta_private` | `beta_private^(m)` | modality-specific private KL bottleneck |
| `lam_graph` | `lambda_graph` | prior graph reconstruction weight |
| `lam_align` | `lambda_adv` | adversarial modality-alignment weight |
| `lam_iso` | `lambda_geo` | geometry-preserving regularization weight |
| `prior_scope="shared"` | localized prior guidance | default SAPG behavior |
| `prior_scope="all"` | prior on all representations | ablation variant |

## 7. Selected Hyperparameters

The paper runs use these main settings:

| Benchmark | `shared_dim` | `private_dim` | `beta_shared` | `beta_private` | `lam_align` | `lam_iso` |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Muto | 32 | 8 | 1.50 | RNA 0.50, ATAC 0.50 | 0.05 | 0.50 |
| Yao | 64 | 16 | 0.75 | RNA 0.10, ATAC 0.50 | 0.02 | 2.00 |
| BMMC | 24 | 8 | 0.50 | RNA 0.25, ATAC 0.50, protein 1.00 | 0.10 | 0.50 |

Use the preset scripts in `train_scripts/disentangled_glue/hparams/` for reproducible command-line runs.

## 8. Common Checks

- If model initialization reports missing graph nodes, ensure all configured features are present in `graph.nodes`.
- If modality mixing is weak, increase `lam_align` cautiously or increase `shared_dim`.
- If biological conservation drops, reduce `lam_align`, increase `lam_iso`, or increase private capacity.
- If private latents absorb too much structure, increase `beta_private`.
- If modality-specific variation is lost, increase `private_dim` or reduce `beta_private`.

## 9. Summary

SAPG should be described as a scope-aware prior-guided model: the prior graph supervises the shared representation, while private latents preserve modality-specific information outside the prior-guided branch.
