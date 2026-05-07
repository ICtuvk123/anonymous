#!/usr/bin/env python
"""
Unified random hyperparameter search helper for SAPG on BMMC.

Searches over all model hyperparameters (shared_dim, private_dim, beta_shared,
lam_iso, lam_align, beta_private_*) and support-mode hyperparameters
(align_support_k, align_support_strategy, align_support_min_weight) jointly.
Mode (baseline vs support) is also a searchable parameter.

Multi-GPU: launch one process per GPU with --gpu-id 0..N-1 --n-gpus N.
Each worker picks up trials where trial_id % n_gpus == gpu_id.

Example (4 GPUs, 80 trials):
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python s11_hparam_search.py \\
      --rna RNA_counts_qc_sampled.h5ad \\
      --atac ATAC_counts_qc_sampled.h5ad \\
      --prot protein_counts_qc_sampled.h5ad \\
      --gtf gencode.v38.chr_patch_hapl_scaff.annotation.gtf \\
      --protein-gene-map s01_preprocessing/protein_gene_map.tsv \\
      --preprocessed-dir s11_long_search/preprocessed \\
      --output-dir s11_hparam_search \\
      --n-trials 80 --n-gpus 4 --gpu-id $i --resume &
  done
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scib_metrics
from scib_metrics.nearest_neighbors import pynndescent

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scglue.metrics import (
    avg_silhouette_width,
    avg_silhouette_width_batch,
    graph_connectivity,
    mean_average_precision,
    normalized_mutual_info,
    seurat_alignment_score,
)

# ---------------------------------------------------------------------------
# Search space definition
# ---------------------------------------------------------------------------

SEARCH_SPACE: dict[str, list] = {
    "mode":                    ["baseline", "support"],
    "shared_dim":              [24, 30, 48],
    "private_dim":             [4, 8, 16],
    "beta_shared":             [0.5, 0.75, 1.0, 1.25, 1.5],
    "lam_iso":                 [0.5, 1.0, 2.0],
    "lam_align":               [0.03, 0.05, 0.10, 0.20, 0.30, 0.50],
    "beta_private_rna":        [0.25, 0.5, 1.0],
    "beta_private_atac":       [0.25, 0.5, 1.0],
    "beta_private_prot":       [0.25, 0.5, 1.0],
    # support-mode params (ignored when mode == "baseline")
    "align_support_k":         [10, 15, 20, 30],
    "align_support_strategy":  ["soft", "hard"],
    "align_support_min_weight":[0.01, 0.05, 0.10, 0.20],
}


def sample_config(rng: np.random.Generator, trial_id: int) -> dict:
    cfg: dict = {"trial_id": trial_id}
    for key, choices in SEARCH_SPACE.items():
        cfg[key] = choices[rng.integers(len(choices))]
    return cfg


def generate_trials(n_trials: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [sample_config(rng, i) for i in range(n_trials)]


def filter_trials_by_mode(trials: list[dict], mode_filter: str) -> list[dict]:
    if mode_filter == "all":
        return trials
    kept = [cfg for cfg in trials if cfg["mode"] == mode_filter]
    out = []
    for trial_id, cfg in enumerate(kept):
        item = dict(cfg)
        item["trial_id"] = trial_id
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rna",  required=True)
    p.add_argument("--atac", required=True)
    p.add_argument("--prot", required=True)
    p.add_argument("--gtf",  required=True)
    p.add_argument("--protein-gene-map", default=None)
    p.add_argument("--bedtools", default=None)
    p.add_argument(
        "--feature-aligned",
        default=os.fspath(
            Path(__file__).resolve().parent / "s01_preprocessing" / "feature_aligned_sampled.h5ad"
        ),
        help="Shared baseline used for Benchmarker2-style evaluation",
    )
    p.add_argument("--preprocessed-dir", default=None,
                   help="Reuse existing preprocessing (skips preprocess step)")
    p.add_argument("--output-dir", default="s11_hparam_search")
    p.add_argument("--batch-key",     default="batch")
    p.add_argument("--cell-type-key", default="celltype")
    p.add_argument("--domain-key",    default="domain")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--n-trials", type=int, default=200)
    p.add_argument(
        "--mode-filter",
        choices=["all", "baseline", "support"],
        default="all",
        help="Optionally restrict search trials to a single mode.",
    )
    p.add_argument("--seed",    type=int, default=42)
    p.add_argument("--random-seed", type=int, default=42,
                   help="Training random seed passed through to s02_glue.py")
    p.add_argument("--n-gpus",  type=int, default=1)
    p.add_argument("--gpu-id",  type=int, default=0)
    p.add_argument("--resume",  action="store_true",
                   help="Skip runs that already have metrics.json")
    p.add_argument("--benchmarker-eval", action="store_true",
                   help="Run Benchmarker2 evaluation instead of quick search-style metrics")
    p.add_argument("--cleanup-artifacts", action="store_true",
                   help="Delete heavy training artifacts after metrics.json is written")
    p.add_argument("--dry-run", action="store_true",
                   help="Print configs without running anything")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def trial_name(cfg: dict) -> str:
    sup = ""
    if cfg["mode"] == "support":
        sup = (
            f"_sk{cfg['align_support_k']}"
            f"_{cfg['align_support_strategy'][0]}"
            f"_mw{cfg['align_support_min_weight']}"
        )
    return (
        f"{cfg['mode']}_t{cfg['trial_id']:04d}"
        f"_sd{cfg['shared_dim']}"
        f"_pd{cfg['private_dim']}"
        f"_bs{cfg['beta_shared']}"
        f"_li{cfg['lam_iso']}"
        f"_la{cfg['lam_align']}"
        f"_bpr{cfg['beta_private_rna']}"
        f"_bpa{cfg['beta_private_atac']}"
        f"_bpp{cfg['beta_private_prot']}"
        f"{sup}"
    )


PREPROCESS_FILES = ("rna_pp.h5ad", "atac_pp.h5ad", "prot_pp.h5ad", "guidance.graphml.gz")


def _preprocess_ready(preprocess_dir: Path) -> bool:
    for name in PREPROCESS_FILES:
        path = preprocess_dir / name
        if not path.exists():
            return False
    try:
        for name in ("rna_pp.h5ad", "atac_pp.h5ad", "prot_pp.h5ad"):
            with h5py.File(preprocess_dir / name, "r") as f:
                f["/"].attrs.keys()
    except Exception:
        return False
    return True


def preprocess_once(args: argparse.Namespace, preprocess_dir: Path) -> bool:
    if _preprocess_ready(preprocess_dir):
        print(f"Reusing shared preprocessing from {preprocess_dir}")
        return True

    preprocess_dir.mkdir(parents=True, exist_ok=True)
    lock_path = preprocess_dir / ".preprocess.lock"
    fail_path = preprocess_dir / ".preprocess.failed"

    while True:
        if _preprocess_ready(preprocess_dir):
            print(f"Reusing shared preprocessing from {preprocess_dir}")
            return True

        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            print(f"Waiting for shared preprocessing in {preprocess_dir} ...")
            while lock_path.exists():
                if _preprocess_ready(preprocess_dir):
                    print(f"Reusing shared preprocessing from {preprocess_dir}")
                    return True
                if fail_path.exists():
                    print(f"ERROR: shared preprocessing failed; see {fail_path}")
                    return False
                time.sleep(5)
            continue

        with os.fdopen(fd, "w") as fh:
            fh.write(f"{os.getpid()}\n")

        try:
            if _preprocess_ready(preprocess_dir):
                print(f"Reusing shared preprocessing from {preprocess_dir}")
                return True

            if fail_path.exists():
                fail_path.unlink()

            cmd = [
                sys.executable,
                str(Path(__file__).parent / "s02_glue.py"),
                "--rna",  args.rna,
                "--atac", args.atac,
                "--prot", args.prot,
                "--gtf",  args.gtf,
                "--output-dir", str(preprocess_dir),
                "--preprocess-only",
            ]
            if args.protein_gene_map:
                cmd += ["--protein-gene-map", args.protein_gene_map]
            if args.bedtools:
                cmd += ["--bedtools", args.bedtools]
            subprocess.check_call(cmd)
        except subprocess.CalledProcessError as exc:
            fail_path.write_text(f"preprocessing failed with exit {exc.returncode}\n")
            print(f"ERROR: preprocessing failed (exit {exc.returncode})")
            return False
        finally:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass

        if _preprocess_ready(preprocess_dir):
            return True

        fail_path.write_text("preprocessing finished without all expected readable files\n")
        print(f"ERROR: incomplete shared preprocessing output in {preprocess_dir}")
        return False


def train_one(cfg: dict, args: argparse.Namespace,
              run_dir: Path, preprocess_dir: Path) -> bool:
    cmd = [
        sys.executable,
        str(Path(__file__).parent / "s02_glue.py"),
        "--model", "disentangled",
        "--rna",  args.rna,
        "--atac", args.atac,
        "--prot", args.prot,
        "--gtf",  args.gtf,
        "--preprocessed-dir", str(preprocess_dir),
        "--output-dir",       str(run_dir),
        "--shared-dim",       str(cfg["shared_dim"]),
        "--private-dim",      str(cfg["private_dim"]),
        "--beta-shared",      str(cfg["beta_shared"]),
        "--lam-iso",          str(cfg["lam_iso"]),
        "--lam-align",        str(cfg["lam_align"]),
        "--beta-private-rna", str(cfg["beta_private_rna"]),
        "--beta-private-atac",str(cfg["beta_private_atac"]),
        "--beta-private-prot",str(cfg["beta_private_prot"]),
    ]
    if args.protein_gene_map:
        cmd += ["--protein-gene-map", args.protein_gene_map]
    if args.bedtools:
        cmd += ["--bedtools", args.bedtools]
    if hasattr(args, "random_seed") and args.random_seed is not None:
        cmd += ["--random-seed", str(args.random_seed)]
    if args.batch_key:
        cmd += ["--batch-key", args.batch_key]
    if cfg["mode"] == "support":
        cmd += [
            "--align-support",
            "--align-support-k",          str(cfg["align_support_k"]),
            "--align-support-strategy",   cfg["align_support_strategy"],
            "--align-support-min-weight", str(cfg["align_support_min_weight"]),
        ]
    print("=" * 80)
    print(trial_name(cfg))
    print("=" * 80)
    t0 = time.time()
    env = os.environ.copy()
    if hasattr(args, "random_seed") and args.random_seed is not None:
        env.setdefault("PYTHONHASHSEED", str(args.random_seed))
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        subprocess.check_call(cmd, env=env)
    except subprocess.CalledProcessError as exc:
        print(f"WARNING: training failed (exit {exc.returncode})")
        return False
    print(f"Training done in {(time.time() - t0) / 60:.1f} min")
    return True


def benchmarker_eval_one(cfg: dict, args: argparse.Namespace, run_dir: Path) -> dict:
    import s06_eval

    feature_aligned = Path(args.feature_aligned)
    if not feature_aligned.exists():
        raise FileNotFoundError(f"Missing feature_aligned file: {feature_aligned}")

    adata = sc.read(run_dir / "combined_glue.h5ad")
    adata.obsm["X_embed"] = adata.obsm["X_glue"]

    aligned = s06_eval.load_feature_aligned(
        feature_aligned.resolve(),
        adata.obs_names,
        args.domain_key,
    )
    var = aligned.var.copy()
    if "highly_variable" not in var:
        var["highly_variable"] = True
    adata = sc.AnnData(
        X=aligned.X.copy(),
        obs=adata.obs.copy(),
        var=var,
        obsm=dict(adata.obsm),
    )

    bm = s06_eval.Benchmarker2(
        adata,
        batch_key=args.batch_key,
        label_key=args.cell_type_key,
        modality_key=args.domain_key,
        embedding_obsm_keys=["X_embed"],
        bio_conservation_metrics=s06_eval.BioConservation2(),
        batch_correction_metrics=s06_eval.BatchCorrection2(pcr_comparison_b=True),
        modality_integration_metrics=s06_eval.ModalityIntegration2(pcr_comparison_m=True),
        pre_integrated_embedding_obsm_key=None,
        n_jobs=args.n_jobs,
        progress_bar=True,
    )
    bm.benchmark()
    df = bm.get_results(min_max_scale=False)
    if "X_embed" not in df.index:
        raise ValueError("Expected X_embed row in Benchmarker2 results")

    row = df.loc["X_embed"]
    metrics = {}
    for key, value in row.items():
        if pd.notna(value):
            metrics[key] = float(value)
    return metrics


def quick_eval_one(cfg: dict, args: argparse.Namespace, run_dir: Path) -> dict:
    adata = sc.read(run_dir / "combined_glue.h5ad")
    x  = adata.obsm["X_glue"].astype(np.float32)
    ct = adata.obs[args.cell_type_key].to_numpy().astype(str)
    domain = adata.obs[args.domain_key].to_numpy().astype(str)

    metrics: dict = {
        "NMI":          normalized_mutual_info(x, ct),
        "ARI_MAP":      mean_average_precision(x, ct),
        "ASW_celltype": avg_silhouette_width(x, ct),
        "Graph_conn":   graph_connectivity(x, ct),
        "Seurat_domain":seurat_alignment_score(x, domain),
    }
    if args.batch_key and args.batch_key in adata.obs:
        batch = adata.obs[args.batch_key].to_numpy().astype(str)
        metrics["ASW_batch"]    = avg_silhouette_width_batch(x, batch, ct)
        metrics["Seurat_batch"] = seurat_alignment_score(x, batch)

    # kBET (50-NN) and iLISI (90-NN) via scib_metrics
    nn50  = pynndescent(x, n_neighbors=50,  n_jobs=4)
    nn90  = pynndescent(x, n_neighbors=90,  n_jobs=4)

    if args.batch_key and args.batch_key in adata.obs:
        batch = adata.obs[args.batch_key].to_numpy().astype(str)
        metrics["kBET_batch"]  = float(scib_metrics.kbet_per_label(nn50, batch, ct))
        metrics["iLISI_batch"] = float(scib_metrics.ilisi_knn(nn90, batch))

    metrics["kBET_modality"]  = float(scib_metrics.kbet_per_label(nn50, domain, ct))
    metrics["iLISI_modality"] = float(scib_metrics.ilisi_knn(nn90, domain))

    bio   = float(np.mean([metrics["NMI"], metrics["ARI_MAP"],
                            metrics["ASW_celltype"], metrics["Graph_conn"]]))
    batch_score = float(np.mean([v for k, v in metrics.items()
                                  if k in ("ASW_batch", "Seurat_batch",
                                           "kBET_batch", "iLISI_batch")]))
    integ = float(np.mean([metrics["Seurat_domain"],
                            metrics["kBET_modality"],
                            metrics["iLISI_modality"]]))

    metrics["Bio conservation"]    = bio
    metrics["Batch correction"]    = batch_score
    metrics["Modality integration"]= integ
    metrics["Total"]               = (bio + batch_score + integ) / 3
    return metrics


def save_artifacts(run_dir: Path, cfg: dict, metrics: dict) -> None:
    with (run_dir / "metrics.json").open("w") as fh:
        json.dump(metrics, fh, indent=2, sort_keys=True)


def cleanup_run_artifacts(run_dir: Path) -> None:
    for name in (
        "combined_glue.h5ad",
        "combined_glue.npy",
        "rna_glue.h5ad",
        "atac_glue.h5ad",
        "prot_glue.h5ad",
    ):
        path = run_dir / name
        if path.exists():
            path.unlink()
    glue_dir = run_dir / "glue"
    if glue_dir.exists():
        shutil.rmtree(glue_dir)


def write_summary(out_dir: Path, trials: list[dict]) -> None:
    rows = []
    for cfg in trials:
        run_dir = out_dir / trial_name(cfg)
        mf = run_dir / "metrics.json"
        if not mf.exists():
            continue
        with mf.open() as fh:
            m = json.load(fh)
        rows.append({**cfg, **m})
    if not rows:
        return
    df = pd.DataFrame(rows)
    cols_first = ["trial_id", "mode", "Total", "Bio conservation",
                  "Batch correction", "Modality integration"]
    rest = [c for c in df.columns if c not in cols_first]
    df = df[cols_first + rest].sort_values("Total", ascending=False)
    summary_path = out_dir / "summary.tsv"
    df.to_csv(summary_path, sep="\t", index=False)
    print(f"\nSummary written to {summary_path}")
    print(df[cols_first].head(10).to_string(index=False,
          float_format=lambda x: f"{x:.4f}"))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trials = generate_trials(args.n_trials, args.seed)
    trials = filter_trials_by_mode(trials, args.mode_filter)

    if args.dry_run:
        for cfg in trials:
            if cfg["trial_id"] % args.n_gpus == args.gpu_id:
                print(trial_name(cfg))
        return

    # Preprocessing
    if args.preprocessed_dir:
        preprocess_dir = Path(args.preprocessed_dir)
    else:
        preprocess_dir = out_dir / "preprocessed"
    if not preprocess_once(args, preprocess_dir):
        sys.exit(1)

    ran = 0
    for cfg in trials:
        if cfg["trial_id"] % args.n_gpus != args.gpu_id:
            continue

        name    = trial_name(cfg)
        run_dir = out_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)

        if args.resume and (run_dir / "metrics.json").exists():
            print(f"Skipping completed trial: {name}")
            ran += 1
            continue

        ok = train_one(cfg, args, run_dir, preprocess_dir)
        if ok:
            if args.benchmarker_eval:
                metrics = benchmarker_eval_one(cfg, args, run_dir)
            else:
                metrics = quick_eval_one(cfg, args, run_dir)
            save_artifacts(run_dir, cfg, metrics)
            if args.cleanup_artifacts:
                cleanup_run_artifacts(run_dir)
            ran += 1
            print(f"  Total={metrics['Total']:.4f}  "
                  f"Bio={metrics['Bio conservation']:.4f}  "
                  f"Batch={metrics['Batch correction']:.4f}  "
                  f"Modality={metrics['Modality integration']:.4f}")
        else:
            print(f"Trial failed: {name}")

    write_summary(out_dir, trials)
    print(f"\nWorker {args.gpu_id} finished {ran} trials")


if __name__ == "__main__":
    main()
