from __future__ import annotations

import argparse
import os
import sys
from itertools import chain
from pathlib import Path
from typing import Dict, Mapping, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import anndata as ad
import anndata._io.h5ad as anndata_h5ad
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
import scglue
from pandas.api.types import is_string_dtype
from sklearn.decomposition import TruncatedSVD


def log_stage(message: str) -> None:
    print(f"[SAPG] {message}", flush=True)


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--shared-dim", type=int, default=30)
    parser.add_argument("--private-dim", type=int, default=20)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--hidden-depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--reduce-lr-patience", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--lam-data", type=float, default=1.0)
    parser.add_argument("--lam-graph", type=float, default=0.02)
    parser.add_argument("--lam-align", type=float, default=0.05)
    parser.add_argument("--lam-sup", type=float, default=0.02)
    parser.add_argument("--lam-iso", type=float, default=0.0)
    parser.add_argument("--beta-shared", type=float, default=4.0)
    parser.add_argument("--beta-private", type=float, default=1.0)
    parser.add_argument("--beta-private-rna", type=float, default=None)
    parser.add_argument("--beta-private-atac", type=float, default=None)
    parser.add_argument("--beta-private-prot", type=float, default=None)
    parser.add_argument("--dsc-steps", type=int, default=1)
    parser.add_argument("--normalize-u", action="store_true")
    parser.add_argument("--shared-batches", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--skip-balance", action="store_true")
    parser.add_argument("--bedtools-path", type=Path, default=None)
    return parser


def prepare_runtime(args: argparse.Namespace) -> None:
    log_stage(
        f"runtime setup: cpu_only={args.cpu_only}, "
        f"cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
    )
    if args.bedtools_path is not None:
        bedtools_path = args.bedtools_path.expanduser().resolve()
    else:
        env_bedtools = os.environ.get("BEDTOOLS_PATH")
        bedtools_path = Path(env_bedtools).expanduser().resolve() if env_bedtools else None
    if bedtools_path is not None:
        os.environ["PATH"] += os.pathsep + str(bedtools_path.parent)
        scglue.config.BEDTOOLS_PATH = str(bedtools_path)
    scglue.config.CPU_ONLY = args.cpu_only or os.environ.get("SCGLUE_CPU_ONLY", "0") == "1"
    if scglue.config.CPU_ONLY:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def ensure_counts_layer(adata: ad.AnnData) -> None:
    if "counts" not in adata.layers:
        adata.layers["counts"] = adata.X.copy()


def deduplicate_features(adata: ad.AnnData) -> ad.AnnData:
    return adata[:, ~adata.var_names.duplicated(keep="first")].copy()


def get_batch_key(adata: ad.AnnData) -> Optional[str]:
    return "batch" if "batch" in adata.obs.columns else None


def ensure_rna_hvg(adata: ad.AnnData, batch_key: Optional[str]) -> None:
    if "highly_variable" in adata.var.columns:
        log_stage("RNA HVG already present, reusing cached annotation")
        return
    log_stage(f"RNA HVG start: shape={adata.shape}, batch_key={batch_key}")
    ensure_counts_layer(adata)
    work = adata.copy()
    sc.pp.normalize_total(work)
    sc.pp.log1p(work)
    sc.pp.highly_variable_genes(
        work,
        flavor="seurat_v3",
        batch_key=batch_key,
    )
    adata.var["highly_variable"] = work.var["highly_variable"].astype(bool).values
    log_stage(f"RNA HVG done: selected={int(adata.var['highly_variable'].sum())}")


def ensure_atac_hvg(adata: ad.AnnData, batch_key: Optional[str]) -> None:
    if "highly_variable" in adata.var.columns:
        log_stage("ATAC HVG already present, reusing cached annotation")
        return
    log_stage(f"ATAC HVG start: shape={adata.shape}, batch_key={batch_key}")
    ensure_counts_layer(adata)
    work = adata.copy()
    # Scanpy's default dispersion-based HVG path expects log-transformed input.
    # The ATAC matrices here are raw counts, so running HVG on them directly can
    # overflow inside scanpy's internal expm1 call.
    sc.pp.log1p(work)
    sc.pp.highly_variable_genes(
        work,
        min_mean=0.05,
        max_mean=1.5,
        min_disp=0.5,
        batch_key=batch_key,
    )
    adata.var["highly_variable"] = work.var["highly_variable"].astype(bool).values
    log_stage(f"ATAC HVG done: selected={int(adata.var['highly_variable'].sum())}")


def ensure_pca(adata: ad.AnnData, n_comps: int = 100) -> None:
    if "X_pca" not in adata.obsm:
        log_stage(f"PCA start: shape={adata.shape}, n_comps={n_comps}")
        sc.tl.pca(adata, n_comps=n_comps, svd_solver="auto")
        log_stage(f"PCA done: X_pca_shape={adata.obsm['X_pca'].shape}")


def ensure_lsi(adata: ad.AnnData, n_comps: int = 100, method: str = "scglue") -> None:
    if "X_lsi" in adata.obsm:
        log_stage("LSI already present, reusing cached representation")
        return
    log_stage(f"LSI start: shape={adata.shape}, n_comps={n_comps}, method={method}")
    if method == "scglue":
        scglue.data.lsi(adata, n_components=n_comps, n_iter=15)
        log_stage(f"LSI done: X_lsi_shape={adata.obsm['X_lsi'].shape}")
        return
    if method == "truncated_svd":
        matrix = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
        adata.obsm["X_lsi"] = TruncatedSVD(n_components=n_comps, random_state=0).fit_transform(matrix)
        log_stage(f"LSI done: X_lsi_shape={adata.obsm['X_lsi'].shape}")
        return
    raise ValueError(f"Unsupported LSI method: {method}")


def ensure_genomic_columns_from_gtf(
    adata: ad.AnnData, gtf_path: Path, gtf_by: str = "gene_name"
) -> None:
    required = {"chrom", "chromStart", "chromEnd"}
    if required.issubset(adata.var.columns):
        return
    scglue.data.get_gene_annotation(adata, gtf=str(gtf_path), gtf_by=gtf_by)


def ensure_genomic_columns_from_peaks(adata: ad.AnnData) -> None:
    required = {"chrom", "chromStart", "chromEnd"}
    if required.issubset(adata.var.columns):
        return
    adata.var_names = [name.replace("-", ":", 1) for name in adata.var_names]
    split = adata.var_names.str.split(r"[:-]")
    adata.var["chrom"] = split.map(lambda x: x[0])
    adata.var["chromStart"] = split.map(lambda x: x[1]).astype(int)
    adata.var["chromEnd"] = split.map(lambda x: x[2]).astype(int)


def filter_valid_genomic_features(adata: ad.AnnData) -> ad.AnnData:
    adata.var = adata.var.loc[:, ~adata.var.columns.duplicated(keep="first")]
    return adata[:, ~adata.var[["chrom", "chromStart", "chromEnd"]].isna().any(axis=1)].copy()


def subset_hvg(adata: ad.AnnData) -> ad.AnnData:
    if "highly_variable" not in adata.var.columns:
        raise ValueError("Missing `highly_variable` annotation.")
    return adata[:, adata.var["highly_variable"].astype(bool).values].copy()


def configure_modality(
    adata: ad.AnnData,
    prob_model: str,
    use_rep: str,
    use_hvg: bool,
) -> None:
    batch_key = get_batch_key(adata)
    scglue.models.configure_dataset(
        adata,
        prob_model=prob_model,
        use_highly_variable=use_hvg,
        use_layer="counts",
        use_rep=use_rep,
        use_batch=batch_key,
    )


def _coerce_dataframe_for_h5ad(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.Index(np.asarray(df.index.astype(str), dtype=object), dtype=object, name=df.index.name)
    df.columns = pd.Index(np.asarray(df.columns.astype(str), dtype=object), dtype=object, name=df.columns.name)
    for column in df.columns:
        series = df[column]
        if str(series.dtype) == "category":
            df[column] = pd.Series(
                np.asarray(series.astype(str), dtype=object),
                index=df.index,
                dtype=object,
            )
        elif str(series.dtype) == "string":
            df[column] = pd.Series(
                np.asarray(series.astype(str), dtype=object),
                index=df.index,
                dtype=object,
            )
        elif is_string_dtype(series.dtype) and hasattr(series.dtype, "storage"):
            df[column] = pd.Series(
                np.asarray(series.astype(str), dtype=object),
                index=df.index,
                dtype=object,
            )
        elif str(series.dtype) == "object":
            df[column] = pd.Series(
                np.asarray(series.fillna("").astype(str), dtype=object),
                index=df.index,
                dtype=object,
            )
    return df


def sanitize_anndata_for_h5ad(adata: ad.AnnData) -> ad.AnnData:
    adata = adata.copy()
    adata.obs = _coerce_dataframe_for_h5ad(adata.obs)
    adata.var = _coerce_dataframe_for_h5ad(adata.var)
    adata.obs_names = pd.Index(
        np.asarray(adata.obs_names.astype(str), dtype=object),
        dtype=object,
        name=adata.obs_names.name,
    )
    adata.var_names = pd.Index(
        np.asarray(adata.var_names.astype(str), dtype=object),
        dtype=object,
        name=adata.var_names.name,
    )
    return adata


def strip_to_training_metadata(adata: ad.AnnData) -> ad.AnnData:
    adata = adata.copy()
    obs_keep = [column for column in ("batch",) if column in adata.obs.columns]
    var_keep = [
        column
        for column in ("highly_variable", "chrom", "chromStart", "chromEnd")
        if column in adata.var.columns
    ]
    adata.obs = adata.obs.loc[:, obs_keep].copy()
    adata.var = adata.var.loc[:, var_keep].copy()
    return adata


def write_h5ad_without_string_categories(path: Path, adata: ad.AnnData) -> None:
    adata = sanitize_anndata_for_h5ad(strip_to_training_metadata(adata))
    original = adata.strings_to_categoricals
    try:
        adata.strings_to_categoricals = lambda df=None: None
        anndata_h5ad.write_h5ad(path, adata, compression="gzip")
    finally:
        adata.strings_to_categoricals = original


def save_preprocessed(
    output_dir: Path,
    adatas: Mapping[str, ad.AnnData],
    guidance: nx.Graph,
) -> None:
    log_stage(f"save preprocessed artifacts: dir={output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, adata in adatas.items():
        log_stage(f"save preprocessed {key}: sanitize obs/var dtypes for h5ad")
        write_h5ad_without_string_categories(output_dir / f"{key}-pp.h5ad", adata)
    nx.write_graphml(guidance, output_dir / "guidance.graphml.gz")


def load_preprocessed(output_dir: Path, keys: Mapping[str, str]) -> Dict[str, ad.AnnData]:
    log_stage(f"load preprocessed artifacts: dir={output_dir}")
    return {key: ad.read_h5ad(output_dir / f"{filename}-pp.h5ad") for key, filename in keys.items()}


def select_guidance_hvf(guidance: nx.Graph, adatas: Mapping[str, ad.AnnData], use_hvg: Mapping[str, bool]) -> nx.Graph:
    feature_iterables = []
    for key, adata in adatas.items():
        if use_hvg[key]:
            feature_iterables.append(adata.var.query("highly_variable").index)
        else:
            feature_iterables.append(adata.var.index)
    return guidance.subgraph(chain.from_iterable(feature_iterables)).copy()


def fit_disentangled_glue(
    adatas: Mapping[str, ad.AnnData],
    guidance_hvf: nx.Graph,
    run_dir: Path,
    args: argparse.Namespace,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    log_stage(
        "fit model start: "
        f"run_dir={run_dir}, modalities={list(adatas.keys())}, max_epochs={args.max_epochs}"
    )
    beta_private = {
        key: float(getattr(args, f"beta_private_{key}", args.beta_private))
        for key in adatas.keys()
    }
    use_modality_specific_beta = any(
        getattr(args, f"beta_private_{key}", None) is not None for key in adatas.keys()
    )
    model = scglue.models.fit_SCGLUE(
        adatas,
        guidance_hvf,
        model=scglue.models.SAPGModel,
        skip_balance=args.skip_balance,
        init_kws={
            "shared_dim": args.shared_dim,
            "private_dim": args.private_dim,
            "h_depth": args.hidden_depth,
            "h_dim": args.hidden_dim,
            "dropout": args.dropout,
            "shared_batches": args.shared_batches,
            "random_seed": args.random_seed,
        },
        compile_kws={
            "lam_data": args.lam_data,
            "beta_shared": args.beta_shared,
            "beta_private": beta_private if use_modality_specific_beta else args.beta_private,
            "lam_graph": args.lam_graph,
            "lam_align": args.lam_align,
            "lam_sup": args.lam_sup,
            "lam_iso": args.lam_iso,
            "dsc_steps": args.dsc_steps,
            "normalize_u": args.normalize_u,
            "lr": args.lr,
        },
        fit_kws={
            "directory": str(run_dir),
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "reduce_lr_patience": args.reduce_lr_patience,
        },
    )
    log_stage("fit model done")
    return model


def export_embeddings(
    model,
    adatas: Mapping[str, ad.AnnData],
    guidance_hvf: nx.Graph,
    output_dir: Path,
) -> None:
    log_stage(f"export embeddings start: dir={output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_shared = []
    combined_private = []
    modality_labels = []
    obs_names = []
    for key, adata in adatas.items():
        shared, private = model.encode_data(key, adata, return_private=True)
        adata.obsm["X_glue_shared"] = shared
        adata.obsm["X_glue_private"] = private
        np.save(output_dir / f"{key}_shared.npy", shared)
        np.save(output_dir / f"{key}_private.npy", private)
        write_h5ad_without_string_categories(output_dir / f"{key}_with_embeddings.h5ad", adata)
        combined_shared.append(shared)
        combined_private.append(private)
        modality_labels.extend([key] * adata.n_obs)
        obs_names.extend(adata.obs_names.tolist())
    np.save(output_dir / "combined_shared.npy", np.concatenate(combined_shared, axis=0))
    np.save(output_dir / "combined_private.npy", np.concatenate(combined_private, axis=0))
    pd.DataFrame({"obs_name": obs_names, "modality": modality_labels}).to_csv(
        output_dir / "combined_obs_index.csv", index=False
    )
    np.save(output_dir / "graph_vertices_shared.npy", model.encode_graph(guidance_hvf))
    log_stage("export embeddings done")
