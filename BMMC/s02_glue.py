import argparse
import os
import random
import sys
from itertools import chain
from pathlib import Path

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scglue


def seed_everything(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def normalize_bedtools_path(bedtools: str | None) -> str | None:
    if not bedtools:
        return bedtools
    path = Path(bedtools)
    if path.name.startswith("bedtools") and path.parent != Path("."):
        return os.fspath(path.parent)
    return bedtools


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SCGLUE on BMMC RNA/ATAC/protein data."
    )
    parser.add_argument("--rna", required=True, help="Path to RNA h5ad")
    parser.add_argument("--atac", required=True, help="Path to ATAC h5ad")
    parser.add_argument("--prot", required=True, help="Path to protein h5ad")
    parser.add_argument("--gtf", required=True, help="Path to GTF annotation file")
    parser.add_argument(
        "--output-dir",
        default="s02_glue",
        help="Output directory for preprocessed data and model artifacts",
    )
    parser.add_argument(
        "--protein-gene-map",
        default=None,
        help="Optional TSV/CSV with two columns: protein,gene",
    )
    parser.add_argument(
        "--bedtools",
        default=None,
        help="Optional path to the bedtools executable",
    )
    parser.add_argument(
        "--rna-layer",
        default="counts",
        help="Layer used by GLUE for RNA counts",
    )
    parser.add_argument(
        "--atac-layer",
        default="counts",
        help="Layer used by GLUE for ATAC counts",
    )
    parser.add_argument(
        "--prot-layer",
        default="counts",
        help="Layer used by GLUE for protein counts",
    )
    parser.add_argument(
        "--prot-model",
        default="NBMixture",
        choices=["NB", "NBMixture"],
        help="Probabilistic model for the protein modality",
    )
    parser.add_argument(
        "--model",
        default="disentangled",
        choices=["scglue", "paired", "disentangled"],
        help="SCGLUE variant to train",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Use obs_names to align matched cells",
    )
    parser.add_argument(
        "--shared-batches",
        action="store_true",
        help="Assume batch labels are shared across modalities",
    )
    parser.add_argument(
        "--batch-key",
        default=None,
        help="Optional obs column used as batch label",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Random seed used for model initialization",
    )
    parser.add_argument(
        "--shared-dim",
        type=int,
        default=50,
        help="Shared latent dimensionality (equals standard GLUE latent_dim)",
    )
    parser.add_argument(
        "--private-dim",
        type=int,
        default=20,
        help="Per-modality private latent dimensionality (disentangled model only)",
    )
    parser.add_argument(
        "--beta-shared",
        type=float,
        default=4.0,
        help="Shared KL weight for the disentangled model",
    )
    parser.add_argument(
        "--lam-iso",
        type=float,
        default=0.0,
        help="Isometric loss weight (disentangled model only)",
    )
    parser.add_argument(
        "--lam-align",
        type=float,
        default=0.05,
        help="Adversarial alignment weight",
    )
    parser.add_argument(
        "--lam-graph",
        type=float,
        default=0.02,
        help="Guidance graph loss weight",
    )
    parser.add_argument(
        "--prior-scope",
        default="shared",
        choices=["shared", "all"],
        help="Apply prior supervision on shared branch only or on full latent",
    )
    parser.add_argument(
        "--graph-refine",
        default="off",
        choices=["on", "off"],
        help="Refine guidance edge credibility after pretraining",
    )
    parser.add_argument(
        "--graph-refine-alpha",
        type=float,
        default=0.5,
        help="Mixing ratio between original and refined guidance weights",
    )
    parser.add_argument(
        "--graph-refine-gamma",
        type=float,
        default=4.0,
        help="Sharpness for refinement credibility sigmoid",
    )
    parser.add_argument(
        "--graph-refine-min-weight",
        type=float,
        default=0.05,
        help="Lower bound of refined guidance edge weight",
    )
    parser.add_argument(
        "--beta-private",
        type=float,
        default=None,
        help="Private KL weight (broadcast to all modalities). "
             "Overridden by --beta-private-rna/atac/prot if any of those are set.",
    )
    parser.add_argument(
        "--beta-private-rna",
        type=float,
        default=None,
        help="Private KL weight for the RNA modality (disentangled model only)",
    )
    parser.add_argument(
        "--beta-private-atac",
        type=float,
        default=None,
        help="Private KL weight for the ATAC modality (disentangled model only)",
    )
    parser.add_argument(
        "--beta-private-prot",
        type=float,
        default=None,
        help="Private KL weight for the protein modality (disentangled model only)",
    )
    parser.add_argument(
        "--align-support",
        action="store_true",
        help="Estimate unsupported-cell alignment weights after pretraining "
             "and apply them during fine-tuning",
    )
    parser.add_argument(
        "--align-support-k",
        type=int,
        default=15,
        help="Cross-modal neighbor count used for unsupported-cell support estimation",
    )
    parser.add_argument(
        "--align-support-strategy",
        default="soft",
        choices=["soft", "hard"],
        help="Whether to convert support scores into soft weights or hard masks",
    )
    parser.add_argument(
        "--align-support-min-weight",
        type=float,
        default=0.05,
        help="Minimum adversarial alignment weight under soft support weighting",
    )
    parser.add_argument(
        "--umap",
        action="store_true",
        help="Compute neighbors and UMAP for the combined embedding",
    )
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="Run preprocessing and graph construction only, then exit",
    )
    parser.add_argument(
        "--preprocessed-dir",
        default=None,
        help="Load preprocessed h5ad and guidance graph from this directory, "
             "skipping data preprocessing and graph construction",
    )
    return parser.parse_args()


def read_adata(path: str) -> ad.AnnData:
    return sc.read(path)


def ensure_layer(adata: ad.AnnData, layer: str) -> None:
    if layer not in adata.layers:
        adata.layers[layer] = adata.X.copy()


def ensure_obs_names_unique(adatas: dict[str, ad.AnnData]) -> None:
    for key, adata in adatas.items():
        if not adata.obs_names.is_unique:
            raise ValueError(f"{key}.obs_names are not unique")


def deduplicate_vars(adata: ad.AnnData) -> ad.AnnData:
    return adata[:, ~adata.var_names.duplicated(keep="first")].copy()


def ensure_hvg(adata: ad.AnnData, modality: str) -> None:
    if "highly_variable" not in adata.var:
        raise ValueError(f"{modality}.var['highly_variable'] is required")


def auto_mark_rna_hvg(rna: ad.AnnData) -> None:
    if "highly_variable" in rna.var:
        return
    tmp = rna.copy()
    if "counts" in tmp.layers:
        tmp.X = tmp.layers["counts"].copy()
    sc.pp.normalize_total(tmp)
    sc.pp.log1p(tmp)
    hvg_kws = {"min_mean": 0.02, "max_mean": 4, "min_disp": 0.5}
    if "batch" in tmp.obs:
        hvg_kws["batch_key"] = "batch"
    sc.pp.highly_variable_genes(tmp, **hvg_kws)
    rna.var["highly_variable"] = tmp.var["highly_variable"].to_numpy()


def prepare_representations(rna: ad.AnnData, atac: ad.AnnData, prot: ad.AnnData) -> None:
    if "X_pca" not in rna.obsm:
        sc.tl.pca(rna, n_comps=100, svd_solver="auto")
    if "X_pca" not in prot.obsm:
        sc.tl.pca(prot, n_comps=100, svd_solver="auto")
    if "X_lsi" not in atac.obsm:
        scglue.data.lsi(atac, n_components=100, n_iter=15)


def parse_peak_coordinates(atac: ad.AnnData) -> None:
    atac.var_names = [name.replace("-", ":", 1) for name in atac.var_names]
    split = atac.var_names.str.split(r"[:-]")
    atac.var["chrom"] = split.map(lambda item: item[0])
    atac.var["chromStart"] = split.map(lambda item: item[1]).astype(int)
    atac.var["chromEnd"] = split.map(lambda item: item[2]).astype(int)


def remove_duplicate_var_columns(adata: ad.AnnData) -> None:
    adata.var = adata.var.loc[:, ~adata.var.columns.duplicated(keep="first")]


def filter_missing_coordinates(adata: ad.AnnData) -> ad.AnnData:
    keep = ~adata.var[["chrom", "chromStart", "chromEnd"]].isna().any(axis=1)
    return adata[:, keep].copy()


def load_protein_gene_map(path: str) -> dict[str, str]:
    sep = "\t" if path.endswith(".tsv") else ","
    mapping = pd.read_csv(path, sep=sep)
    if mapping.shape[1] < 2:
        raise ValueError("protein_gene_map must have at least two columns")
    mapping = mapping.iloc[:, :2]
    mapping.columns = ["protein", "gene"]
    return dict(zip(mapping["protein"], mapping["gene"]))


def build_guidance_graph(
    rna: ad.AnnData,
    atac: ad.AnnData,
    prot: ad.AnnData,
    args: argparse.Namespace,
) -> nx.MultiDiGraph:
    scglue.data.get_gene_annotation(rna, gtf=args.gtf, gtf_by="gene_name")
    remove_duplicate_var_columns(rna)
    parse_peak_coordinates(atac)
    remove_duplicate_var_columns(atac)

    rna = filter_missing_coordinates(rna)
    atac = filter_missing_coordinates(atac)

    if args.protein_gene_map:
        g_rna_atac = scglue.genomics.rna_anchored_guidance_graph(rna, atac)
        prot_map = load_protein_gene_map(args.protein_gene_map)
        g_rna_prot = scglue.genomics.generate_prot_guidance_graph(rna, prot, prot_map)
        guidance = scglue.graph.compose_multigraph(g_rna_atac, g_rna_prot)
        for node in guidance.nodes:
            if not guidance.has_edge(node, node):
                guidance.add_edge(node, node, weight=1.0, sign=1, type="loop")
    else:
        scglue.data.get_gene_annotation(prot, gtf=args.gtf, gtf_by="gene_name")
        remove_duplicate_var_columns(prot)
        prot = filter_missing_coordinates(prot)
        guidance = scglue.genomics.rna_anchored_guidance_graph(rna, atac, prot)

    scglue.graph.check_graph(guidance, [rna, atac, prot])
    return rna, atac, prot, guidance


def configure_datasets(
    rna: ad.AnnData,
    atac: ad.AnnData,
    prot: ad.AnnData,
    args: argparse.Namespace,
) -> None:
    common = {
        "use_batch": args.batch_key,
        "use_obs_names": args.paired,
    }
    scglue.models.configure_dataset(
        rna,
        "NB",
        use_highly_variable=True,
        use_layer=args.rna_layer,
        use_rep="X_pca",
        **common,
    )
    scglue.models.configure_dataset(
        atac,
        "NB",
        use_highly_variable=True,
        use_layer=args.atac_layer,
        use_rep="X_lsi",
        **common,
    )
    scglue.models.configure_dataset(
        prot,
        args.prot_model,
        use_highly_variable=False,
        use_layer=args.prot_layer,
        use_rep="X_pca",
        **common,
    )


def train_glue(
    rna: ad.AnnData,
    atac: ad.AnnData,
    prot: ad.AnnData,
    guidance: nx.MultiDiGraph,
    args: argparse.Namespace,
):
    if args.model == "disentangled":
        model_cls = scglue.models.DisentangledSCGLUEModel
    elif args.model == "paired" or args.paired:
        model_cls = scglue.models.PairedSCGLUEModel
    else:
        model_cls = scglue.models.SCGLUEModel
    guidance_hvf = guidance.subgraph(
        chain(
            rna.var.query("highly_variable").index,
            atac.var.query("highly_variable").index,
            prot.var_names,
        )
    ).copy()
    init_kws = {
        "shared_batches": args.shared_batches,
        "random_seed": args.random_seed,
        "latent_dim": args.shared_dim,  # standard models use shared_dim as latent_dim
    }
    compile_kws = {}
    align_support_kws = None
    graph_refine_kws = None
    if args.model == "disentangled":
        init_kws.pop("latent_dim")  # disentangled model derives total from shared+private
        init_kws["shared_dim"] = args.shared_dim
        init_kws["private_dim"] = args.private_dim
        # Build per-modality beta_private dict.
        # Per-modality flags take priority; --beta-private is the fallback default.
        fallback = args.beta_private if args.beta_private is not None else 1.0
        beta_private = {
            "rna":  args.beta_private_rna  if args.beta_private_rna  is not None else fallback,
            "atac": args.beta_private_atac if args.beta_private_atac is not None else fallback,
            "prot": args.beta_private_prot if args.beta_private_prot is not None else fallback,
        }
        compile_kws.update(
            {
                "beta_shared":  args.beta_shared,
                "beta_private": beta_private,
                "lam_iso":      args.lam_iso,
                "lam_align":    args.lam_align,
                "lam_graph":    args.lam_graph,
                "prior_scope":  args.prior_scope,
            }
        )
    else:
        compile_kws["lam_align"] = args.lam_align
        compile_kws["lam_graph"] = args.lam_graph
    if args.align_support:
        align_support_kws = {
            "n_neighbors": args.align_support_k,
            "strategy": args.align_support_strategy,
            "min_weight": args.align_support_min_weight,
        }
    if args.graph_refine == "on":
        graph_refine_kws = {
            "alpha": args.graph_refine_alpha,
            "gamma": args.graph_refine_gamma,
            "min_weight": args.graph_refine_min_weight,
        }
    return scglue.models.fit_SCGLUE(
        {"rna": rna, "atac": atac, "prot": prot},
        guidance_hvf,
        model=model_cls,
        init_kws=init_kws,
        compile_kws=compile_kws,
        fit_kws={"directory": os.fspath(Path(args.output_dir) / "glue")},
        align_support_kws=align_support_kws,
        graph_refine_kws=graph_refine_kws,
    ), guidance_hvf


def save_embeddings(
    glue,
    rna: ad.AnnData,
    atac: ad.AnnData,
    prot: ad.AnnData,
    output_dir: Path,
    run_umap: bool,
) -> None:
    rna.obsm["X_glue"] = glue.encode_data("rna", rna)
    atac.obsm["X_glue"] = glue.encode_data("atac", atac)
    prot.obsm["X_glue"] = glue.encode_data("prot", prot)

    for key, adata in (("rna", rna), ("atac", atac), ("prot", prot)):
        if "domain" not in adata.obs:
            adata.obs["domain"] = key

    rna_obs = rna.obs.copy()
    atac_obs = atac.obs.copy()
    prot_obs = prot.obs.copy()
    rna_obs.index = pd.Index([f"rna:{item}" for item in rna_obs.index])
    atac_obs.index = pd.Index([f"atac:{item}" for item in atac_obs.index])
    prot_obs.index = pd.Index([f"prot:{item}" for item in prot_obs.index])

    combined = ad.AnnData(
        obs=pd.concat([rna_obs, atac_obs, prot_obs], join="outer"),
        obsm={
            "X_glue": np.concatenate(
                [rna.obsm["X_glue"], atac.obsm["X_glue"], prot.obsm["X_glue"]]
            )
        },
    )
    if run_umap:
        n_pcs = min(50, combined.obsm["X_glue"].shape[1])
        sc.pp.neighbors(combined, n_pcs=n_pcs, use_rep="X_glue", metric="cosine")
        sc.tl.umap(combined)

    np.save(output_dir / "combined_glue.npy", combined.obsm["X_glue"])
    rna.write(output_dir / "rna_glue.h5ad", compression="gzip")
    atac.write(output_dir / "atac_glue.h5ad", compression="gzip")
    prot.write(output_dir / "prot_glue.h5ad", compression="gzip")
    combined.write(output_dir / "combined_glue.h5ad", compression="gzip")


def main() -> None:
    args = parse_args()
    seed_everything(args.random_seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.bedtools:
        scglue.config.BEDTOOLS_PATH = normalize_bedtools_path(args.bedtools)

    if args.preprocessed_dir:
        pp = Path(args.preprocessed_dir)
        rna = sc.read(pp / "rna_pp.h5ad")
        atac = sc.read(pp / "atac_pp.h5ad")
        prot = sc.read(pp / "prot_pp.h5ad")
        guidance = nx.read_graphml(pp / "guidance.graphml.gz")
    else:
        rna = deduplicate_vars(read_adata(args.rna))
        atac = deduplicate_vars(read_adata(args.atac))
        prot = deduplicate_vars(read_adata(args.prot))

        ensure_layer(rna, args.rna_layer)
        ensure_layer(atac, args.atac_layer)
        ensure_layer(prot, args.prot_layer)
        auto_mark_rna_hvg(rna)
        ensure_hvg(rna, "rna")
        ensure_hvg(atac, "atac")
        ensure_obs_names_unique({"rna": rna, "atac": atac, "prot": prot})

        prepare_representations(rna, atac, prot)
        rna, atac, prot, guidance = build_guidance_graph(rna, atac, prot, args)

        rna.write(output_dir / "rna_pp.h5ad", compression="gzip")
        atac.write(output_dir / "atac_pp.h5ad", compression="gzip")
        prot.write(output_dir / "prot_pp.h5ad", compression="gzip")
        nx.write_graphml(guidance, output_dir / "guidance.graphml.gz")

    if args.preprocess_only:
        return

    configure_datasets(rna, atac, prot, args)
    glue, guidance_hvf = train_glue(rna, atac, prot, guidance, args)
    glue.save(output_dir / "glue.dill")
    nx.write_graphml(guidance_hvf, output_dir / "guidance_hvf.graphml.gz")

    save_embeddings(glue, rna, atac, prot, output_dir, args.umap)


if __name__ == "__main__":
    main()
