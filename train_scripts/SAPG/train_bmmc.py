from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import anndata as ad
import networkx as nx
import scanpy as sc
import scglue

from common import (
    build_parser,
    configure_modality,
    deduplicate_features,
    ensure_atac_hvg,
    ensure_counts_layer,
    ensure_genomic_columns_from_gtf,
    ensure_genomic_columns_from_peaks,
    ensure_lsi,
    ensure_pca,
    ensure_rna_hvg,
    export_embeddings,
    filter_valid_genomic_features,
    fit_disentangled_glue,
    get_batch_key,
    prepare_runtime,
    save_preprocessed,
    select_guidance_hvf,
    subset_hvg,
    log_stage,
)


DATA_DIR = REPO_DIR / "BMMC"
RUN_DIR = DATA_DIR / "disentangled_glue_runs"
PREPROC_DIR = RUN_DIR / "preprocessed"
EMBED_DIR = RUN_DIR / "embeddings"


def build_bmmc_modalities() -> dict[str, ad.AnnData]:
    log_stage("BMMC: load multiome and CITE inputs")
    multiome = sc.read(DATA_DIR / "GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad")
    cite = sc.read(DATA_DIR / "GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad")
    ensure_counts_layer(multiome)
    ensure_counts_layer(cite)

    rna_multi = multiome[:, multiome.var["feature_types"] == "GEX"].copy()
    atac = multiome[:, multiome.var["feature_types"] == "ATAC"].copy()
    rna_cite = cite[:, cite.var["feature_types"] == "GEX"].copy()
    prot = cite[:, cite.var["feature_types"] == "ADT"].copy()

    rna = ad.concat([rna_multi, rna_cite], join="outer", merge="same")
    rna = deduplicate_features(rna)
    atac = deduplicate_features(atac)
    prot = deduplicate_features(prot)

    for adata in (rna, atac, prot):
        ensure_counts_layer(adata)

    batch_key_rna = get_batch_key(rna)
    batch_key_atac = get_batch_key(atac)
    ensure_rna_hvg(rna, batch_key_rna)
    ensure_atac_hvg(atac, batch_key_atac)

    ensure_pca(rna)
    ensure_pca(prot)
    ensure_lsi(atac, method="scglue")

    rna = subset_hvg(rna)
    atac = subset_hvg(atac)

    gtf_path = DATA_DIR / "gencode.v38.chr_patch_hapl_scaff.annotation.gtf"
    ensure_genomic_columns_from_gtf(rna, gtf_path)
    ensure_genomic_columns_from_gtf(prot, gtf_path)
    ensure_genomic_columns_from_peaks(atac)

    rna = filter_valid_genomic_features(rna)
    atac = filter_valid_genomic_features(atac)
    prot = filter_valid_genomic_features(prot)
    return {"rna": rna, "atac": atac, "prot": prot}


def get_parser():
    return build_parser("Train SAPG on BMMC (RNA + ATAC + protein).")


def run(args) -> None:
    prepare_runtime(args)
    log_stage("BMMC: build preprocessing artifacts")
    adatas = build_bmmc_modalities()
    log_stage("BMMC: build guidance graph")
    guidance = scglue.genomics.rna_anchored_guidance_graph(
        adatas["rna"], adatas["atac"], adatas["prot"]
    )
    scglue.graph.check_graph(guidance, list(adatas.values()))
    save_preprocessed(PREPROC_DIR, adatas, guidance)

    log_stage("BMMC: configure datasets")
    for key, adata in adatas.items():
        configure_modality(adata, prob_model="NB", use_rep="X_pca" if key != "atac" else "X_lsi", use_hvg=key != "prot")
    guidance_hvf = select_guidance_hvf(guidance, adatas, {"rna": True, "atac": True, "prot": False})

    model = fit_disentangled_glue(adatas, guidance_hvf, RUN_DIR / "fit", args)
    log_stage("BMMC: save model and graph")
    model.save(RUN_DIR / "disentangled_glue.dill")
    nx.write_graphml(guidance_hvf, RUN_DIR / "guidance_hvf.graphml.gz")
    export_embeddings(model, adatas, guidance_hvf, EMBED_DIR)


def main() -> None:
    parser = get_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
