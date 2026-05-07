from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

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
    load_preprocessed,
    prepare_runtime,
    save_preprocessed,
    select_guidance_hvf,
    subset_hvg,
    log_stage,
)


DATA_DIR = REPO_DIR / "Muto"
RUN_DIR = DATA_DIR / "disentangled_glue_runs"
PREPROC_DIR = RUN_DIR / "preprocessed"
EMBED_DIR = RUN_DIR / "embeddings"


def preprocessed_ready() -> bool:
    return all(
        path.exists()
        for path in (
            PREPROC_DIR / "rna-pp.h5ad",
            PREPROC_DIR / "atac-pp.h5ad",
            PREPROC_DIR / "guidance.graphml.gz",
        )
    )


def build_muto_modalities():
    log_stage("Muto: load RNA/ATAC inputs")
    rna = sc.read(DATA_DIR / "Muto-2021-RNA.h5ad")
    atac = sc.read(DATA_DIR / "Muto-2021-ATAC.h5ad")
    rna = deduplicate_features(rna)
    atac = deduplicate_features(atac)

    ensure_counts_layer(rna)
    ensure_counts_layer(atac)
    ensure_rna_hvg(rna, get_batch_key(rna))
    ensure_atac_hvg(atac, get_batch_key(atac))

    ensure_pca(rna)
    ensure_lsi(atac, method="scglue")

    rna = subset_hvg(rna)
    atac = subset_hvg(atac)

    ensure_genomic_columns_from_gtf(
        rna, REPO_DIR / "BMMC" / "gencode.v38.chr_patch_hapl_scaff.annotation.gtf"
    )
    ensure_genomic_columns_from_peaks(atac)

    rna = filter_valid_genomic_features(rna)
    atac = filter_valid_genomic_features(atac)
    return {"rna": rna, "atac": atac}


def get_parser():
    parser = build_parser("Train SAPG on Muto (RNA + ATAC).")
    parser.add_argument(
        "--reuse-preprocessed",
        action="store_true",
        help="Reuse PREPROC_DIR/rna-pp.h5ad, atac-pp.h5ad, and guidance.graphml.gz if they exist.",
    )
    return parser


def run(args) -> None:
    prepare_runtime(args)
    if args.reuse_preprocessed and preprocessed_ready():
        log_stage("Muto: reuse preprocessed data")
        adatas = load_preprocessed(PREPROC_DIR, {"rna": "rna", "atac": "atac"})
        guidance = nx.read_graphml(PREPROC_DIR / "guidance.graphml.gz")
    else:
        log_stage("Muto: build preprocessing artifacts")
        adatas = build_muto_modalities()
        log_stage("Muto: build guidance graph")
        guidance = scglue.genomics.rna_anchored_guidance_graph(adatas["rna"], adatas["atac"])
        scglue.graph.check_graph(guidance, list(adatas.values()))
        save_preprocessed(PREPROC_DIR, adatas, guidance)

    log_stage("Muto: configure datasets")
    configure_modality(adatas["rna"], prob_model="NB", use_rep="X_pca", use_hvg=True)
    configure_modality(adatas["atac"], prob_model="NB", use_rep="X_lsi", use_hvg=True)
    guidance_hvf = select_guidance_hvf(guidance, adatas, {"rna": True, "atac": True})

    model = fit_disentangled_glue(adatas, guidance_hvf, RUN_DIR / "fit", args)
    log_stage("Muto: save model and graph")
    model.save(RUN_DIR / "disentangled_glue.dill")
    nx.write_graphml(guidance_hvf, RUN_DIR / "guidance_hvf.graphml.gz")
    export_embeddings(model, adatas, guidance_hvf, EMBED_DIR)


def main() -> None:
    parser = get_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
