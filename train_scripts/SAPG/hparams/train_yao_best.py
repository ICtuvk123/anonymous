from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import train_yao


TAG = "nb_all_all_raw_svd_sd64_pd16_be8_bs0.75_li2.0_la0.02_bpr0.1_bpa0.5_do0.2_lr0.002"


def main() -> None:
    parser = train_yao.get_parser()
    parser.set_defaults(
        shared_dim=64,
        private_dim=16,
        beta_shared=0.75,
        lam_iso=2.0,
        lam_align=0.02,
        beta_private_rna=0.1,
        beta_private_atac=0.5,
        dropout=0.2,
        lr=0.002,
        reuse_preprocessed=True,
    )
    args = parser.parse_args()
    train_yao.RUN_DIR = train_yao.DATA_DIR / f"disentangled_glue_runs_{TAG}"
    train_yao.PREPROC_DIR = train_yao.RUN_DIR / "preprocessed"
    train_yao.EMBED_DIR = train_yao.RUN_DIR / "embeddings"
    train_yao.run(args)


if __name__ == "__main__":
    main()
