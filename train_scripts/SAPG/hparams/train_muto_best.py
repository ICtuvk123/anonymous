from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import train_muto


TAG = "sd32_pd8_be4_bs1.5_li0.5_la0.05_bpr0.5_bpa0.5_sb0"


def main() -> None:
    parser = train_muto.get_parser()
    parser.set_defaults(
        shared_dim=32,
        private_dim=8,
        beta_shared=1.5,
        lam_iso=0.5,
        lam_align=0.05,
        beta_private_rna=0.5,
        beta_private_atac=0.5,
        reuse_preprocessed=True,
    )
    args = parser.parse_args()
    train_muto.RUN_DIR = train_muto.DATA_DIR / f"disentangled_glue_runs_{TAG}"
    train_muto.PREPROC_DIR = train_muto.RUN_DIR / "preprocessed"
    train_muto.EMBED_DIR = train_muto.RUN_DIR / "embeddings"
    train_muto.run(args)


if __name__ == "__main__":
    main()
