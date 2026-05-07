from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import train_bmmc


TAG = "baseline_t0015_sd24_pd8_bs0.5_li0.5_la0.1_bpr1.0_bpa1.0_bpp0.25_rep01_rs42"


def main() -> None:
    parser = train_bmmc.get_parser()
    parser.set_defaults(
        shared_dim=24,
        private_dim=8,
        beta_shared=0.5,
        lam_iso=0.5,
        lam_align=0.1,
        beta_private_rna=1.0,
        beta_private_atac=1.0,
        beta_private_prot=0.25,
        random_seed=42,
    )
    args = parser.parse_args()
    train_bmmc.RUN_DIR = train_bmmc.DATA_DIR / f"disentangled_glue_runs_{TAG}"
    train_bmmc.PREPROC_DIR = train_bmmc.RUN_DIR / "preprocessed"
    train_bmmc.EMBED_DIR = train_bmmc.RUN_DIR / "embeddings"
    train_bmmc.run(args)


if __name__ == "__main__":
    main()
