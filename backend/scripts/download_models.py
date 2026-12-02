"""Pre-download AI model checkpoints outside the Git repository.

All weights are stored in ~/.cache/huggingface, ~/.cache/torch, or the gitignored
backend/third_party/yourmt3 directory so the Git repository stays lightweight.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.pipeline.yourmt3_engine import ensure_yourmt3_checkpoint


def download_demucs() -> None:
    print("[1/3] Mengunduh model Demucs (htdemucs_6s) ke ~/.cache/torch ...")
    from demucs.pretrained import get_model

    get_model("htdemucs_6s")
    print("      Demucs htdemucs_6s siap.")


def download_beat_this() -> None:
    print("[2/3] Mengunduh model Beat This! (final0) ...")
    from beat_this.inference import File2Beats

    File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    print("      Beat This! final0 siap.")


def download_yourmt3() -> None:
    print("[3/3] Menyiapkan YourMT3+ (YPTF.MoE+Multi) dari Hugging Face ...")
    ckpt = ensure_yourmt3_checkpoint()
    print(f"      YourMT3+ siap di {ckpt}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unduh seluruh model AI ke cache lokal (di luar Git)."
    )
    parser.add_argument("--skip-demucs", action="store_true", help="Lewati model Demucs")
    parser.add_argument("--skip-beat-this", action="store_true", help="Lewati model Beat This!")
    parser.add_argument("--skip-yourmt3", action="store_true", help="Lewati model YourMT3+")
    args = parser.parse_args()

    if not args.skip_demucs:
        download_demucs()
    if not args.skip_beat_this:
        download_beat_this()
    if not args.skip_yourmt3:
        download_yourmt3()

    print("\nSemua model AI telah tersedia di cache lokal dan tidak ikut masuk ke Git.")


if __name__ == "__main__":
    main()
