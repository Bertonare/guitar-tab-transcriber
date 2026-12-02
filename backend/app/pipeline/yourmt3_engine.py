"""YourMT3+ (YPTF.MoE+Multi) transcription engine with VRAM/RAM offload support."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from app.pipeline.models import NoteEvent


YOURMT3_DIR = Path(__file__).resolve().parent.parent.parent / "third_party" / "yourmt3"
CKPT_EXP_ID = "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
CKPT_REL_PATH = f"amt/logs/2024/{CKPT_EXP_ID}/checkpoints/last.ckpt"
CKPT_LOCAL_PATH = YOURMT3_DIR / CKPT_REL_PATH
HF_REPO_ID = "mimbres/YourMT3"


def ensure_yourmt3_source() -> Path:
    """Shallow-clone mimbres/YourMT3 source (skipping Git LFS weights) if absent."""
    if (YOURMT3_DIR / "amt" / "src").exists():
        return YOURMT3_DIR

    YOURMT3_DIR.parent.mkdir(parents=True, exist_ok=True)
    if YOURMT3_DIR.exists():
        import shutil

        shutil.rmtree(YOURMT3_DIR)

    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    proc = subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            f"https://huggingface.co/spaces/{HF_REPO_ID}",
            str(YOURMT3_DIR),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0 or not (YOURMT3_DIR / "amt" / "src").exists():
        raise RuntimeError(
            f"Gagal mengunduh source YourMT3+ dari Hugging Face: {(proc.stderr or proc.stdout)[-600:]}"
        )
    return YOURMT3_DIR


def ensure_yourmt3_checkpoint() -> Path:
    """Download the YPTF.MoE+Multi checkpoint (~561MB) if only the Git LFS pointer exists."""
    ensure_yourmt3_source()

    if CKPT_LOCAL_PATH.exists() and CKPT_LOCAL_PATH.stat().st_size > 10_000_000:
        return CKPT_LOCAL_PATH

    from huggingface_hub import hf_hub_download

    downloaded = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="space",
            filename=CKPT_REL_PATH,
        )
    )
    CKPT_LOCAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if CKPT_LOCAL_PATH.exists() or CKPT_LOCAL_PATH.is_symlink():
        CKPT_LOCAL_PATH.unlink()
    CKPT_LOCAL_PATH.symlink_to(downloaded)
    return CKPT_LOCAL_PATH


def _run_worker(wav_path: Path, out_json: Path, force_cpu: bool = False) -> None:
    """Worker entrypoint executed in an isolated subprocess to guarantee VRAM cleanup."""
    import types

    src_dir = str(YOURMT3_DIR / "amt" / "src")
    sys.path.insert(0, src_dir)
    sys.path.insert(0, str(YOURMT3_DIR))
    os.chdir(str(YOURMT3_DIR))

    # Avoid protobuf>=5 conflict from wandb (unused during inference)
    wandb_stub = types.ModuleType("wandb")
    wandb_stub.Table = lambda *a, **kw: None  # type: ignore[attr-defined]
    sys.modules.setdefault("wandb", wandb_stub)

    import soundfile as sf
    import torch
    import torchaudio
    from model_helper import load_model_checkpoint
    from utils.audio import slice_padded_array
    from utils.event2note import merge_zipped_note_events_and_ties_to_notes
    from utils.note2event import mix_notes

    checkpoint_arg = f"{CKPT_EXP_ID}@last.ckpt"
    args = [
        checkpoint_arg,
        "-p", "2024",
        "-tk", "mc13_full_plus_256",
        "-dec", "multi-t5",
        "-nl", "26",
        "-enc", "perceiver-tf",
        "-sqr", "1",
        "-ff", "moe",
        "-wf", "4",
        "-nmoe", "8",
        "-kmoe", "2",
        "-act", "silu",
        "-epe", "rope",
        "-rp", "1",
        "-ac", "spec",
        "-hop", "300",
        "-atc", "1",
        "-pr", "16" if torch.cuda.is_available() and not force_cpu else "32",
    ]

    # Load weights into system RAM first
    model = load_model_checkpoint(args=args, device="cpu")

    wav_data, sr = sf.read(str(wav_path), dtype="float32")
    if wav_data.ndim > 1:
        wav_data = wav_data.mean(axis=1)
    audio = torch.from_numpy(wav_data).unsqueeze(0)
    if sr != model.audio_cfg["sample_rate"]:
        audio = torchaudio.functional.resample(audio, sr, model.audio_cfg["sample_rate"])

    # Keep all segments in System RAM; inference_file streams mini-batches to device
    audio_segments = slice_padded_array(
        audio, model.audio_cfg["input_frames"], model.audio_cfg["input_frames"]
    )
    audio_segments = torch.from_numpy(audio_segments.astype("float32")).unsqueeze(1)

    use_cuda = torch.cuda.is_available() and not force_cpu
    pred_token_arr = None

    if use_cuda:
        for bsz in (2, 1):
            try:
                model = model.to("cuda")
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    pred_token_arr, _ = model.inference_file(bsz=bsz, audio_segments=audio_segments)
                break
            except torch.cuda.OutOfMemoryError:
                model = model.to("cpu")
                torch.cuda.empty_cache()
                pred_token_arr = None

    if pred_token_arr is None:
        # Automatic offload fallback to System RAM + multi-core CPU
        model = model.to("cpu").float()
        with torch.inference_mode():
            pred_token_arr, _ = model.inference_file(bsz=2, audio_segments=audio_segments)

    num_channels = model.task_manager.num_decoding_channels
    n_items = audio_segments.shape[0]
    start_secs_file = [
        model.audio_cfg["input_frames"] * i / model.audio_cfg["sample_rate"]
        for i in range(n_items)
    ]

    pred_notes_in_file = []
    for ch in range(num_channels):
        pred_token_arr_ch = [arr[:, ch, :] for arr in pred_token_arr]
        zipped_note_events_and_tie, _, _ = model.task_manager.detokenize_list_batches(
            pred_token_arr_ch, start_secs_file, return_events=True
        )
        pred_notes_ch, _ = merge_zipped_note_events_and_ties_to_notes(zipped_note_events_and_tie)
        pred_notes_in_file.append(pred_notes_ch)

    pred_notes = mix_notes(pred_notes_in_file)

    pitched = [n for n in pred_notes if not getattr(n, "is_drum", False)]
    # Prefer GM guitar programs (24..31) when present; otherwise keep all pitched instruments
    guitar_only = [n for n in pitched if 24 <= int(getattr(n, "program", 0)) <= 31]
    chosen = guitar_only if len(guitar_only) >= max(8, int(len(pitched) * 0.25)) else pitched

    serializable = [
        {
            "pitch": int(n.pitch),
            "start_sec": float(n.onset),
            "end_sec": max(float(n.onset) + 0.05, float(n.offset)),
            "velocity": int(max(1, min(127, n.velocity if n.velocity > 1 else 90))),
        }
        for n in chosen
    ]
    out_json.write_text(json.dumps(serializable), encoding="utf-8")


def transcribe_with_yourmt3(
    wav_path: Path,
    work_dir: Path,
    force_cpu: bool = False,
) -> list[NoteEvent]:
    """Run YourMT3+ in an isolated subprocess with GPU->RAM fallback and clean VRAM release."""
    ensure_yourmt3_checkpoint()
    out_json = work_dir / "yourmt3_notes.json"
    out_json.unlink(missing_ok=True)

    backend_root = Path(__file__).resolve().parent.parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(backend_root)

    cmd = [
        sys.executable,
        "-m",
        "app.pipeline.yourmt3_engine",
        str(wav_path),
        str(out_json),
    ]
    if force_cpu:
        cmd.append("--cpu")

    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(
            f"YourMT3+ gagal memproses audio: {(proc.stderr or proc.stdout)[-800:]}"
        )

    raw_items = json.loads(out_json.read_text(encoding="utf-8"))
    return [
        NoteEvent(
            pitch=int(item["pitch"]),
            start_sec=float(item["start_sec"]),
            end_sec=float(item["end_sec"]),
            velocity=int(item["velocity"]),
        )
        for item in raw_items
    ]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python -m app.pipeline.yourmt3_engine <wav_path> <out_json> [--cpu]")
    _wav = Path(sys.argv[1]).resolve()
    _out = Path(sys.argv[2]).resolve()
    _force_cpu = "--cpu" in sys.argv[3:]
    _run_worker(_wav, _out, force_cpu=_force_cpu)
