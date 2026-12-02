"""Audio decoding, DSP preprocessing, source separation, beat tracking, and AMT."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Callable

from app.pipeline.models import BeatGrid, NoteEvent


ProgressCallback = Callable[[str, int, str], None]


def release_gpu_memory() -> None:
    """Force garbage collection and release cached CUDA VRAM between pipeline stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def get_ffmpeg_executable() -> str:
    """Locate ffmpeg from system PATH or imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg tidak ditemukan di sistem maupun imageio-ffmpeg."
        ) from exc


def normalize_audio_to_wav(
    input_path: Path,
    output_wav: Path,
    sample_rate: int = 44100,
) -> Path:
    """Convert any MP3/audio file into a standard stereo 44.1kHz PCM WAV."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_executable()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not output_wav.exists():
        raise RuntimeError(f"Gagal mengonversi audio dengan ffmpeg: {proc.stderr[-500:]}")
    return output_wav


def preprocess_guitar_audio(
    input_wav: Path,
    output_wav: Path,
    highpass_hz: float = 72.0,
    apply_hpss: bool = True,
) -> Path:
    """Apply HPF (sub-bass rumble removal), peak normalization, and HPSS transient taming."""
    import librosa
    import numpy as np
    from scipy.signal import butter, sosfiltfilt
    import soundfile as sf

    data, sr = sf.read(str(input_wav), dtype="float32")
    if data.ndim > 1:
        y = np.mean(data, axis=1).astype(np.float32)
    else:
        y = data.astype(np.float32)

    if len(y) == 0:
        sf.write(str(output_wav), y, sr)
        return output_wav

    # Remove DC offset and sub-bass rumble/body thump below guitar E2 (82.4 Hz)
    y = y - float(np.mean(y))
    if highpass_hz > 0 and sr > highpass_hz * 2.5 and len(y) > 32:
        sos = butter(4, highpass_hz, btype="highpass", fs=sr, output="sos")
        y = sosfiltfilt(sos, y).astype(np.float32)

    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y * (0.75 / peak)

    if apply_hpss and len(y) > 4096:
        y_harm, y_perc = librosa.effects.hpss(y, margin=(1.0, 2.0))
        # Preserve pitched resonance while attenuating harsh pick-click transients
        y = (y_harm + 0.35 * y_perc).astype(np.float32)
        peak2 = float(np.max(np.abs(y)))
        if peak2 > 1e-6:
            y = y * (0.85 / peak2)

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), y, sr, subtype="PCM_16")
    return output_wav


def verify_notes_with_cqt(
    notes: list[NoteEvent],
    wav_path: Path,
    low_vel_cutoff: int = 50,
    min_rel_energy: float = 0.14,
) -> list[NoteEvent]:
    """Cross-check weak/borderline notes against CQT fundamental spectral energy."""
    if not notes:
        return notes

    try:
        import librosa
        import numpy as np

        y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
        if len(y) < 2048:
            return notes

        hop_length = 512
        min_midi = 36  # C2
        n_bins = 60  # C2 .. B6 (MIDI 36..95)
        cqt = np.abs(
            librosa.cqt(
                y,
                sr=sr,
                hop_length=hop_length,
                fmin=float(librosa.midi_to_hz(min_midi)),
                n_bins=n_bins,
                bins_per_octave=12,
            )
        )
        frame_peaks = np.maximum(np.max(cqt, axis=0), 1e-6)
        times = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sr, hop_length=hop_length)

        verified: list[NoteEvent] = []
        for n in notes:
            if n.velocity >= low_vel_cutoff:
                verified.append(n)
                continue
            bin_idx = n.pitch - min_midi
            if bin_idx < 0 or bin_idx >= n_bins:
                verified.append(n)
                continue

            i0 = int(np.searchsorted(times, max(0.0, n.start_sec - 0.02)))
            i1 = int(np.searchsorted(times, n.end_sec + 0.02))
            i0 = max(0, min(cqt.shape[1] - 1, i0))
            i1 = max(i0 + 1, min(cqt.shape[1], i1))

            rel_energy = float(np.max(cqt[bin_idx, i0:i1] / frame_peaks[i0:i1]))
            if rel_energy >= min_rel_energy:
                verified.append(n)
        return verified
    except Exception:
        return notes


def separate_guitar_stem(
    wav_path: Path,
    output_dir: Path,
    model_name: str = "htdemucs_6s",
    segment_sec: int = 7,
) -> Path:
    """Isolate the guitar stem using Demucs v4 (htdemucs_6s) with GPU->CPU fallback."""
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    ffmpeg_dir = str(Path(get_ffmpeg_executable()).parent)
    env["PATH"] = f"{ffmpeg_dir}:{env.get('PATH', '')}"

    def _run_demucs(device: str) -> subprocess.CompletedProcess[str]:
        cmd = [
            sys.executable,
            "-m",
            "demucs.separate",
            "-n",
            model_name,
            "--device",
            device,
            "--segment",
            str(segment_sec),
            "-o",
            str(output_dir),
            str(wav_path),
        ]
        return subprocess.run(cmd, capture_output=True, text=True, env=env)

    use_cuda = False
    try:
        import torch

        use_cuda = torch.cuda.is_available()
    except Exception:
        use_cuda = False

    proc = _run_demucs("cuda" if use_cuda else "cpu")
    if proc.returncode != 0 and use_cuda:
        proc = _run_demucs("cpu")

    release_gpu_memory()

    if proc.returncode != 0:
        raise RuntimeError(f"Demucs gagal memisahkan instrumen: {proc.stderr[-600:]}")

    stem_dir = output_dir / model_name / wav_path.stem
    guitar_wav = stem_dir / "guitar.wav"
    if guitar_wav.exists():
        return guitar_wav

    other_wav = stem_dir / "other.wav"
    if other_wav.exists():
        return other_wav

    raise FileNotFoundError(
        f"Stem guitar.wav tidak ditemukan di {stem_dir}. Isi folder: {list(stem_dir.glob('*'))}"
    )


def track_beats_and_downbeats(wav_path: Path) -> BeatGrid:
    """Extract beats, downbeats, and BPM using Beat This! with librosa fallback."""
    try:
        import torch
        from beat_this.inference import File2Beats

        device = "cuda" if torch.cuda.is_available() else "cpu"
        predictor = None
        try:
            predictor = File2Beats(checkpoint_path="final0", device=device, dbn=False)
            beats, downbeats = predictor(str(wav_path))
        except Exception:
            if device == "cuda":
                release_gpu_memory()
                predictor = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
                beats, downbeats = predictor(str(wav_path))
            else:
                raise
        finally:
            if predictor is not None:
                del predictor
            release_gpu_memory()

        beats_list = [float(b) for b in beats]
        downbeats_list = [float(d) for d in downbeats]
        bpm = _bpm_from_beats(beats_list)
        time_sig = _infer_time_signature_from_beats(beats_list, downbeats_list)
        return BeatGrid(
            beats=beats_list,
            downbeats=downbeats_list,
            bpm=bpm,
            time_signature=time_sig,
            source="beat_this",
        )
    except Exception:
        pass

    import librosa
    import numpy as np

    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()

    if isinstance(tempo, np.ndarray):
        bpm_val = float(tempo.item())
    else:
        bpm_val = float(tempo)

    if bpm_val <= 0 and len(beat_times) >= 2:
        bpm_val = _bpm_from_beats(beat_times)
    if bpm_val <= 0:
        bpm_val = 120.0

    downbeats = beat_times[::4] if beat_times else [0.0]
    return BeatGrid(
        beats=[float(b) for b in beat_times],
        downbeats=[float(d) for d in downbeats],
        bpm=round(bpm_val, 1),
        time_signature=(4, 4),
        source="librosa",
    )


def _infer_time_signature_from_beats(
    beats: list[float],
    downbeats: list[float],
) -> tuple[int, int]:
    """Infer time signature (2/4, 3/4, 4/4, or 6/8) from beat counts between downbeats."""
    if len(downbeats) < 2 or len(beats) < 4:
        return (4, 4)

    counts: list[int] = []
    for i in range(len(downbeats) - 1):
        d0, d1 = downbeats[i], downbeats[i + 1]
        in_bar = sum(1 for b in beats if d0 - 0.05 <= b < d1 - 0.05)
        if in_bar in (2, 3, 4, 6):
            counts.append(in_bar)

    if not counts:
        return (4, 4)
    counts.sort()
    beats_per_bar = counts[len(counts) // 2]
    if beats_per_bar == 6:
        return (6, 8)
    return (beats_per_bar, 4)


def _bpm_from_beats(beats: list[float]) -> float:
    """Calculate median BPM from a list of beat timestamps."""
    if len(beats) < 2:
        return 120.0
    diffs = [beats[i + 1] - beats[i] for i in range(len(beats) - 1)]
    valid = sorted(d for d in diffs if 0.2 <= d <= 2.0)
    if not valid:
        return 120.0
    median_diff = valid[len(valid) // 2]
    return round(60.0 / median_diff, 1)
