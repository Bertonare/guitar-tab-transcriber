"""End-to-end orchestration from MP3 input to Guitar Tab & Sheet Music files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.pipeline.audio import (
    normalize_audio_to_wav,
    preprocess_guitar_audio,
    release_gpu_memory,
    separate_guitar_stem,
    track_beats_and_downbeats,
    verify_notes_with_cqt,
)
from app.pipeline.chords import detect_measure_chords
from app.pipeline.exporters import (
    export_ascii_tab,
    export_gp5,
    export_midi,
    export_musicxml,
    export_pianoroll_json,
)
from app.pipeline.fretboard import assign_fretboard_positions
from app.pipeline.models import TranscriptionScore
from app.pipeline.quantizer import (
    clean_note_events,
    estimate_key_signature,
    quantize_notes_to_measures,
)
from app.pipeline.tunings import get_tuning
from app.pipeline.yourmt3_engine import transcribe_with_yourmt3


ProgressHook = Callable[[str, int, str], None]


@dataclass
class TranscriptionOptions:
    """User-configurable options for the transcription pipeline."""

    title: str = "Untitled Guitar Tab"
    tuning_id: str = "standard"
    capo: int = 0
    solo_guitar: bool = False
    subdivision: int = 4  # 1=1/4, 2=1/8, 3=1/8 Triplet, 4=1/16
    dsp_preprocess: bool = True
    min_note_duration_ms: float = 55.0
    min_velocity: int = 28


@dataclass
class TranscriptionArtifacts:
    """Paths and summary produced by the pipeline."""

    score: TranscriptionScore
    ascii_tab: str
    gp5_path: Path
    musicxml_path: Path
    midi_path: Path
    ascii_path: Path
    pianoroll_path: Path
    guitar_wav_path: Path


def _noop_progress(stage: str, percent: int, message: str) -> None:
    return None


def run_transcription_pipeline(
    input_audio_path: Path,
    work_dir: Path,
    options: TranscriptionOptions | None = None,
    on_progress: ProgressHook | None = None,
) -> TranscriptionArtifacts:
    """Execute the full MP3 -> Guitar Tab & Sheet Music pipeline."""
    opts = options or TranscriptionOptions(title=input_audio_path.stem)
    progress = on_progress or _noop_progress
    work_dir.mkdir(parents=True, exist_ok=True)
    tuning = get_tuning(opts.tuning_id)

    # 1. Decode & normalize audio
    progress("preprocessing", 10, "Mengonversi audio ke WAV 44.1kHz...")
    normalized_wav = work_dir / "normalized.wav"
    normalize_audio_to_wav(input_audio_path, normalized_wav)

    # 2. Source separation (optional bypass for solo guitar recordings)
    if opts.solo_guitar:
        progress("separation", 26, "Mode gitar solo: melewati pemisahan band...")
        guitar_wav = normalized_wav
    else:
        progress("separation", 22, "Memisahkan stem gitar dari lagu (Demucs htdemucs_6s)...")
        stems_dir = work_dir / "stems"
        guitar_wav = separate_guitar_stem(normalized_wav, stems_dir)

    # 2b. Guitar audio DSP preprocessing (HPF 72Hz + Peak Norm + HPSS)
    amt_input_wav = guitar_wav
    if opts.dsp_preprocess:
        progress("dsp_cleaning", 38, "Membersihkan audio gitar (HPF 72Hz + HPSS)...")
        amt_input_wav = preprocess_guitar_audio(
            guitar_wav, work_dir / "guitar_dsp.wav", highpass_hz=72.0, apply_hpss=True
        )

    # 3. Beat & downbeat tracking on the full normalized mix
    progress("beat_tracking", 50, "Mendeteksi tempo, ketukan, dan birama...")
    beat_grid = track_beats_and_downbeats(normalized_wav)
    release_gpu_memory()

    # 4. Audio-to-MIDI transcription (YourMT3+ with VRAM->RAM offload)
    progress("transcription", 66, "Mentranskripsi dengan YourMT3+ (GPU FP16 / RAM fallback)...")
    raw_notes = transcribe_with_yourmt3(amt_input_wav, work_dir=work_dir)

    # 5. Clean, CQT-verify, quantize, and assign ergonomic fretboard positions
    progress("optimization", 82, "Verifikasi spektral CQT, pembersihan MIDI, dan optimasi fret...")
    verified_notes = verify_notes_with_cqt(raw_notes, amt_input_wav)
    cleaned_notes = clean_note_events(
        verified_notes,
        tuning=tuning,
        capo=opts.capo,
        min_duration_sec=opts.min_note_duration_ms / 1000.0,
        min_velocity=opts.min_velocity,
    )
    measures, time_sig = quantize_notes_to_measures(
        cleaned_notes,
        beat_grid=beat_grid,
        subdivision=opts.subdivision,
    )
    measures = assign_fretboard_positions(
        measures,
        tuning=tuning,
        capo=opts.capo,
    )
    key_sig = estimate_key_signature(cleaned_notes)
    measures = detect_measure_chords(
        measures,
        key_signature=key_sig,
        num_strings=tuning.num_strings,
        capo=opts.capo,
    )

    chord_sequence = [c.name for m in measures for c in m.chords]
    total_quantized = sum(len(m.notes) for m in measures)
    score = TranscriptionScore(
        title=opts.title or input_audio_path.stem,
        tuning_name=tuning.label,
        tuning_midi_high_to_low=list(tuning.midi_high_to_low),
        capo=opts.capo,
        bpm=beat_grid.bpm,
        time_signature=time_sig,
        key_signature=key_sig,
        measures=measures,
        stats={
            "raw_notes": len(raw_notes),
            "cqt_verified_notes": len(verified_notes),
            "cleaned_notes": len(cleaned_notes),
            "quantized_notes": total_quantized,
            "measures": len(measures),
            "beat_tracker": beat_grid.source,
            "amt_engine": "yourmt3",
            "chord_changes": len(chord_sequence),
            "chords_preview": " -> ".join(chord_sequence[:12]),
        },
    )

    # 6. Export to GP5, MusicXML, MIDI, ASCII Tab, and Piano Roll JSON
    progress("exporting", 92, "Membuat file Guitar Pro (.gp5), MusicXML, MIDI, dan Piano Roll...")
    out_dir = work_dir / "output"
    gp5_path = export_gp5(score, out_dir / "tab.gp5")
    musicxml_path = export_musicxml(score, out_dir / "score.musicxml")
    midi_path = export_midi(score, out_dir / "guitar.mid")
    ascii_path = out_dir / "tab.txt"
    ascii_tab = export_ascii_tab(score, ascii_path)
    pianoroll_path = export_pianoroll_json(score, out_dir / "pianoroll.json")

    progress("completed", 100, "Selesai! Tab dan partitur siap dilihat dan diunduh.")
    return TranscriptionArtifacts(
        score=score,
        ascii_tab=ascii_tab,
        gp5_path=gp5_path,
        musicxml_path=musicxml_path,
        midi_path=midi_path,
        ascii_path=ascii_path,
        pianoroll_path=pianoroll_path,
        guitar_wav_path=guitar_wav,
    )
