"""CLI entrypoint for transcribing an MP3/audio file into Guitar Tab & Sheet Music."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.pipeline.orchestrator import TranscriptionOptions, run_transcription_pipeline
from app.pipeline.tunings import TUNINGS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Konversi file MP3/WAV menjadi Guitar Tab (.gp5, .txt) dan Partitur (.musicxml)."
    )
    parser.add_argument("audio_path", type=Path, help="Path ke file audio input (.mp3/.wav)")
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=None,
        help="Folder output (default: ./output/<nama_file>)",
    )
    parser.add_argument("--title", type=str, default=None, help="Judul lagu pada partitur")
    parser.add_argument(
        "--tuning",
        type=str,
        default="standard",
        choices=list(TUNINGS.keys()),
        help="Tuning gitar (default: standard)",
    )
    parser.add_argument("--capo", type=int, default=0, help="Posisi capo (0-12)")
    parser.add_argument(
        "--solo-guitar",
        action="store_true",
        help="Lewati source separation (gunakan jika audio sudah gitar solo)",
    )
    parser.add_argument(
        "--subdivision",
        type=int,
        default=4,
        choices=[1, 2, 3, 4],
        help="Grid kuantisasi per ketuk: 1=1/4, 2=1/8, 3=1/8 Triplet, 4=1/16 (default: 4)",
    )
    parser.add_argument(
        "--no-dsp",
        action="store_true",
        help="Matikan preprocessing DSP (HPF + HPSS)",
    )

    args = parser.parse_args()
    audio_path: Path = args.audio_path.resolve()
    if not audio_path.exists():
        raise SystemExit(f"File tidak ditemukan: {audio_path}")

    work_dir = (args.out_dir or (Path.cwd() / "output" / audio_path.stem)).resolve()
    options = TranscriptionOptions(
        title=args.title or audio_path.stem,
        tuning_id=args.tuning,
        capo=max(0, min(12, args.capo)),
        solo_guitar=args.solo_guitar,
        subdivision=args.subdivision,
        dsp_preprocess=not args.no_dsp,
    )

    def _print_progress(stage: str, percent: int, message: str) -> None:
        print(f"[{percent:3d}%] ({stage}) {message}")

    artifacts = run_transcription_pipeline(
        input_audio_path=audio_path,
        work_dir=work_dir,
        options=options,
        on_progress=_print_progress,
    )

    print("\n--- Ringkasan Hasil ---")
    print(f"Judul        : {artifacts.score.title}")
    print(f"Tempo        : {artifacts.score.bpm} BPM ({artifacts.score.time_signature[0]}/{artifacts.score.time_signature[1]})")
    print(f"Key          : {artifacts.score.key_signature}")
    print(f"Tuning       : {artifacts.score.tuning_name} (Capo {artifacts.score.capo})")
    print(f"Birama / Not : {artifacts.score.stats}")
    print(f"GP5          : {artifacts.gp5_path}")
    print(f"MusicXML     : {artifacts.musicxml_path}")
    print(f"MIDI         : {artifacts.midi_path}")
    print(f"ASCII Tab    : {artifacts.ascii_path}")


if __name__ == "__main__":
    main()
