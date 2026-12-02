"""Unit and end-to-end tests for the Guitar Tab & Sheet Music transcription pipeline."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import time
import wave
import xml.etree.ElementTree as ET

import guitarpro
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.pipeline.audio import get_ffmpeg_executable
from app.pipeline.chords import detect_measure_chords
from app.pipeline.exporters import (
    export_ascii_tab,
    export_gp5,
    export_midi,
    export_musicxml,
)
from app.pipeline.fretboard import assign_fretboard_positions
from app.pipeline.models import BeatGrid, NoteEvent, TranscriptionScore
from app.pipeline.orchestrator import TranscriptionOptions, run_transcription_pipeline
from app.pipeline.quantizer import clean_note_events, quantize_notes_to_measures
from app.pipeline.tunings import get_tuning


def _synthesize_guitar_mp3(mp3_path: Path, sample_rate: int = 22050) -> None:
    """Generate a realistic plucked guitar chord + melody MP3 using Karplus-Strong-like decay."""
    # Sequence at 120 BPM (0.5s per beat): E2(82.41Hz), A2(110Hz), D3(146.83Hz), G3(196Hz), B3(246.94Hz), E4(329.63Hz)
    notes = [
        (82.41, 0.0, 0.45),
        (110.00, 0.5, 0.45),
        (146.83, 1.0, 0.45),
        (196.00, 1.5, 0.45),
        (246.94, 2.0, 0.45),
        (329.63, 2.5, 0.90),
    ]
    total_sec = 4.0
    t = np.linspace(0, total_sec, int(sample_rate * total_sec), endpoint=False)
    signal = np.zeros_like(t)

    for freq, start, dur in notes:
        mask = (t >= start) & (t < start + dur)
        local_t = t[mask] - start
        env = np.exp(-local_t * 5.0) * np.minimum(1.0, local_t / 0.01)
        # Add harmonics for realistic guitar timbre
        tone = (
            1.0 * np.sin(2 * math.pi * freq * local_t)
            + 0.45 * np.sin(2 * math.pi * 2 * freq * local_t)
            + 0.2 * np.sin(2 * math.pi * 3 * freq * local_t)
        )
        signal[mask] += 0.4 * env * tone

    pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)
    wav_path = mp3_path.with_suffix(".wav")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    ffmpeg_exe = get_ffmpeg_executable()
    proc = subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(wav_path), "-b:a", "192k", str(mp3_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"
    wav_path.unlink(missing_ok=True)


def test_clean_and_quantize_notes():
    tuning = get_tuning("standard")
    raw = [
        # Valid notes at 120 BPM (0.5s/beat)
        NoteEvent(pitch=40, start_sec=0.0, end_sec=0.45, velocity=90),
        NoteEvent(pitch=45, start_sec=0.5, end_sec=0.95, velocity=85),
        # Distinct repeated plucks of the same pitch -> both must be preserved!
        NoteEvent(pitch=50, start_sec=1.0, end_sec=1.24, velocity=80),
        NoteEvent(pitch=50, start_sec=1.25, end_sec=1.48, velocity=82),
        # Near-simultaneous double-trigger of same pitch (<=40ms) -> deduplicated
        NoteEvent(pitch=50, start_sec=1.27, end_sec=1.45, velocity=60),
        # Ghost note (<55ms) -> dropped
        NoteEvent(pitch=60, start_sec=1.6, end_sec=1.62, velocity=70),
        # Out of range low note -> dropped
        NoteEvent(pitch=24, start_sec=0.0, end_sec=0.5, velocity=90),
        # Too quiet -> dropped
        NoteEvent(pitch=55, start_sec=1.5, end_sec=1.9, velocity=10),
    ]
    cleaned = clean_note_events(raw, tuning=tuning)
    assert [n.pitch for n in cleaned] == [40, 45, 50, 50]

    beat_grid = BeatGrid(
        beats=[0.0, 0.5, 1.0, 1.5, 2.0],
        downbeats=[0.0, 2.0],
        bpm=120.0,
        time_signature=(4, 4),
    )
    measures, time_sig = quantize_notes_to_measures(cleaned, beat_grid, subdivision=4)
    assert time_sig == (4, 4)
    assert len(measures) == 1
    assert [n.beat_in_measure for n in measures[0].notes] == [0.0, 1.0, 2.0, 2.5]


def test_fretboard_viterbi_and_exporters(tmp_path: Path):
    tuning = get_tuning("standard")
    # C major chord (C3=48, E3=52, G3=55, C4=60, E4=64) followed by open G3->A3->B3
    raw = [
        NoteEvent(pitch=48, start_sec=0.0, end_sec=0.95, velocity=90),
        NoteEvent(pitch=52, start_sec=0.0, end_sec=0.95, velocity=90),
        NoteEvent(pitch=55, start_sec=0.0, end_sec=0.95, velocity=90),
        NoteEvent(pitch=60, start_sec=0.0, end_sec=0.95, velocity=90),
        NoteEvent(pitch=64, start_sec=0.0, end_sec=0.95, velocity=90),
        NoteEvent(pitch=55, start_sec=1.0, end_sec=1.45, velocity=85),
        NoteEvent(pitch=57, start_sec=1.5, end_sec=1.95, velocity=85),
    ]
    beat_grid = BeatGrid(
        beats=[0.0, 0.5, 1.0, 1.5, 2.0],
        downbeats=[0.0, 2.0],
        bpm=120.0,
    )
    measures, time_sig = quantize_notes_to_measures(raw, beat_grid, subdivision=4)
    measures = assign_fretboard_positions(measures, tuning=tuning)
    measures = detect_measure_chords(measures, key_signature="C major", num_strings=tuning.num_strings)

    # All 5 notes of C major chord must be on distinct strings in low position (frets 0-3)
    chord_notes = [n for n in measures[0].notes if n.beat_in_measure == 0.0]
    assert len(chord_notes) == 5
    strings = [n.string for n in chord_notes]
    frets = [n.fret for n in chord_notes]
    assert len(set(strings)) == 5
    assert all(f is not None and 0 <= f <= 5 for f in frets)
    assert any(c.name == "C" for c in measures[0].chords)

    score = TranscriptionScore(
        title="Test C Major",
        tuning_name=tuning.label,
        tuning_midi_high_to_low=list(tuning.midi_high_to_low),
        capo=0,
        bpm=120.0,
        time_signature=time_sig,
        key_signature="C major",
        measures=measures,
    )

    gp5_path = export_gp5(score, tmp_path / "test.gp5")
    xml_path = export_musicxml(score, tmp_path / "test.musicxml")
    mid_path = export_midi(score, tmp_path / "test.mid")
    ascii_text = export_ascii_tab(score, tmp_path / "test.txt")

    assert gp5_path.exists() and gp5_path.stat().st_size > 0
    parsed_gp = guitarpro.parse(str(gp5_path))
    assert parsed_gp.title == "Test C Major"
    assert len(parsed_gp.tracks[0].measures) == 1
    gp_chords = [b.effect.chord.name for b in parsed_gp.tracks[0].measures[0].voices[0].beats if b.effect.chord]
    assert "C" in gp_chords

    assert xml_path.exists()
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    assert root.findtext(".//staves") == "2"
    clefs = [el.text for el in root.findall(".//clef/sign")]
    assert "G" in clefs and "TAB" in clefs
    assert len(root.findall(".//technical/fret")) >= 5
    assert root.findtext(".//harmony/root/root-step") == "C"

    assert mid_path.exists() and mid_path.stat().st_size > 0
    assert "M1" in ascii_text and "E |" in ascii_text


def test_end_to_end_mp3_pipeline_solo_mode(tmp_path: Path):
    mp3_path = tmp_path / "synth_guitar.mp3"
    _synthesize_guitar_mp3(mp3_path)

    artifacts = run_transcription_pipeline(
        input_audio_path=mp3_path,
        work_dir=tmp_path / "work",
        options=TranscriptionOptions(
            title="Synth Guitar",
            tuning_id="standard",
            solo_guitar=True,
            subdivision=4,
        ),
    )

    assert artifacts.gp5_path.exists()
    assert artifacts.musicxml_path.exists()
    assert artifacts.midi_path.exists()
    assert artifacts.ascii_path.exists()
    assert artifacts.score.stats["raw_notes"] >= 3
    assert artifacts.score.stats["quantized_notes"] >= 3


def test_fastapi_endpoints_with_mp3(tmp_path: Path):
    mp3_path = tmp_path / "api_test.mp3"
    _synthesize_guitar_mp3(mp3_path)

    client = TestClient(app)
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    with mp3_path.open("rb") as f:
        res = client.post(
            "/api/transcribe",
            files={"file": ("api_test.mp3", f, "audio/mpeg")},
            data={
                "title": "API Guitar Test",
                "tuning_id": "standard",
                "capo": "0",
                "solo_guitar": "true",
                "subdivision": "4",
            },
        )
    assert res.status_code == 200
    job_id = res.json()["job_id"]

    # Poll until job finishes
    final_data = None
    for _ in range(60):
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        final_data = poll.json()
        if final_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    assert final_data is not None
    assert final_data["status"] == "completed", f"Job failed: {final_data}"
    assert "gp5" in final_data["available_files"]
    assert "musicxml" in final_data["available_files"]
    assert "pianoroll" in final_data["available_files"]

    gp5_res = client.get(f"/api/jobs/{job_id}/files/gp5")
    assert gp5_res.status_code == 200
    assert len(gp5_res.content) > 100

    xml_res = client.get(f"/api/jobs/{job_id}/files/musicxml")
    assert xml_res.status_code == 200
    assert "<score-partwise" in xml_res.text

    pr_res = client.get(f"/api/jobs/{job_id}/files/pianoroll")
    assert pr_res.status_code == 200
    pr_json = pr_res.json()
    assert pr_json["bpm"] > 0
    assert len(pr_json["notes"]) >= 3
    assert {"pitch", "note_name", "start_beat", "duration_beats", "velocity"}.issubset(
        pr_json["notes"][0].keys()
    )


def test_capo_transposes_chords_to_match_fretboard_shapes():
    tuning = get_tuning("standard")
    # Sounding C# major triad/voicing (C#3=49, F3=53, G#3=56, C#4=61, F4=65)
    # With Capo 1, fretboard plays open C-shape (frets 0,1,0,2,3) and chord must read 'C'!
    raw = [
        NoteEvent(pitch=49, start_sec=0.0, end_sec=1.5, velocity=90),
        NoteEvent(pitch=53, start_sec=0.0, end_sec=1.5, velocity=90),
        NoteEvent(pitch=56, start_sec=0.0, end_sec=1.5, velocity=90),
        NoteEvent(pitch=61, start_sec=0.0, end_sec=1.5, velocity=90),
        NoteEvent(pitch=65, start_sec=0.0, end_sec=1.5, velocity=90),
    ]
    beat_grid = BeatGrid(beats=[0.0, 0.5, 1.0, 1.5, 2.0], downbeats=[0.0, 2.0], bpm=120.0)
    measures, _ = quantize_notes_to_measures(raw, beat_grid, subdivision=4)
    measures = assign_fretboard_positions(measures, tuning=tuning, capo=1)
    measures = detect_measure_chords(measures, key_signature="C# major", num_strings=6, capo=1)

    assert len(measures[0].chords) == 1
    assert measures[0].chords[0].name == "C"
    assert measures[0].chords[0].sounding_name == "C#"
    assert all(n.fret is not None and 0 <= n.fret <= 3 for n in measures[0].notes)


def test_harmonic_overtone_suppression_prevents_high_fret_spikes():
    tuning = get_tuning("standard")
    raw = [
        # Real lower fundamental D#4 (63) & C5 (72)
        NoteEvent(pitch=63, start_sec=0.0, end_sec=0.4, velocity=65),
        # Weak 2-octave overtone ghost D#6 (87) -> would land on fret 22 without suppression
        NoteEvent(pitch=87, start_sec=0.01, end_sec=0.22, velocity=34),
        NoteEvent(pitch=72, start_sec=1.0, end_sec=1.4, velocity=72),
        # Weak 1-octave overtone ghost C6 (84) -> would land on fret 20 without suppression
        NoteEvent(pitch=84, start_sec=1.01, end_sec=1.24, velocity=43),
        # Genuine high melody note E5 (76) with strong velocity and no stronger octave fundamental
        NoteEvent(pitch=76, start_sec=2.0, end_sec=2.5, velocity=82),
    ]
    cleaned = clean_note_events(raw, tuning=tuning, capo=1)
    assert [n.pitch for n in cleaned] == [63, 72, 76]


def test_semitone_bleed_and_sub_octave_ghost_suppression():
    tuning = get_tuning("standard")
    raw = [
        # Real note E4 (64) vel=90
        NoteEvent(pitch=64, start_sec=0.0, end_sec=0.5, velocity=90),
        # Weak semitone bleed F4 (65) vel=40 at same onset -> dropped
        NoteEvent(pitch=65, start_sec=0.01, end_sec=0.3, velocity=40),
        # Short faint sub-octave thump E3 (52) vel=32 dur=0.07s -> dropped
        NoteEvent(pitch=52, start_sec=0.01, end_sec=0.08, velocity=32),
        # Genuine bass note E2 (40) vel=82 dur=0.8s -> kept!
        NoteEvent(pitch=40, start_sec=0.0, end_sec=0.8, velocity=82),
    ]
    cleaned = clean_note_events(raw, tuning=tuning)
    assert sorted(n.pitch for n in cleaned) == [40, 64]


def test_triplet_quantization_and_two_voice_export(tmp_path: Path):
    tuning = get_tuning("standard")
    # Bar 1: bass E2 sustained 2 beats + triplet eighth melody at 0, 1/3, 2/3 beat (2 voices)
    # Bar 2 (at 2.0s): only upper melody E4 (1 voice) -> Voice 2 must still have rest beats for alphaTab
    raw = [
        NoteEvent(pitch=40, start_sec=0.0, end_sec=1.0, velocity=90),
        NoteEvent(pitch=64, start_sec=0.0, end_sec=0.16, velocity=85),
        NoteEvent(pitch=67, start_sec=1.0 / 6.0, end_sec=0.33, velocity=85),
        NoteEvent(pitch=69, start_sec=2.0 / 6.0, end_sec=0.50, velocity=85),
        NoteEvent(pitch=64, start_sec=2.0, end_sec=2.5, velocity=85),
    ]
    beat_grid = BeatGrid(
        beats=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        downbeats=[0.0, 2.0, 4.0],
        bpm=120.0,
    )
    measures, time_sig = quantize_notes_to_measures(raw, beat_grid, subdivision=3)
    measures = assign_fretboard_positions(measures, tuning=tuning)

    score = TranscriptionScore(
        title="Triplet Two-Voice",
        tuning_name=tuning.label,
        tuning_midi_high_to_low=list(tuning.midi_high_to_low),
        capo=0,
        bpm=120.0,
        time_signature=time_sig,
        key_signature="E minor",
        measures=measures,
    )
    gp5_path = export_gp5(score, tmp_path / "triplet.gp5")
    xml_path = export_musicxml(score, tmp_path / "triplet.musicxml")

    parsed_gp = guitarpro.parse(str(gp5_path))
    assert len(parsed_gp.tracks[0].measures) == 2
    m0 = parsed_gp.tracks[0].measures[0]
    m1 = parsed_gp.tracks[0].measures[1]
    assert len(m0.voices[0].beats) >= 3
    assert len(m0.voices[1].beats) >= 1  # Bass in Voice 2
    assert len(m1.voices[1].beats) >= 1  # Rest beats in Voice 2 so alphaTab nextVoice never undefined
    assert any(b.duration.tuplet.enters == 3 for b in m0.voices[0].beats)

    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    assert root.find(".//time-modification/actual-notes") is not None
    assert "2" in [el.text for el in root.findall(".//note/voice")]
