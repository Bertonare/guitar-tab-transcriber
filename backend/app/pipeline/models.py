"""Data models for the transcription pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class NoteEvent:
    """Raw note detected from audio before quantization and fretboard mapping."""

    pitch: int
    start_sec: float
    end_sec: float
    velocity: int = 80
    bend_semitones: float = 0.0

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass
class QuantizedNote:
    """A rhythm-quantized note with optional guitar string/fret assignment."""

    pitch: int
    measure_index: int
    beat_in_measure: float
    duration_beats: float
    velocity: int = 80
    string: Optional[int] = None  # 1 = highest string (E4), 6 = lowest string (E2)
    fret: Optional[int] = None
    bend_semitones: float = 0.0


@dataclass
class ChordAnnotation:
    """Detected chord symbol anchored to a beat inside a measure."""

    beat_in_measure: float
    name: str
    root_pc: int  # 0..11 (C=0), relative to capo when capo > 0
    quality: str  # major, minor, 7, maj7, m7, sus4, sus2, dim, aug, 5
    use_sharps: bool = True
    bass_pc: int | None = None
    sounding_name: str | None = None
    frets_high_to_low: list[int] = field(default_factory=lambda: [-1] * 6)


@dataclass
class Measure:
    """A single musical bar containing quantized notes and optional chord annotations."""

    index: int
    bpm: float
    time_signature: tuple[int, int] = (4, 4)
    notes: list[QuantizedNote] = field(default_factory=list)
    chords: list[ChordAnnotation] = field(default_factory=list)


@dataclass
class BeatGrid:
    """Beat and downbeat structure extracted from the audio."""

    beats: list[float]
    downbeats: list[float]
    bpm: float
    time_signature: tuple[int, int] = (4, 4)
    source: str = "librosa"


@dataclass
class TranscriptionScore:
    """Complete structured score ready for GP5, MusicXML, MIDI, and ASCII export."""

    title: str
    tuning_name: str
    tuning_midi_high_to_low: list[int]  # [string 1, ..., string 6]
    capo: int
    bpm: float
    time_signature: tuple[int, int]
    key_signature: str
    measures: list[Measure]
    stats: dict[str, float | int | str] = field(default_factory=dict)
