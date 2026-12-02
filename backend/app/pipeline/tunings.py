"""Guitar tuning definitions and fretboard coordinate helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GuitarTuning:
    """Represents a guitar tuning from string 1 (highest) to string N (lowest)."""

    id: str
    label: str
    # MIDI note numbers from string 1 (high E) to string 6 (low E)
    midi_high_to_low: tuple[int, ...]
    note_names_high_to_low: tuple[str, ...]

    @property
    def num_strings(self) -> int:
        return len(self.midi_high_to_low)

    def with_capo(self, capo: int) -> tuple[int, ...]:
        """Return effective open-string MIDI pitches shifted by capo."""
        if capo <= 0:
            return self.midi_high_to_low
        return tuple(p + capo for p in self.midi_high_to_low)

    def pitch_range(self, capo: int = 0, max_fret: int = 20) -> tuple[int, int]:
        """Return (min_midi_pitch, max_midi_pitch) playable in this tuning."""
        shifted = self.with_capo(capo)
        effective_max_fret = max(12, max_fret - capo)
        return min(shifted), max(shifted) + effective_max_fret


TUNINGS: dict[str, GuitarTuning] = {
    "standard": GuitarTuning(
        id="standard",
        label="Standard (E A D G B E)",
        midi_high_to_low=(64, 59, 55, 50, 45, 40),
        note_names_high_to_low=("E4", "B3", "G3", "D3", "A2", "E2"),
    ),
    "drop_d": GuitarTuning(
        id="drop_d",
        label="Drop D (D A D G B E)",
        midi_high_to_low=(64, 59, 55, 50, 45, 38),
        note_names_high_to_low=("E4", "B3", "G3", "D3", "A2", "D2"),
    ),
    "half_step_down": GuitarTuning(
        id="half_step_down",
        label="Half-Step Down (Eb Ab Db Gb Bb Eb)",
        midi_high_to_low=(63, 58, 54, 49, 44, 39),
        note_names_high_to_low=("Eb4", "Bb3", "Gb3", "Db3", "Ab2", "Eb2"),
    ),
    "dadgad": GuitarTuning(
        id="dadgad",
        label="DADGAD (D A D G A D)",
        midi_high_to_low=(62, 57, 55, 50, 45, 38),
        note_names_high_to_low=("D4", "A3", "G3", "D3", "A2", "D2"),
    ),
    "open_g": GuitarTuning(
        id="open_g",
        label="Open G (D G D G B D)",
        midi_high_to_low=(62, 59, 55, 50, 43, 38),
        note_names_high_to_low=("D4", "B3", "G3", "D3", "G2", "D2"),
    ),
}


def get_tuning(tuning_id: str) -> GuitarTuning:
    """Look up a tuning by ID, defaulting to standard if unknown."""
    return TUNINGS.get(tuning_id, TUNINGS["standard"])


def candidate_positions(
    midi_pitch: int,
    tuning_midi_high_to_low: tuple[int, ...],
    max_fret: int = 22,
) -> list[tuple[int, int]]:
    """Return all playable (string_1_indexed, fret) tuples for a MIDI pitch."""
    positions: list[tuple[int, int]] = []
    for idx, open_pitch in enumerate(tuning_midi_high_to_low):
        fret = midi_pitch - open_pitch
        if 0 <= fret <= max_fret:
            positions.append((idx + 1, fret))
    return positions
