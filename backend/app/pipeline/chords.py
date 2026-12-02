"""Harmonic chord recognition and guitar chord annotation per measure."""

from __future__ import annotations

import math

from app.pipeline.models import ChordAnnotation, Measure, QuantizedNote


SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

FLAT_KEYS = {
    "F major", "Bb major", "Eb major", "Ab major", "Db major", "Gb major", "Cb major",
    "D minor", "G minor", "C minor", "F minor", "Bb minor", "Eb minor", "Ab minor",
}

# (quality_id, display_suffix, intervals_from_root, complexity_penalty)
# Core triads (major, minor) are favored over colorings (sus2/sus4/7th) so passing
# melody notes don't cause excessive chord label jitter.
CHORD_TEMPLATES: tuple[tuple[str, str, tuple[int, ...], float], ...] = (
    ("major", "", (0, 4, 7), 0.0),
    ("minor", "m", (0, 3, 7), 0.0),
    ("7", "7", (0, 4, 7, 10), 0.34),
    ("m7", "m7", (0, 3, 7, 10), 0.36),
    ("maj7", "maj7", (0, 4, 7, 11), 0.44),
    ("sus4", "sus4", (0, 5, 7), 0.52),
    ("sus2", "sus2", (0, 2, 7), 0.56),
    ("dim", "dim", (0, 3, 6), 0.60),
    ("aug", "aug", (0, 4, 8), 0.65),
    ("5", "5", (0, 7), 0.78),
)


def _should_use_sharps(key_signature: str) -> bool:
    normalized = key_signature.strip().replace("-", "b")
    return normalized not in FLAT_KEYS


def _transpose_key_signature(key_signature: str, semitones: int) -> str:
    """Transpose a key signature string like 'C# major' by semitones."""
    if semitones % 12 == 0:
        return key_signature
    parts = key_signature.strip().replace("-", "b").split()
    if not parts:
        return key_signature
    tonic = parts[0]
    mode = parts[1] if len(parts) > 1 else "major"
    if tonic in SHARP_NAMES:
        pc = SHARP_NAMES.index(tonic)
    elif tonic in FLAT_NAMES:
        pc = FLAT_NAMES.index(tonic)
    else:
        return key_signature
    new_pc = (pc + semitones) % 12
    flat_pcs = {5, 10, 3, 8, 1} if mode == "major" else {2, 7, 0, 5, 10}
    table = FLAT_NAMES if new_pc in flat_pcs else SHARP_NAMES
    return f"{table[new_pc]} {mode}"


def _pc_name(pc: int, use_sharps: bool) -> str:
    table = SHARP_NAMES if use_sharps else FLAT_NAMES
    return table[pc % 12]


def _base_triad_family(quality: str) -> str:
    if quality in ("minor", "m7", "dim"):
        return "minor"
    if quality in ("major", "7", "maj7", "aug"):
        return "major"
    return quality


def _window_bass_pc(notes: list[QuantizedNote], capo: int = 0) -> int | None:
    if not notes:
        return None
    lowest = min(notes, key=lambda n: (n.pitch, n.beat_in_measure))
    return (lowest.pitch - capo) % 12


def _score_specific_template(
    pc_weights: list[float],
    total_weight: float,
    bass_pc: int,
    root_pc: int,
    intervals: tuple[int, ...],
    penalty: float,
) -> float:
    if pc_weights[root_pc] <= 0.0 or total_weight <= 1e-6:
        return -1e9
    chord_pcs = {(root_pc + iv) % 12 for iv in intervals}
    in_chord = sum(pc_weights[pc] for pc in chord_pcs)
    out_chord = total_weight - in_chord
    present_tones = sum(1 for pc in chord_pcs if pc_weights[pc] > 0.0)
    if present_tones < 2:
        return -1e9
    coverage = present_tones / len(chord_pcs)
    root_bass_bonus = 0.30 if root_pc == bass_pc else 0.0
    return (
        (in_chord / total_weight)
        - 0.65 * (out_chord / total_weight)
        + 0.35 * coverage
        + root_bass_bonus
        - penalty
    )


def _compute_pc_weights(
    notes: list[QuantizedNote],
    capo: int = 0,
) -> tuple[list[float], float, int] | None:
    if not notes:
        return None
    distinct_pcs = {(n.pitch - capo) % 12 for n in notes}
    if len(distinct_pcs) < 2:
        return None

    pc_weights = [0.0] * 12
    bass_pc = _window_bass_pc(notes, capo=capo)
    assert bass_pc is not None

    for n in notes:
        w = (n.velocity / 127.0) * math.sqrt(max(0.25, n.duration_beats))
        if n.pitch < 60:
            w *= 1.30
        pc_weights[(n.pitch - capo) % 12] += w

    pc_weights[bass_pc] *= 1.40
    total_weight = sum(pc_weights)
    if total_weight <= 1e-6:
        return None
    return pc_weights, total_weight, bass_pc


def _score_window(
    notes: list[QuantizedNote],
    use_sharps: bool,
    capo: int = 0,
    prev_chord: tuple[int, str] | None = None,
) -> tuple[str, int, str, float] | None:
    """Return (chord_name, root_pc, quality, confidence_score) with hysteresis."""
    weighted = _compute_pc_weights(notes, capo=capo)
    if weighted is None:
        return None
    pc_weights, total_weight, bass_pc = weighted

    best: tuple[str, int, str, float] | None = None
    best_score = -1e9
    prev_score = -1e9

    for root_pc in range(12):
        for quality, suffix, intervals, penalty in CHORD_TEMPLATES:
            score = _score_specific_template(
                pc_weights, total_weight, bass_pc, root_pc, intervals, penalty
            )
            if prev_chord is not None and (root_pc, quality) == prev_chord:
                prev_score = score
            if score > best_score:
                best_score = score
                name = f"{_pc_name(root_pc, use_sharps)}{suffix}"
                best = (name, root_pc, quality, score)

    if best is None or best_score < 0.40:
        return None

    # Hysteresis: keep previous chord if it still fits within a small margin
    if prev_chord is not None and prev_score >= 0.40:
        if best[1] == prev_chord[0] and _base_triad_family(best[2]) == _base_triad_family(prev_chord[1]):
            prev_name = f"{_pc_name(prev_chord[0], use_sharps)}{next(s for q, s, _, _ in CHORD_TEMPLATES if q == prev_chord[1])}"
            return (prev_name, prev_chord[0], prev_chord[1], prev_score)
        if (best_score - prev_score) < 0.14:
            prev_name = f"{_pc_name(prev_chord[0], use_sharps)}{next(s for q, s, _, _ in CHORD_TEMPLATES if q == prev_chord[1])}"
            return (prev_name, prev_chord[0], prev_chord[1], prev_score)

    return best


def _extract_chord_frets(
    notes: list[QuantizedNote],
    num_strings: int,
) -> list[int]:
    """Build [-1, ...] frets_high_to_low from notes played in the chord window."""
    frets = [-1] * num_strings
    for n in sorted(notes, key=lambda x: x.beat_in_measure):
        if n.string is not None and n.fret is not None and 1 <= n.string <= num_strings:
            idx = n.string - 1
            if frets[idx] == -1:
                frets[idx] = n.fret
    return frets


def detect_measure_chords(
    measures: list[Measure],
    key_signature: str = "C major",
    num_strings: int = 6,
    capo: int = 0,
) -> list[Measure]:
    """Analyze harmonic content per bar and attach clean, non-noisy ChordAnnotations."""
    effective_key = _transpose_key_signature(key_signature, -capo) if capo > 0 else key_signature
    use_sharps = _should_use_sharps(effective_key)
    sounding_use_sharps = _should_use_sharps(key_signature)
    last_chord: tuple[str, int, str] | None = None  # (name, root_pc, quality)

    for measure in measures:
        measure.chords = []
        if not measure.notes:
            continue

        beats_per_bar = measure.time_signature[0]
        half_bar = beats_per_bar / 2.0
        prev_pair = (last_chord[1], last_chord[2]) if last_chord else None

        whole_res = _score_window(
            measure.notes, use_sharps=use_sharps, capo=capo, prev_chord=prev_pair
        )

        # Only split a 4/4 bar mid-bar if the bass note genuinely moves to a new root
        # and the second half forms a distinct, high-confidence chord.
        split_accepted = False
        candidates: list[tuple[float, list[QuantizedNote], tuple[str, int, str, float]]] = []

        if beats_per_bar >= 4:
            first_half = [n for n in measure.notes if n.beat_in_measure < half_bar]
            second_half = [n for n in measure.notes if n.beat_in_measure >= half_bar]
            bass1 = _window_bass_pc(first_half, capo=capo)
            bass2 = _window_bass_pc(second_half, capo=capo)
            res1 = _score_window(first_half, use_sharps=use_sharps, capo=capo, prev_chord=prev_pair)
            res2 = _score_window(
                second_half,
                use_sharps=use_sharps,
                capo=capo,
                prev_chord=(res1[1], res1[2]) if res1 else prev_pair,
            )

            whole_score = whole_res[3] if whole_res else 0.0
            if (
                res1
                and res2
                and len(first_half) >= 2
                and len(second_half) >= 2
                and bass1 is not None
                and bass2 is not None
                and bass1 != bass2
                and res1[1] != res2[1]
                and res1[3] >= 0.72
                and res2[3] >= 0.80
                and ((res1[3] + res2[3]) / 2.0 - whole_score) >= 0.12
            ):
                b1 = min(n.beat_in_measure for n in first_half)
                b2 = min(n.beat_in_measure for n in second_half)
                candidates.append((b1, first_half, res1))
                candidates.append((b2, second_half, res2))
                split_accepted = True

        if not split_accepted:
            if whole_res:
                b1 = min(n.beat_in_measure for n in measure.notes)
                candidates.append((b1, measure.notes, whole_res))

        for beat_pos, window_notes, (name, root_pc, quality, _) in candidates:
            same_as_last = (
                last_chord is not None
                and (
                    name == last_chord[0]
                    or (
                        root_pc == last_chord[1]
                        and _base_triad_family(quality) == _base_triad_family(last_chord[2])
                    )
                )
            )
            if measure.index == 0 or not same_as_last:
                sounding_name = None
                if capo > 0:
                    suffix = name[len(_pc_name(root_pc, use_sharps)) :]
                    sounding_name = f"{_pc_name((root_pc + capo) % 12, sounding_use_sharps)}{suffix}"
                measure.chords.append(
                    ChordAnnotation(
                        beat_in_measure=beat_pos,
                        name=name,
                        root_pc=root_pc,
                        quality=quality,
                        use_sharps=use_sharps,
                        sounding_name=sounding_name,
                        frets_high_to_low=_extract_chord_frets(window_notes, num_strings),
                    )
                )
                last_chord = (name, root_pc, quality)

    return measures
