"""Ergonomic string-and-fret assignment using Viterbi dynamic programming."""

from __future__ import annotations

from collections import defaultdict
from itertools import product

from app.pipeline.models import Measure, QuantizedNote
from app.pipeline.tunings import GuitarTuning, candidate_positions


Coord = tuple[int, int]  # (string_1_indexed, fret)
Voicing = tuple[Coord, ...]


def _voicing_intra_cost(
    voicing: Voicing,
    pitches: list[int],
    num_strings: int,
) -> float:
    """Evaluate physical playability cost of a single chord/note voicing."""
    fretted = [fret for _, fret in voicing if fret > 0]
    open_count = sum(1 for _, fret in voicing if fret == 0)

    cost = 0.0
    if fretted:
        span = max(fretted) - min(fretted)
        mean_fret = sum(fretted) / len(fretted)
        if span > 4:
            cost += 30.0 + (span - 4) * 20.0
        else:
            cost += span * 2.2
        cost += mean_fret * 0.55
        if mean_fret > 12:
            cost += (mean_fret - 12) * 3.0

    # Mild bonus for open strings in low positions
    if not fretted or max(fretted) <= 5:
        cost -= open_count * 0.7

    # Prefer natural pitch-to-string ordering (higher pitch -> thinner string)
    if len(voicing) > 1:
        paired = sorted(zip(pitches, voicing), key=lambda item: item[0])
        for i in range(len(paired) - 1):
            s_low_pitch = paired[i][1][0]
            s_high_pitch = paired[i + 1][1][0]
            # Higher string index means thicker string
            if s_high_pitch > s_low_pitch:
                cost += 6.0

    # Slight penalty for extreme outer strings if avoidable at same fret
    _ = num_strings
    return cost


def _voicing_centroid(voicing: Voicing) -> float:
    """Compute effective hand position on the neck."""
    fretted = [fret for _, fret in voicing if fret > 0]
    if fretted:
        return sum(fretted) / len(fretted)
    return 0.0


def _transition_cost(prev_voicing: Voicing, curr_voicing: Voicing) -> float:
    """Evaluate hand-movement cost between two consecutive note/chord slices."""
    prev_pos = _voicing_centroid(prev_voicing)
    curr_pos = _voicing_centroid(curr_voicing)

    # Moving between open strings and frets <= 3 costs almost nothing
    if prev_pos == 0.0 and curr_pos <= 3.0:
        shift_cost = 0.3
    elif curr_pos == 0.0 and prev_pos <= 3.0:
        shift_cost = 0.3
    else:
        shift = abs(curr_pos - prev_pos)
        shift_cost = shift * 1.9
        if shift > 5.0:
            shift_cost += (shift - 5.0) * 2.5

    # Reward keeping notes on adjacent strings for smooth single-note lines
    string_jump_cost = 0.0
    if len(prev_voicing) == 1 and len(curr_voicing) == 1:
        s_diff = abs(curr_voicing[0][0] - prev_voicing[0][0])
        if s_diff > 2:
            string_jump_cost = (s_diff - 2) * 1.2

    return shift_cost + string_jump_cost


def _generate_slice_voicings(
    slice_notes: list[QuantizedNote],
    tuning_midi: tuple[int, ...],
    max_fret: int,
    max_candidates: int = 24,
) -> tuple[list[QuantizedNote], list[tuple[Voicing, float]]]:
    """Generate valid conflict-free (no shared string) voicings for simultaneous notes."""
    # Cap polyphony to available strings (keep highest velocity, then spread pitches)
    selected = sorted(slice_notes, key=lambda n: (-n.velocity, n.pitch))[: len(tuning_midi)]
    selected.sort(key=lambda n: n.pitch)

    per_note_coords: list[list[Coord]] = []
    valid_notes: list[QuantizedNote] = []
    for n in selected:
        coords = candidate_positions(n.pitch, tuning_midi, max_fret=max_fret)
        if coords:
            per_note_coords.append(coords)
            valid_notes.append(n)

    if not valid_notes:
        return [], []

    pitches = [n.pitch for n in valid_notes]
    candidates: list[tuple[Voicing, float]] = []

    for combo in product(*per_note_coords):
        strings = [c[0] for c in combo]
        if len(set(strings)) != len(strings):
            continue  # Two simultaneous notes cannot share one string
        cost = _voicing_intra_cost(combo, pitches, len(tuning_midi))
        candidates.append((combo, cost))

    # Fallback if too dense (e.g. accidental duplicate notes): drop lowest-velocity note and retry
    if not candidates and len(valid_notes) > 1:
        trimmed = sorted(valid_notes, key=lambda n: n.velocity, reverse=True)[:-1]
        return _generate_slice_voicings(trimmed, tuning_midi, max_fret, max_candidates)

    candidates.sort(key=lambda item: item[1])
    return valid_notes, candidates[:max_candidates]


def assign_fretboard_positions(
    measures: list[Measure],
    tuning: GuitarTuning,
    capo: int = 0,
    max_fret: int = 20,
) -> list[Measure]:
    """Assign optimal (string, fret) coordinates across all measures via Viterbi DP."""
    effective_tuning = tuning.with_capo(capo)
    effective_max_fret = max(12, max_fret - capo)

    # Collect chronological slices across the entire piece
    slices: list[tuple[list[QuantizedNote], list[tuple[Voicing, float]]]] = []
    for measure in measures:
        by_beat: dict[float, list[QuantizedNote]] = defaultdict(list)
        for qn in measure.notes:
            by_beat[round(qn.beat_in_measure, 4)].append(qn)
        for beat in sorted(by_beat.keys()):
            v_notes, voicings = _generate_slice_voicings(
                by_beat[beat], effective_tuning, max_fret=effective_max_fret
            )
            if v_notes and voicings:
                slices.append((v_notes, voicings))

    if not slices:
        return measures

    # Forward pass (Viterbi)
    dp_costs: list[list[float]] = []
    backpointers: list[list[int]] = []

    first_voicings = slices[0][1]
    dp_costs.append([cost for _, cost in first_voicings])
    backpointers.append([-1] * len(first_voicings))

    for t in range(1, len(slices)):
        prev_voicings = slices[t - 1][1]
        curr_voicings = slices[t][1]
        prev_costs = dp_costs[t - 1]

        curr_dp: list[float] = []
        curr_bp: list[int] = []
        for curr_v, intra_c in curr_voicings:
            best_total = float("inf")
            best_prev_idx = 0
            for prev_idx, (prev_v, _) in enumerate(prev_voicings):
                total = prev_costs[prev_idx] + _transition_cost(prev_v, curr_v) + intra_c
                if total < best_total:
                    best_total = total
                    best_prev_idx = prev_idx
            curr_dp.append(best_total)
            curr_bp.append(best_prev_idx)

        dp_costs.append(curr_dp)
        backpointers.append(curr_bp)

    # Backtrack optimal path
    chosen_indices = [0] * len(slices)
    last_costs = dp_costs[-1]
    chosen_indices[-1] = min(range(len(last_costs)), key=lambda i: last_costs[i])
    for t in range(len(slices) - 1, 0, -1):
        chosen_indices[t - 1] = backpointers[t][chosen_indices[t]]

    # Apply assigned (string, fret) back onto QuantizedNote objects
    assigned_ids: set[int] = set()
    for t, (v_notes, voicings) in enumerate(slices):
        chosen_voicing = voicings[chosen_indices[t]][0]
        for qn, (string_num, fret_num) in zip(v_notes, chosen_voicing):
            qn.string = string_num
            qn.fret = fret_num
            assigned_ids.add(id(qn))

    # Remove any unassignable excess notes from measures so downstream exporters stay clean
    for measure in measures:
        measure.notes = [n for n in measure.notes if id(n) in assigned_ids]

    return measures
