"""MIDI cleaning, semitone/overtone filtering, bar-anchored quantization, and key estimation."""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Iterable

from app.pipeline.models import BeatGrid, Measure, NoteEvent, QuantizedNote
from app.pipeline.tunings import GuitarTuning


# Standard binary + triplet beat durations (in quarter-note beats)
BINARY_DURATIONS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
TRIPLET_DURATIONS = (1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0, 2.0, 3.0, 4.0)

# Harmonic overtone intervals (semitones above fundamental): octave, oct+5th, 2 oct, 2 oct+M3
HARMONIC_INTERVALS = {12, 19, 24, 28}


def _filter_harmonic_overtones(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Suppress weak high-register harmonic overtones triggered by lower fundamentals."""
    if len(notes) < 2:
        return notes

    kept: list[NoteEvent] = []
    for n in notes:
        is_overtone = False
        if n.pitch >= 74 and n.velocity < 60:
            for m in notes:
                if m is n or m.pitch >= n.pitch:
                    continue
                if abs(m.start_sec - n.start_sec) <= 0.065:
                    interval = n.pitch - m.pitch
                    if interval in HARMONIC_INTERVALS and m.velocity >= max(
                        n.velocity + 12, int(n.velocity * 1.25)
                    ):
                        is_overtone = True
                        break
        if not is_overtone:
            kept.append(n)
    return kept


def _filter_semitone_bleed(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Remove weak adjacent-semitone bleed triggered alongside a strong fundamental."""
    if len(notes) < 2:
        return notes

    kept: list[NoteEvent] = []
    for n in notes:
        is_bleed = False
        if n.velocity < 62:
            for m in notes:
                if m is n or abs(m.pitch - n.pitch) != 1:
                    continue
                if abs(m.start_sec - n.start_sec) <= 0.045:
                    if m.velocity >= max(n.velocity + 15, int(n.velocity * 1.45)):
                        is_bleed = True
                        break
        if not is_bleed:
            kept.append(n)
    return kept


def _filter_sub_octave_ghosts(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Remove ultra-short, faint sub-octave thumps (-12 below a strong note)."""
    if len(notes) < 2:
        return notes

    kept: list[NoteEvent] = []
    for n in notes:
        is_ghost = False
        if n.velocity < 40 and n.duration_sec < 0.10:
            for m in notes:
                if m is n:
                    continue
                if (m.pitch - n.pitch) == 12 and abs(m.start_sec - n.start_sec) <= 0.045:
                    if m.velocity >= 75:
                        is_ghost = True
                        break
        if not is_ghost:
            kept.append(n)
    return kept


def _smooth_velocities(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Softly compress erratic velocity spikes into a natural guitar dynamic range."""
    if not notes:
        return notes
    vels = sorted(n.velocity for n in notes)
    med = vels[len(vels) // 2]
    smoothed: list[NoteEvent] = []
    for n in notes:
        # Pull extreme outliers 30% toward the median while preserving accents
        adj = int(round(0.70 * n.velocity + 0.30 * med))
        adj = max(38, min(118, adj))
        smoothed.append(
            NoteEvent(
                pitch=n.pitch,
                start_sec=n.start_sec,
                end_sec=n.end_sec,
                velocity=adj,
                bend_semitones=n.bend_semitones,
            )
        )
    return smoothed


def clean_note_events(
    notes: Iterable[NoteEvent],
    tuning: GuitarTuning,
    capo: int = 0,
    min_duration_sec: float = 0.055,
    min_velocity: int = 28,
    max_fret: int = 20,
    dedup_onset_sec: float = 0.04,
) -> list[NoteEvent]:
    """Filter ghost notes, harmonic overtones, semitone bleed, pitch range, and double triggers."""
    min_pitch, max_pitch = tuning.pitch_range(capo=capo, max_fret=max_fret)

    filtered = [
        NoteEvent(
            pitch=n.pitch,
            start_sec=max(0.0, float(n.start_sec)),
            end_sec=max(float(n.start_sec), float(n.end_sec)),
            velocity=int(max(1, min(127, n.velocity))),
            bend_semitones=float(n.bend_semitones),
        )
        for n in notes
        if min_pitch <= n.pitch <= max_pitch
        and n.duration_sec >= min_duration_sec
        and n.velocity >= min_velocity
    ]

    if not filtered:
        return []

    filtered = _filter_harmonic_overtones(filtered)
    filtered = _filter_semitone_bleed(filtered)
    filtered = _filter_sub_octave_ghosts(filtered)

    by_pitch: dict[int, list[NoteEvent]] = defaultdict(list)
    for n in filtered:
        by_pitch[n.pitch].append(n)

    deduped: list[NoteEvent] = []
    for pitch_notes in by_pitch.values():
        pitch_notes.sort(key=lambda x: (x.start_sec, -x.velocity))
        kept: list[NoteEvent] = [pitch_notes[0]]
        for nxt in pitch_notes[1:]:
            prev = kept[-1]
            if nxt.start_sec - prev.start_sec <= dedup_onset_sec:
                if nxt.velocity > prev.velocity or (
                    nxt.velocity == prev.velocity and nxt.duration_sec > prev.duration_sec
                ):
                    kept[-1] = NoteEvent(
                        pitch=prev.pitch,
                        start_sec=min(prev.start_sec, nxt.start_sec),
                        end_sec=max(prev.end_sec, nxt.end_sec),
                        velocity=max(prev.velocity, nxt.velocity),
                        bend_semitones=prev.bend_semitones or nxt.bend_semitones,
                    )
            else:
                kept.append(nxt)
        deduped.extend(kept)

    deduped = _smooth_velocities(deduped)
    deduped.sort(key=lambda x: (x.start_sec, -x.velocity, x.pitch))
    return deduped


def _cluster_chord_onsets(
    notes: list[NoteEvent],
    cluster_window_sec: float = 0.035,
) -> list[NoteEvent]:
    """Align simultaneous/strummed chord notes within cluster_window_sec to a shared onset."""
    if not notes:
        return []

    ordered = sorted(notes, key=lambda n: n.start_sec)
    clusters: list[list[NoteEvent]] = [[ordered[0]]]
    for n in ordered[1:]:
        anchor = clusters[-1][0].start_sec
        if n.start_sec - anchor <= cluster_window_sec:
            clusters[-1].append(n)
        else:
            clusters.append([n])

    aligned: list[NoteEvent] = []
    for group in clusters:
        if len(group) == 1:
            aligned.append(group[0])
            continue
        total_w = sum(max(1, n.velocity) for n in group)
        centroid = sum(n.start_sec * max(1, n.velocity) for n in group) / total_w
        for n in group:
            aligned.append(
                NoteEvent(
                    pitch=n.pitch,
                    start_sec=centroid,
                    end_sec=max(centroid + 0.05, n.end_sec),
                    velocity=n.velocity,
                    bend_semitones=n.bend_semitones,
                )
            )
    return aligned


def _build_bar_boundaries(
    beat_grid: BeatGrid,
    notes: list[NoteEvent],
    beats_per_bar: int,
) -> list[tuple[float, float]]:
    """Construct contiguous [bar_start_sec, bar_end_sec) intervals anchored to downbeats."""
    beat_dur = 60.0 / max(30.0, beat_grid.bpm)
    nominal_bar_dur = beat_dur * beats_per_bar
    max_note_end = max((n.end_sec for n in notes), default=nominal_bar_dur)
    min_note_start = min((n.start_sec for n in notes), default=0.0)

    downbeats = sorted(beat_grid.downbeats)
    if len(downbeats) >= 2:
        cleaned_db: list[float] = [downbeats[0]]
        raw_diffs = [
            downbeats[i + 1] - downbeats[i]
            for i in range(len(downbeats) - 1)
            if 0.5 * nominal_bar_dur <= (downbeats[i + 1] - downbeats[i]) <= 1.6 * nominal_bar_dur
        ]
        bar_dur = median(raw_diffs) if raw_diffs else nominal_bar_dur

        for db in downbeats[1:]:
            gap = db - cleaned_db[-1]
            if gap < 0.55 * bar_dur:
                continue
            if gap > 1.55 * bar_dur:
                n_bars = max(2, int(round(gap / bar_dur)))
                step = gap / n_bars
                for k in range(1, n_bars):
                    cleaned_db.append(cleaned_db[-1] + step)
            cleaned_db.append(db)

        while min_note_start < cleaned_db[0] - 0.15:
            cleaned_db.insert(0, cleaned_db[0] - bar_dur)

        while cleaned_db[-1] <= max_note_end + 0.05:
            cleaned_db.append(cleaned_db[-1] + bar_dur)

        return [(cleaned_db[i], cleaned_db[i + 1]) for i in range(len(cleaned_db) - 1)]

    start_t = beat_grid.beats[0] if beat_grid.beats else max(0.0, min_note_start)
    while min_note_start < start_t - 0.15:
        start_t -= nominal_bar_dur
    bars: list[tuple[float, float]] = []
    t = start_t
    while t <= max_note_end + 0.05 or not bars:
        bars.append((t, t + nominal_bar_dur))
        t += nominal_bar_dur
    return bars


def _infer_beats_per_bar(beat_grid: BeatGrid) -> tuple[int, int]:
    """Infer time signature (numerator, denominator), preserving beat_grid.time_signature if valid."""
    if beat_grid.time_signature and beat_grid.time_signature[0] in (2, 3, 4, 6):
        return beat_grid.time_signature
    return (4, 4)


def _snap_duration(raw_beats: float, max_beats: float, subdivision: int) -> float:
    """Snap duration to a clean musical note value without exceeding bar end."""
    step = 1.0 / subdivision
    table = TRIPLET_DURATIONS if subdivision == 3 else BINARY_DURATIONS
    candidates = [d for d in table if d >= step - 1e-6 and d <= max_beats + 1e-6]
    if not candidates:
        snapped = max(step, round(raw_beats * subdivision) / subdivision)
        return min(max_beats, snapped)
    return min(candidates, key=lambda d: abs(d - raw_beats))


def quantize_notes_to_measures(
    notes: list[NoteEvent],
    beat_grid: BeatGrid,
    subdivision: int = 4,
) -> tuple[list[Measure], tuple[int, int]]:
    """Snap cleaned NoteEvents onto measures anchored to beat_grid downbeats & beats.

    Supported subdivisions per quarter-note beat:
      1 = quarter notes (1/4)
      2 = eighth notes (1/8)
      3 = eighth triplets (1/8T)
      4 = sixteenth notes (1/16)
    """
    if subdivision not in (1, 2, 3, 4):
        subdivision = 4

    time_sig = _infer_beats_per_bar(beat_grid)
    beats_per_bar = 3 if time_sig == (3, 4) else (2 if time_sig == (2, 4) else 4)
    if time_sig == (6, 8):
        beats_per_bar = 3

    if not notes:
        return [Measure(index=0, bpm=beat_grid.bpm, time_signature=time_sig, notes=[])], time_sig

    clustered_notes = _cluster_chord_onsets(notes, cluster_window_sec=0.035)
    bars = _build_bar_boundaries(beat_grid, clustered_notes, beats_per_bar=beats_per_bar)
    sorted_beats = sorted(beat_grid.beats)

    def _time_to_bar_and_beat(sec: float) -> tuple[int, float]:
        bar_idx = len(bars) - 1
        for idx, (b_start, b_end) in enumerate(bars):
            if sec < b_end:
                bar_idx = idx
                break
        b_start, b_end = bars[bar_idx]
        bar_beats = [b for b in sorted_beats if b_start - 0.04 <= b <= b_end + 0.04]
        if len(bar_beats) == beats_per_bar + 1:
            for k in range(beats_per_bar):
                if sec <= bar_beats[k + 1] or k == beats_per_bar - 1:
                    span = max(1e-4, bar_beats[k + 1] - bar_beats[k])
                    frac = max(0.0, min(1.0, (sec - bar_beats[k]) / span))
                    return bar_idx, k + frac

        span = max(1e-4, b_end - b_start)
        rel = max(0.0, (sec - b_start) / span) * beats_per_bar
        return bar_idx, rel

    quantized_by_measure: dict[int, list[QuantizedNote]] = defaultdict(list)
    seen_slots: set[tuple[int, int, int]] = set()
    max_measure_idx = 0

    beat_sec = 60.0 / max(30.0, beat_grid.bpm)
    for note in clustered_notes:
        measure_idx, raw_beat_in_bar = _time_to_bar_and_beat(note.start_sec)
        slot_idx = int(round(raw_beat_in_bar * subdivision))
        beat_in_measure = round(slot_idx / subdivision, 4)

        if slot_idx >= beats_per_bar * subdivision:
            measure_idx += 1
            slot_idx = 0
            beat_in_measure = 0.0

        raw_dur_beats = max(1.0 / subdivision, note.duration_sec / beat_sec)
        remaining_in_bar = max(1.0 / subdivision, beats_per_bar - beat_in_measure)
        dur_beats = _snap_duration(raw_dur_beats, remaining_in_bar, subdivision)

        slot_key = (measure_idx, slot_idx, note.pitch)
        if slot_key in seen_slots:
            continue
        seen_slots.add(slot_key)

        quantized_by_measure[measure_idx].append(
            QuantizedNote(
                pitch=note.pitch,
                measure_index=measure_idx,
                beat_in_measure=beat_in_measure,
                duration_beats=dur_beats,
                velocity=note.velocity,
                bend_semitones=note.bend_semitones,
            )
        )
        max_measure_idx = max(max_measure_idx, measure_idx)

    measures: list[Measure] = []
    for idx in range(max_measure_idx + 1):
        m_notes = sorted(
            quantized_by_measure.get(idx, []),
            key=lambda q: (q.beat_in_measure, q.pitch),
        )
        measures.append(
            Measure(
                index=idx,
                bpm=round(beat_grid.bpm, 1),
                time_signature=time_sig,
                notes=m_notes,
            )
        )

    return measures, time_sig


def estimate_key_signature(notes: Iterable[NoteEvent]) -> str:
    """Estimate musical key signature using music21 Krumhansl-Schmuckler analyzer."""
    note_list = list(notes)
    if len(note_list) < 4:
        return "C major"

    try:
        from music21 import note as m21_note
        from music21 import stream

        s = stream.Stream()
        for n in note_list[:400]:
            mn = m21_note.Note(n.pitch)
            mn.quarterLength = max(0.25, min(4.0, n.duration_sec * 2.0))
            s.append(mn)
        key = s.analyze("key")
        return f"{key.tonic.name} {key.mode}"
    except Exception:
        return "C major"
