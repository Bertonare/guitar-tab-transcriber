"""Exporters for Guitar Pro 5 (.gp5), MusicXML (.musicxml), MIDI, ASCII Tab, and Piano Roll."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from xml.dom import minidom
import xml.etree.ElementTree as ET

from app.pipeline.models import ChordAnnotation, Measure, QuantizedNote, TranscriptionScore


# 12 divisions per quarter note supports both 1/16ths (3 divs) and 1/8 triplets (4 divs)
DIVISIONS_PER_QUARTER = 12

MIDI_NOTE_NAMES_SHARP = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_STEP_ALTER: tuple[tuple[str, int], ...] = (
    ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
)

MUSICXML_CHORD_KIND: dict[str, tuple[str, str]] = {
    "major": ("major", ""),
    "minor": ("minor", "m"),
    "7": ("dominant", "7"),
    "maj7": ("major-seventh", "maj7"),
    "m7": ("minor-seventh", "m7"),
    "sus4": ("suspended-fourth", "sus4"),
    "sus2": ("suspended-second", "sus2"),
    "dim": ("diminished", "dim"),
    "aug": ("augmented", "aug"),
    "5": ("power", "5"),
}

# Map duration in divisions (quarter=12) -> (musicxml_type, dotted, is_triplet)
DURATION_TYPE_MAP: dict[int, tuple[str, bool, bool]] = {
    48: ("whole", False, False),
    36: ("half", True, False),
    24: ("half", False, False),
    18: ("quarter", True, False),
    12: ("quarter", False, False),
    9: ("eighth", True, False),
    8: ("quarter", False, True),
    6: ("eighth", False, False),
    4: ("eighth", False, True),
    3: ("16th", False, False),
    2: ("16th", False, True),
    1: ("32nd", False, True),
}

KEY_TO_FIFTHS: dict[str, int] = {
    "C major": 0, "A minor": 0,
    "G major": 1, "E minor": 1,
    "D major": 2, "B minor": 2,
    "A major": 3, "F# minor": 3,
    "E major": 4, "C# minor": 4,
    "B major": 5, "G# minor": 5,
    "F# major": 6, "D# minor": 6,
    "C# major": 7, "A# minor": 7,
    "F major": -1, "D minor": -1,
    "Bb major": -2, "G minor": -2,
    "Eb major": -3, "C minor": -3,
    "Ab major": -4, "F minor": -4,
    "Db major": -5, "Bb minor": -5,
    "Gb major": -6, "Eb minor": -6,
    "Cb major": -7, "Ab minor": -7,
}


def _key_signature_fifths(key_signature: str) -> tuple[int, str]:
    normalized = key_signature.strip().replace("-", "b")
    mode = "minor" if "minor" in normalized.lower() else "major"
    fifths = KEY_TO_FIFTHS.get(normalized, 0)
    return fifths, mode


def _midi_to_step_alter_octave(midi_pitch: int) -> tuple[str, int, int]:
    """Convert MIDI note number to (step, alter, octave) in standard MusicXML."""
    octave = (midi_pitch // 12) - 1
    pc = midi_pitch % 12
    name = MIDI_NOTE_NAMES_SHARP[pc]
    if len(name) == 2:
        return name[0], 1, octave
    return name[0], 0, octave


def _decompose_divisions(total_divs: int) -> list[int]:
    """Break an arbitrary division count into valid MusicXML/GP5 note/rest durations."""
    chunks: list[int] = []
    remaining = total_divs
    # Prefer standard non-triplet rests unless exact triplet division remainder requires 8/4/2/1
    standard_sizes = [48, 36, 24, 18, 12, 9, 6, 3]
    all_sizes = sorted(DURATION_TYPE_MAP.keys(), reverse=True)
    while remaining > 0:
        if remaining % 3 == 0:
            picked = next((d for d in standard_sizes if d <= remaining), 3)
        else:
            picked = next((d for d in all_sizes if d <= remaining), 1)
        chunks.append(picked)
        remaining -= picked
    return chunks


def _split_measure_voices(
    measure: Measure,
) -> tuple[list[QuantizedNote], list[QuantizedNote]]:
    """Separate fingerstyle measures into Voice 1 (melody/upper) and Voice 2 (bass/lower).

    Only splits into 2 voices when sustained lower bass notes (E2..E3 / strings 5-6)
    coexist with moving upper-voice notes, preventing premature bass truncation.
    """
    notes = measure.notes
    if len(notes) < 2:
        return notes, []

    bass_candidates = [
        n
        for n in notes
        if (n.string in (5, 6) or n.pitch <= 52) and n.pitch < 57
    ]
    upper_candidates = [n for n in notes if n not in bass_candidates]

    if not bass_candidates or not upper_candidates:
        return notes, []

    # Verify there is actual asynchronous movement between bass and melody
    bass_onsets = {round(n.beat_in_measure, 3) for n in bass_candidates}
    upper_onsets = {round(n.beat_in_measure, 3) for n in upper_candidates}
    if bass_onsets == upper_onsets:
        return notes, []

    return upper_candidates, bass_candidates


def _build_voice_events(
    voice_notes: list[QuantizedNote],
    beats_per_bar: int,
    divisions: int = DIVISIONS_PER_QUARTER,
) -> list[tuple[int, int, list[QuantizedNote]]]:
    """Return ordered list of (start_div, dur_div, notes) filling the full bar cleanly."""
    bar_divs = beats_per_bar * divisions
    by_div: dict[int, list[QuantizedNote]] = defaultdict(list)
    for n in voice_notes:
        start_div = int(round(n.beat_in_measure * divisions))
        start_div = max(0, min(bar_divs - 1, start_div))
        by_div[start_div].append(n)

    events: list[tuple[int, int, list[QuantizedNote]]] = []
    sorted_starts = sorted(by_div.keys())
    cursor = 0
    valid_sizes = sorted(DURATION_TYPE_MAP.keys(), reverse=True)

    for idx, start_div in enumerate(sorted_starts):
        if start_div > cursor:
            for r_dur in _decompose_divisions(start_div - cursor):
                events.append((cursor, r_dur, []))
                cursor += r_dur

        next_start = sorted_starts[idx + 1] if idx + 1 < len(sorted_starts) else bar_divs
        max_avail = max(1, next_start - start_div)
        slice_notes = sorted(by_div[start_div], key=lambda x: x.pitch)

        raw_dur = int(round(min(n.duration_beats for n in slice_notes) * divisions))
        target_dur = max(1, min(max_avail, raw_dur))
        snapped_dur = next((d for d in valid_sizes if d <= target_dur), 1)

        events.append((start_div, snapped_dur, slice_notes))
        cursor = start_div + snapped_dur

    if cursor < bar_divs:
        for r_dur in _decompose_divisions(bar_divs - cursor):
            events.append((cursor, r_dur, []))
            cursor += r_dur

    return events


def _append_harmony_xml(measure_el: ET.Element, chord: ChordAnnotation) -> None:
    """Append a MusicXML <harmony> element for chord symbol rendering above the staff."""
    harmony_el = ET.SubElement(measure_el, "harmony", {"print-object": "yes"})
    root_el = ET.SubElement(harmony_el, "root")
    if chord.use_sharps:
        step, alter, _ = _midi_to_step_alter_octave(60 + (chord.root_pc % 12))
    else:
        step, alter = FLAT_STEP_ALTER[chord.root_pc % 12]

    ET.SubElement(root_el, "root-step").text = step
    if alter != 0:
        ET.SubElement(root_el, "root-alter").text = str(alter)

    kind_name, kind_text = MUSICXML_CHORD_KIND.get(chord.quality, ("major", ""))
    kind_attrib = {"text": kind_text} if kind_text else {}
    ET.SubElement(harmony_el, "kind", kind_attrib).text = kind_name


def _map_chords_to_event_starts(
    chords: list[ChordAnnotation],
    events: list[tuple[int, int, list[QuantizedNote]]],
    divisions: int = DIVISIONS_PER_QUARTER,
) -> dict[int, ChordAnnotation]:
    """Attach each measure ChordAnnotation to the closest event start_div."""
    if not chords or not events:
        return {}
    event_starts = [ev[0] for ev in events]
    mapped: dict[int, ChordAnnotation] = {}
    for chord in chords:
        target_div = int(round(chord.beat_in_measure * divisions))
        closest_start = min(event_starts, key=lambda s: abs(s - target_div))
        mapped.setdefault(closest_start, chord)
    return mapped


def _append_note_xml(
    measure_el: ET.Element,
    pitch: int | None,
    dur_div: int,
    staff_num: int,
    voice_num: int,
    is_chord: bool = False,
    string_num: int | None = None,
    fret_num: int | None = None,
    bend_semitones: float = 0.0,
) -> None:
    """Append a single MusicXML <note> element for either notation staff or TAB staff."""
    note_el = ET.SubElement(measure_el, "note")
    if is_chord:
        ET.SubElement(note_el, "chord")

    if pitch is None:
        ET.SubElement(note_el, "rest")
    else:
        step, alter, octave = _midi_to_step_alter_octave(pitch)
        pitch_el = ET.SubElement(note_el, "pitch")
        ET.SubElement(pitch_el, "step").text = step
        if alter != 0:
            ET.SubElement(pitch_el, "alter").text = str(alter)
        ET.SubElement(pitch_el, "octave").text = str(octave)

    ET.SubElement(note_el, "duration").text = str(dur_div)
    ET.SubElement(note_el, "voice").text = str(voice_num)

    note_type, dotted, is_triplet = DURATION_TYPE_MAP.get(dur_div, ("quarter", False, False))
    ET.SubElement(note_el, "type").text = note_type
    if dotted:
        ET.SubElement(note_el, "dot")
    if is_triplet:
        time_mod = ET.SubElement(note_el, "time-modification")
        ET.SubElement(time_mod, "actual-notes").text = "3"
        ET.SubElement(time_mod, "normal-notes").text = "2"

    ET.SubElement(note_el, "staff").text = str(staff_num)

    if pitch is not None and staff_num == 2 and string_num is not None and fret_num is not None:
        notations = ET.SubElement(note_el, "notations")
        technical = ET.SubElement(notations, "technical")
        ET.SubElement(technical, "string").text = str(string_num)
        ET.SubElement(technical, "fret").text = str(fret_num)
        if abs(bend_semitones) >= 0.4:
            bend_el = ET.SubElement(technical, "bend")
            ET.SubElement(bend_el, "bend-alter").text = f"{bend_semitones:.1f}"


def export_musicxml(score: TranscriptionScore, output_path: Path) -> Path:
    """Write dual-staff (Standard Notation + Guitar Tab) 2-voice MusicXML 3.1 file."""
    root = ET.Element("score-partwise", version="3.1")

    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = score.title

    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = "Guitar"

    part = ET.SubElement(root, "part", id="P1")
    num_strings = len(score.tuning_midi_high_to_low)
    splits = [_split_measure_voices(m) for m in score.measures]
    has_any_v2 = any(bool(v2) for _, v2 in splits)

    for m_idx, (measure, (v1_notes, v2_notes)) in enumerate(zip(score.measures, splits)):
        m_el = ET.SubElement(part, "measure", number=str(m_idx + 1))
        beats_num, beat_type = measure.time_signature

        if m_idx == 0:
            attrs = ET.SubElement(m_el, "attributes")
            ET.SubElement(attrs, "divisions").text = str(DIVISIONS_PER_QUARTER)
            fifths, key_mode = _key_signature_fifths(score.key_signature)
            key_el = ET.SubElement(attrs, "key")
            ET.SubElement(key_el, "fifths").text = str(fifths)
            ET.SubElement(key_el, "mode").text = key_mode
            time_el = ET.SubElement(attrs, "time")
            ET.SubElement(time_el, "beats").text = str(beats_num)
            ET.SubElement(time_el, "beat-type").text = str(beat_type)
            ET.SubElement(attrs, "staves").text = "2"

            clef1 = ET.SubElement(attrs, "clef", number="1")
            ET.SubElement(clef1, "sign").text = "G"
            ET.SubElement(clef1, "line").text = "2"
            ET.SubElement(clef1, "clef-octave-change").text = "-1"

            clef2 = ET.SubElement(attrs, "clef", number="2")
            ET.SubElement(clef2, "sign").text = "TAB"
            ET.SubElement(clef2, "line").text = "5"

            staff_details = ET.SubElement(attrs, "staff-details", number="2")
            ET.SubElement(staff_details, "staff-lines").text = str(num_strings)
            low_to_high = list(reversed(score.tuning_midi_high_to_low))
            for line_idx, open_midi in enumerate(low_to_high, start=1):
                step, alter, octave = _midi_to_step_alter_octave(open_midi)
                st = ET.SubElement(staff_details, "staff-tuning", line=str(line_idx))
                ET.SubElement(st, "tuning-step").text = step
                if alter != 0:
                    ET.SubElement(st, "tuning-alter").text = str(alter)
                ET.SubElement(st, "tuning-octave").text = str(octave)

            if score.capo > 0:
                ET.SubElement(staff_details, "capo").text = str(score.capo)

            direction = ET.SubElement(m_el, "direction", placement="above")
            dir_type = ET.SubElement(direction, "direction-type")
            metronome = ET.SubElement(dir_type, "metronome")
            ET.SubElement(metronome, "beat-unit").text = "quarter"
            ET.SubElement(metronome, "per-minute").text = str(int(round(score.bpm)))
            ET.SubElement(direction, "sound", tempo=str(int(round(score.bpm))))

        v1_events = _build_voice_events(v1_notes, beats_num, divisions=DIVISIONS_PER_QUARTER)
        v2_events = (
            _build_voice_events(v2_notes, beats_num, divisions=DIVISIONS_PER_QUARTER)
            if has_any_v2
            else []
        )

        chord_by_div = _map_chords_to_event_starts(
            measure.chords, v1_events, divisions=DIVISIONS_PER_QUARTER
        )
        bar_divs = beats_num * DIVISIONS_PER_QUARTER

        # Staff 1: Voice 1 (upper/melody)
        for ev_start, dur_div, notes_slice in v1_events:
            if ev_start in chord_by_div:
                _append_harmony_xml(m_el, chord_by_div[ev_start])
            if not notes_slice:
                _append_note_xml(m_el, pitch=None, dur_div=dur_div, staff_num=1, voice_num=1)
            else:
                for idx, n in enumerate(notes_slice):
                    _append_note_xml(
                        m_el,
                        pitch=n.pitch,
                        dur_div=dur_div,
                        staff_num=1,
                        voice_num=1,
                        is_chord=(idx > 0),
                    )

        # Staff 1: Voice 2 (sustained bass) if present
        if v2_events:
            backup_v2 = ET.SubElement(m_el, "backup")
            ET.SubElement(backup_v2, "duration").text = str(bar_divs)
            for _, dur_div, notes_slice in v2_events:
                if not notes_slice:
                    _append_note_xml(m_el, pitch=None, dur_div=dur_div, staff_num=1, voice_num=2)
                else:
                    for idx, n in enumerate(notes_slice):
                        _append_note_xml(
                            m_el,
                            pitch=n.pitch,
                            dur_div=dur_div,
                            staff_num=1,
                            voice_num=2,
                            is_chord=(idx > 0),
                        )

        # Backup to start of measure for Staff 2 (TAB)
        backup = ET.SubElement(m_el, "backup")
        ET.SubElement(backup, "duration").text = str(bar_divs)

        for _, dur_div, notes_slice in v1_events:
            if not notes_slice:
                _append_note_xml(m_el, pitch=None, dur_div=dur_div, staff_num=2, voice_num=3)
            else:
                for idx, n in enumerate(notes_slice):
                    _append_note_xml(
                        m_el,
                        pitch=n.pitch,
                        dur_div=dur_div,
                        staff_num=2,
                        voice_num=3,
                        is_chord=(idx > 0),
                        string_num=n.string,
                        fret_num=n.fret,
                        bend_semitones=n.bend_semitones,
                    )

        if v2_events:
            backup_t2 = ET.SubElement(m_el, "backup")
            ET.SubElement(backup_t2, "duration").text = str(bar_divs)
            for _, dur_div, notes_slice in v2_events:
                if not notes_slice:
                    _append_note_xml(m_el, pitch=None, dur_div=dur_div, staff_num=2, voice_num=4)
                else:
                    for idx, n in enumerate(notes_slice):
                        _append_note_xml(
                            m_el,
                            pitch=n.pitch,
                            dur_div=dur_div,
                            staff_num=2,
                            voice_num=4,
                            is_chord=(idx > 0),
                            string_num=n.string,
                            fret_num=n.fret,
                            bend_semitones=n.bend_semitones,
                        )

    raw_xml = ET.tostring(root, encoding="utf-8")
    pretty_xml = minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(pretty_xml)
    return output_path


def _divs_to_gp5_duration(dur_div: int, guitarpro_mod):
    """Map division count (quarter=12) to PyGuitarPro Duration (supporting triplets)."""
    mapping = {
        48: (1, False, False),
        36: (2, True, False),
        24: (2, False, False),
        18: (4, True, False),
        12: (4, False, False),
        9: (8, True, False),
        8: (4, False, True),
        6: (8, False, False),
        4: (8, False, True),
        3: (16, False, False),
        2: (16, False, True),
        1: (32, False, True),
    }
    value, dotted, is_triplet = mapping.get(dur_div, (4, False, False))
    tuplet = guitarpro_mod.Tuplet(enters=3, times=2) if is_triplet else guitarpro_mod.Tuplet()
    return guitarpro_mod.Duration(value=value, isDotted=dotted, tuplet=tuplet)


def _to_gp5_chord(chord: ChordAnnotation, num_strings: int, guitarpro_mod):
    """Build a PyGuitarPro Chord annotation for a GP5 BeatEffect."""
    type_map = {
        "major": guitarpro_mod.ChordType.major,
        "minor": guitarpro_mod.ChordType.minor,
        "7": guitarpro_mod.ChordType.seventh,
        "maj7": guitarpro_mod.ChordType.majorSeventh,
        "m7": guitarpro_mod.ChordType.minorSeventh,
        "sus4": guitarpro_mod.ChordType.suspendedFourth,
        "sus2": guitarpro_mod.ChordType.suspendedSecond,
        "dim": guitarpro_mod.ChordType.diminished,
        "aug": guitarpro_mod.ChordType.augmented,
        "5": guitarpro_mod.ChordType.power,
    }
    intonation = "sharp" if chord.use_sharps else "flat"
    pos_frets = [f for f in chord.frets_high_to_low if f > 0]
    first_fret = min(pos_frets) if pos_frets and max(pos_frets) > 4 else 1

    gp_chord = guitarpro_mod.Chord(length=num_strings)
    gp_chord.newFormat = True
    gp_chord.sharp = chord.use_sharps
    gp_chord.root = guitarpro_mod.PitchClass(chord.root_pc, intonation=intonation)
    gp_chord.type = type_map.get(chord.quality, guitarpro_mod.ChordType.major)
    gp_chord.extension = guitarpro_mod.ChordExtension.none
    gp_chord.tonality = guitarpro_mod.ChordAlteration.perfect
    gp_chord.fifth = guitarpro_mod.ChordAlteration.perfect
    gp_chord.ninth = guitarpro_mod.ChordAlteration.perfect
    gp_chord.eleventh = guitarpro_mod.ChordAlteration.perfect
    gp_chord.add = False
    gp_chord.name = chord.name[:21]
    gp_chord.firstFret = first_fret
    gp_chord.strings = list(chord.frets_high_to_low[:num_strings])
    gp_chord.show = True
    return gp_chord


def _populate_gp5_voice(
    voice,
    events: list[tuple[int, int, list[QuantizedNote]]],
    start_tick: int,
    chord_by_div: dict[int, ChordAnnotation],
    num_strings: int,
    guitarpro_mod,
) -> None:
    beat_tick = start_tick
    for ev_start, dur_div, notes_slice in events:
        dur_obj = _divs_to_gp5_duration(dur_div, guitarpro_mod)
        if not notes_slice:
            beat = guitarpro_mod.Beat(
                voice=voice,
                duration=dur_obj,
                status=guitarpro_mod.BeatStatus.rest,
                start=beat_tick,
            )
        else:
            beat = guitarpro_mod.Beat(
                voice=voice,
                duration=dur_obj,
                status=guitarpro_mod.BeatStatus.normal,
                start=beat_tick,
            )
            for qn in notes_slice:
                if qn.string is None or qn.fret is None:
                    continue
                gp_note = guitarpro_mod.Note(
                    beat=beat,
                    value=qn.fret,
                    velocity=qn.velocity,
                    string=qn.string,
                    type=guitarpro_mod.NoteType.normal,
                )
                beat.notes.append(gp_note)
        if ev_start in chord_by_div:
            beat.effect.chord = _to_gp5_chord(
                chord_by_div[ev_start],
                num_strings=num_strings,
                guitarpro_mod=guitarpro_mod,
            )
        voice.beats.append(beat)
        beat_tick += dur_obj.time


def export_gp5(score: TranscriptionScore, output_path: Path) -> Path:
    """Write 2-voice Guitar Pro 5 (.gp5) file using PyGuitarPro."""
    import guitarpro

    song = guitarpro.Song()
    song.title = score.title
    song.tempo = max(40, min(300, int(round(score.bpm))))

    track = song.tracks[0]
    track.name = "Guitar"
    track.channel.instrument = 25  # Acoustic Guitar (steel)
    track.fretCount = 24
    track.offset = score.capo
    track.strings = [
        guitarpro.GuitarString(number=idx + 1, value=midi_val)
        for idx, midi_val in enumerate(score.tuning_midi_high_to_low)
    ]

    song.measureHeaders.clear()
    track.measures.clear()

    beats_num, beat_type = score.time_signature
    start_tick = guitarpro.Duration.quarterTime
    num_strings = len(score.tuning_midi_high_to_low)
    splits = [_split_measure_voices(m) for m in score.measures]
    has_any_v2 = any(bool(v2) for _, v2 in splits)

    for m_idx, (measure, (v1_notes, v2_notes)) in enumerate(zip(score.measures, splits)):
        header = guitarpro.MeasureHeader(
            number=m_idx + 1,
            start=start_tick,
            timeSignature=guitarpro.TimeSignature(
                numerator=beats_num,
                denominator=guitarpro.Duration(value=beat_type),
            ),
        )
        song.measureHeaders.append(header)
        gp_measure = guitarpro.Measure(track=track, header=header)

        v1_events = _build_voice_events(v1_notes, beats_num, divisions=DIVISIONS_PER_QUARTER)
        chord_by_div = _map_chords_to_event_starts(
            measure.chords, v1_events, divisions=DIVISIONS_PER_QUARTER
        )

        _populate_gp5_voice(
            gp_measure.voices[0],
            v1_events,
            start_tick=start_tick,
            chord_by_div=chord_by_div,
            num_strings=num_strings,
            guitarpro_mod=guitarpro,
        )

        if has_any_v2:
            v2_events = _build_voice_events(v2_notes, beats_num, divisions=DIVISIONS_PER_QUARTER)
            _populate_gp5_voice(
                gp_measure.voices[1],
                v2_events,
                start_tick=start_tick,
                chord_by_div={},
                num_strings=num_strings,
                guitarpro_mod=guitarpro,
            )

        track.measures.append(gp_measure)
        start_tick += beats_num * guitarpro.Duration.quarterTime

    output_path.parent.mkdir(parents=True, exist_ok=True)
    guitarpro.write(song, str(output_path), version=(5, 1, 0))
    return output_path


def export_midi(score: TranscriptionScore, output_path: Path) -> Path:
    """Write quantized MIDI file using pretty_midi."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=score.bpm)
    guitar_inst = pretty_midi.Instrument(program=25, name="Guitar")
    sec_per_beat = 60.0 / max(30.0, score.bpm)

    elapsed_beats = 0.0
    for measure in score.measures:
        for qn in measure.notes:
            start = (elapsed_beats + qn.beat_in_measure) * sec_per_beat
            end = start + max(0.05, qn.duration_beats * sec_per_beat)
            guitar_inst.notes.append(
                pretty_midi.Note(
                    velocity=qn.velocity,
                    pitch=qn.pitch,
                    start=start,
                    end=end,
                )
            )
        elapsed_beats += measure.time_signature[0]

    pm.instruments.append(guitar_inst)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(output_path))
    return output_path


def _detect_ascii_slots_per_beat(score: TranscriptionScore) -> int:
    for m in score.measures:
        for n in m.notes:
            frac = n.beat_in_measure - int(n.beat_in_measure)
            if abs(frac - 1.0 / 3.0) < 0.03 or abs(frac - 2.0 / 3.0) < 0.03:
                return 3
    return 4


def export_ascii_tab(score: TranscriptionScore, output_path: Path | None = None) -> str:
    """Render clean 6-line ASCII guitar tablature grouped by 4 measures per system."""
    num_strings = len(score.tuning_midi_high_to_low)
    slots_per_beat = _detect_ascii_slots_per_beat(score)
    string_labels = []
    for p in score.tuning_midi_high_to_low:
        step, alter, _ = _midi_to_step_alter_octave(p)
        lbl = f"{step}{'#' if alter else ''}"
        string_labels.append(lbl.ljust(2))

    capo_note = f" (Chords relative to Capo {score.capo})" if score.capo > 0 else ""
    header_lines = [
        f"Title : {score.title}",
        f"Tuning: {score.tuning_name} | Capo: {score.capo}{capo_note} | Tempo: {int(round(score.bpm))} BPM | Time: {score.time_signature[0]}/{score.time_signature[1]} | Key: {score.key_signature}",
        "",
    ]

    bars_per_row = 4
    body_lines: list[str] = []

    for row_start in range(0, len(score.measures), bars_per_row):
        chunk = score.measures[row_start : row_start + bars_per_row]
        bar_header = "   "
        chord_header = "   "
        has_row_chords = False
        string_rows = [f"{lbl}|" for lbl in string_labels]

        for m in chunk:
            slots = m.time_signature[0] * slots_per_beat
            by_slot: dict[int, dict[int, int]] = defaultdict(dict)
            for qn in m.notes:
                if qn.string is not None and qn.fret is not None:
                    slot = max(0, min(slots - 1, int(round(qn.beat_in_measure * slots_per_beat))))
                    by_slot[slot][qn.string] = qn.fret

            slot_cols: list[list[str]] = [[] for _ in range(num_strings)]
            slot_offsets: list[int] = []
            offset = 0
            for s_idx in range(slots):
                slot_offsets.append(offset)
                col_width = 3 if any(f >= 10 for f in by_slot.get(s_idx, {}).values()) else 2
                offset += col_width
                for str_num in range(1, num_strings + 1):
                    fret = by_slot.get(s_idx, {}).get(str_num)
                    if fret is None:
                        slot_cols[str_num - 1].append("-" * col_width)
                    else:
                        slot_cols[str_num - 1].append(str(fret).ljust(col_width, "-"))

            bar_content_len = sum(len(c) for c in slot_cols[0])
            bar_label = f"M{m.index + 1}".ljust(bar_content_len + 1)
            bar_header += bar_label

            chord_chars = [" "] * (bar_content_len + 1)
            for ch in m.chords:
                has_row_chords = True
                c_slot = max(0, min(slots - 1, int(round(ch.beat_in_measure * slots_per_beat))))
                pos = slot_offsets[c_slot]
                for idx_c, char in enumerate(ch.name):
                    if pos + idx_c < len(chord_chars) - 1:
                        chord_chars[pos + idx_c] = char
            chord_header += "".join(chord_chars)

            for str_idx in range(num_strings):
                string_rows[str_idx] += "".join(slot_cols[str_idx]) + "|"

        if has_row_chords:
            body_lines.append(chord_header.rstrip())
        body_lines.append(bar_header)
        body_lines.extend(string_rows)
        body_lines.append("")

    text = "\n".join(header_lines + body_lines).rstrip() + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    return text


def export_pianoroll_json(score: TranscriptionScore, output_path: Path) -> Path:
    """Export structured note & chord timeline JSON for interactive Piano Roll playback."""
    notes_payload: list[dict[str, object]] = []
    chords_payload: list[dict[str, object]] = []

    elapsed_beats = 0.0
    min_pitch = 127
    max_pitch = 0
    note_id = 0

    for measure in score.measures:
        beats_in_bar = measure.time_signature[0]
        for ch in measure.chords:
            chords_payload.append(
                {
                    "beat": round(elapsed_beats + ch.beat_in_measure, 4),
                    "name": ch.name,
                    "measure": measure.index + 1,
                }
            )
        for qn in measure.notes:
            step, alter, octave = _midi_to_step_alter_octave(qn.pitch)
            note_name = f"{step}{'#' if alter else ''}{octave}"
            min_pitch = min(min_pitch, qn.pitch)
            max_pitch = max(max_pitch, qn.pitch)
            notes_payload.append(
                {
                    "id": note_id,
                    "pitch": qn.pitch,
                    "note_name": note_name,
                    "start_beat": round(elapsed_beats + qn.beat_in_measure, 4),
                    "duration_beats": round(qn.duration_beats, 4),
                    "velocity": qn.velocity,
                    "string": qn.string,
                    "fret": qn.fret,
                    "measure": measure.index + 1,
                }
            )
            note_id += 1
        elapsed_beats += beats_in_bar

    if not notes_payload:
        min_pitch, max_pitch = 40, 76

    payload = {
        "title": score.title,
        "bpm": score.bpm,
        "time_signature": list(score.time_signature),
        "total_beats": round(elapsed_beats, 4),
        "min_pitch": max(24, min_pitch - 2),
        "max_pitch": min(108, max_pitch + 2),
        "chords": chords_payload,
        "notes": notes_payload,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    return output_path
