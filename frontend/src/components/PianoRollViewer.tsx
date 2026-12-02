import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlignHorizontalJustifyStart,
  AlignVerticalJustifyEnd,
  Pause,
  Play,
  Square,
  Volume2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';

export interface PianoRollNote {
  id: number;
  pitch: number;
  note_name: string;
  start_beat: number;
  duration_beats: number;
  velocity: number;
  string: number | null;
  fret: number | null;
  measure: number;
}

export interface PianoRollChord {
  beat: number;
  name: string;
  measure: number;
}

export interface PianoRollData {
  title: string;
  bpm: number;
  time_signature: [number, number];
  total_beats: number;
  min_pitch: number;
  max_pitch: number;
  chords: PianoRollChord[];
  notes: PianoRollNote[];
}

interface PianoRollViewerProps {
  fileUrl: string;
}

const BLACK_KEY_PCS = new Set([1, 3, 6, 8, 10]);
const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

interface PitchRect {
  x: number;
  w: number;
  isBlack: boolean;
}

function buildVerticalPitchLayout(
  minPitch: number,
  maxPitch: number,
  leftGutter: number
): { rects: Map<number, PitchRect>; totalWidth: number; whiteW: number; blackW: number } {
  let whiteCount = 0;
  for (let p = minPitch; p <= maxPitch; p++) {
    if (!BLACK_KEY_PCS.has(((p % 12) + 12) % 12)) whiteCount += 1;
  }
  const whiteW = Math.max(26, Math.min(42, Math.floor(1020 / Math.max(1, whiteCount))));
  const blackW = Math.round(whiteW * 0.58);
  const rects = new Map<number, PitchRect>();

  // First pass: assign contiguous positions to white keys
  let cursorX = leftGutter;
  for (let p = minPitch; p <= maxPitch; p++) {
    const pc = ((p % 12) + 12) % 12;
    if (!BLACK_KEY_PCS.has(pc)) {
      rects.set(p, { x: cursorX, w: whiteW, isBlack: false });
      cursorX += whiteW;
    }
  }
  const totalWidth = cursorX;

  // Second pass: place narrower black keys straddling the seam between adjacent white keys
  const seamRatio: Record<number, number> = {
    1: 0.58, // C# slightly left of C|D seam
    3: 0.42, // D# slightly right of D|E seam
    6: 0.60, // F# slightly left of F|G seam
    8: 0.50, // G# centered on G|A seam
    10: 0.40, // A# slightly right of A|B seam
  };
  for (let p = minPitch; p <= maxPitch; p++) {
    const pc = ((p % 12) + 12) % 12;
    if (!BLACK_KEY_PCS.has(pc)) continue;
    const leftWhite = rects.get(p - 1);
    const rightWhite = rects.get(p + 1);
    const seamX = rightWhite ? rightWhite.x : leftWhite ? leftWhite.x + leftWhite.w : leftGutter;
    const x = Math.round(seamX - blackW * (seamRatio[pc] ?? 0.5));
    rects.set(p, { x, w: blackW, isBlack: true });
  }

  return { rects, totalWidth, whiteW, blackW };
}

function midiToFreq(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

function midiToName(midi: number): string {
  const octave = Math.floor(midi / 12) - 1;
  return `${NOTE_NAMES[((midi % 12) + 12) % 12]}${octave}`;
}

export function PianoRollViewer({ fileUrl }: PianoRollViewerProps) {
  const [data, setData] = useState<PianoRollData | null>(null);
  const [loadedUrl, setLoadedUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [orientation, setOrientation] = useState<'horizontal' | 'vertical'>('vertical');
  const [currentBeat, setCurrentBeat] = useState(0);
  const [speed, setSpeed] = useState(1.0);
  const [pxPerBeat, setPxPerBeat] = useState(56);
  const [metronome, setMetronome] = useState(false);
  const [hoveredNote, setHoveredNote] = useState<PianoRollNote | null>(null);

  const rowHeight = 16;
  const keyRailWidth = 68;
  const rulerHeight = 44;
  const horizontalGridWidth = 1040;
  const verticalRollHeight = 420;
  const verticalKeysHeight = 82;
  const verticalGutterWidth = 64;

  const gridCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const keysCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rulerCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const vGridCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const vKeysCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const masterGainRef = useRef<GainNode | null>(null);
  const playStartAudioTimeRef = useRef<number>(0);
  const playStartBeatRef = useRef<number>(0);
  const currentBeatRef = useRef<number>(0);
  const scheduledNoteIdxRef = useRef<number>(0);
  const nextMetronomeBeatRef = useRef<number>(0);
  const rafRef = useRef<number | null>(null);
  const schedulerTimerRef = useRef<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    currentBeatRef.current = 0;

    fetch(fileUrl)
      .then((res) => {
        if (!res.ok) throw new Error(`Gagal memuat data Piano Roll (${res.status})`);
        return res.json();
      })
      .then((json: PianoRollData) => {
        if (cancelled) return;
        json.notes.sort((a, b) => a.start_beat - b.start_beat || a.pitch - b.pitch);
        setData(json);
        setError(null);
        setLoadedUrl(fileUrl);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : 'Gagal memuat Piano Roll.');
        setLoadedUrl(fileUrl);
      });

    return () => {
      cancelled = true;
    };
  }, [fileUrl]);

  const loading = loadedUrl !== fileUrl;

  const ensureAudioContext = useCallback(() => {
    if (!audioCtxRef.current) {
      const ctx = new window.AudioContext();
      const compressor = ctx.createDynamicsCompressor();
      compressor.threshold.setValueAtTime(-14, ctx.currentTime);
      compressor.ratio.setValueAtTime(4, ctx.currentTime);

      const master = ctx.createGain();
      master.gain.setValueAtTime(0.38, ctx.currentTime);
      compressor.connect(master);
      master.connect(ctx.destination);

      audioCtxRef.current = ctx;
      masterGainRef.current = compressor as unknown as GainNode;
    }
    if (audioCtxRef.current.state === 'suspended') {
      void audioCtxRef.current.resume();
    }
    return { ctx: audioCtxRef.current, dest: masterGainRef.current! };
  }, []);

  const triggerSynthNote = useCallback(
    (pitch: number, when: number, durationSec: number, velocity: number) => {
      const { ctx, dest } = ensureAudioContext();
      const freq = midiToFreq(pitch);
      const gainVal = Math.max(0.05, Math.min(1.0, velocity / 127)) * 0.36;
      const dur = Math.max(0.08, Math.min(2.8, durationSec));

      const osc1 = ctx.createOscillator();
      const osc2 = ctx.createOscillator();
      osc1.type = 'triangle';
      osc2.type = 'sine';
      osc1.frequency.setValueAtTime(freq, when);
      osc2.frequency.setValueAtTime(freq * 2, when);

      const partialGain = ctx.createGain();
      partialGain.gain.setValueAtTime(0.22, when);

      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(Math.min(4800, freq * 6), when);
      filter.frequency.exponentialRampToValueAtTime(Math.max(400, freq * 1.8), when + dur);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, when);
      env.gain.linearRampToValueAtTime(gainVal, when + 0.008);
      env.gain.exponentialRampToValueAtTime(gainVal * 0.45, when + Math.min(0.14, dur * 0.4));
      env.gain.exponentialRampToValueAtTime(0.0001, when + dur + 0.06);

      osc1.connect(filter);
      osc2.connect(partialGain);
      partialGain.connect(filter);
      filter.connect(env);
      env.connect(dest);

      osc1.start(when);
      osc2.start(when);
      osc1.stop(when + dur + 0.08);
      osc2.stop(when + dur + 0.08);
    },
    [ensureAudioContext]
  );

  const triggerMetronomeClick = useCallback(
    (when: number, isDownbeat: boolean) => {
      const { ctx, dest } = ensureAudioContext();
      const osc = ctx.createOscillator();
      const env = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(isDownbeat ? 1150 : 780, when);
      env.gain.setValueAtTime(0.0001, when);
      env.gain.linearRampToValueAtTime(isDownbeat ? 0.24 : 0.14, when + 0.003);
      env.gain.exponentialRampToValueAtTime(0.0001, when + 0.045);
      osc.connect(env);
      env.connect(dest);
      osc.start(when);
      osc.stop(when + 0.05);
    },
    [ensureAudioContext]
  );

  const stopPlayback = useCallback((resetToStart = false) => {
    setIsPlaying(false);
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (schedulerTimerRef.current !== null) {
      window.clearInterval(schedulerTimerRef.current);
      schedulerTimerRef.current = null;
    }
    if (resetToStart) {
      currentBeatRef.current = 0;
      setCurrentBeat(0);
    }
  }, []);

  useEffect(() => {
    return () => {
      stopPlayback(false);
      if (audioCtxRef.current) {
        void audioCtxRef.current.close();
        audioCtxRef.current = null;
      }
    };
  }, [stopPlayback]);

  // Adjust playback origin seamlessly if speed changes while playing
  const handleSpeedChange = (nextSpeed: number) => {
    if (isPlaying && audioCtxRef.current) {
      const now = audioCtxRef.current.currentTime;
      playStartBeatRef.current = currentBeatRef.current;
      playStartAudioTimeRef.current = now;
    }
    setSpeed(nextSpeed);
  };

  useEffect(() => {
    if (!isPlaying || !data) return;

    const { ctx } = ensureAudioContext();
    const beatsPerSec = (data.bpm * speed) / 60;
    const beatsPerBar = data.time_signature[0] || 4;

    playStartAudioTimeRef.current = ctx.currentTime;
    playStartBeatRef.current = currentBeatRef.current;

    // Position note cursor at first note >= currentBeatRef.current
    const startIdx = data.notes.findIndex((n) => n.start_beat >= currentBeatRef.current - 0.01);
    scheduledNoteIdxRef.current = startIdx === -1 ? data.notes.length : startIdx;
    nextMetronomeBeatRef.current = Math.ceil(currentBeatRef.current);

    const scheduleAheadSec = 0.14;

    const runScheduler = () => {
      const now = ctx.currentTime;
      const horizonBeat =
        playStartBeatRef.current + (now + scheduleAheadSec - playStartAudioTimeRef.current) * beatsPerSec;

      while (scheduledNoteIdxRef.current < data.notes.length) {
        const note = data.notes[scheduledNoteIdxRef.current];
        if (note.start_beat > horizonBeat) break;
        const when =
          playStartAudioTimeRef.current + (note.start_beat - playStartBeatRef.current) / beatsPerSec;
        if (when >= now - 0.03) {
          triggerSynthNote(
            note.pitch,
            Math.max(now, when),
            note.duration_beats / beatsPerSec,
            note.velocity
          );
        }
        scheduledNoteIdxRef.current += 1;
      }

      if (metronome) {
        while (nextMetronomeBeatRef.current <= horizonBeat && nextMetronomeBeatRef.current <= data.total_beats) {
          const b = nextMetronomeBeatRef.current;
          const when = playStartAudioTimeRef.current + (b - playStartBeatRef.current) / beatsPerSec;
          if (when >= now - 0.02) {
            triggerMetronomeClick(Math.max(now, when), b % beatsPerBar === 0);
          }
          nextMetronomeBeatRef.current += 1;
        }
      }
    };

    runScheduler();
    schedulerTimerRef.current = window.setInterval(runScheduler, 25);

    const tickVisual = () => {
      const now = ctx.currentTime;
      const beatNow =
        playStartBeatRef.current + (now - playStartAudioTimeRef.current) * beatsPerSec;
      if (beatNow >= data.total_beats) {
        stopPlayback(true);
        return;
      }
      currentBeatRef.current = beatNow;
      setCurrentBeat(beatNow);

      rafRef.current = requestAnimationFrame(tickVisual);
    };
    rafRef.current = requestAnimationFrame(tickVisual);

    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (schedulerTimerRef.current !== null) {
        window.clearInterval(schedulerTimerRef.current);
        schedulerTimerRef.current = null;
      }
    };
  }, [
    isPlaying,
    data,
    speed,
    metronome,
    ensureAudioContext,
    triggerSynthNote,
    triggerMetronomeClick,
    stopPlayback,
  ]);

  const activePitches = useMemo(() => {
    const active = new Set<number>();
    if (!data) return active;
    for (const n of data.notes) {
      if (n.start_beat > currentBeat) break;
      if (n.start_beat <= currentBeat && currentBeat <= n.start_beat + n.duration_beats) {
        active.add(n.pitch);
      }
    }
    return active;
  }, [data, currentBeat]);

  const gridDimensions = useMemo(() => {
    if (!data) {
      const emptyLayout = buildVerticalPitchLayout(40, 76, verticalGutterWidth);
      return {
        width: horizontalGridWidth,
        height: 320,
        numRows: 20,
        vWidth: emptyLayout.totalWidth,
        vLayout: emptyLayout,
      };
    }
    const numRows = Math.max(12, data.max_pitch - data.min_pitch + 1);
    const vLayout = buildVerticalPitchLayout(data.min_pitch, data.max_pitch, verticalGutterWidth);
    return {
      width: horizontalGridWidth,
      height: numRows * rowHeight,
      numRows,
      vWidth: vLayout.totalWidth,
      vLayout,
    };
  }, [data]);

  // Draw Horizontal Piano Keys rail (white keys full width, black keys shorter/narrower on left)
  useEffect(() => {
    if (orientation !== 'horizontal') return;
    const canvas = keysCanvasRef.current;
    if (!canvas || !data) return;
    const dpr = window.devicePixelRatio || 1;
    const { height } = gridDimensions;
    canvas.width = keyRailWidth * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${keyRailWidth}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const blackKeyW = Math.round(keyRailWidth * 0.58);
    const blackKeyX = keyRailWidth - blackKeyW;

    // Pass 1: Seamless white-key full-width layer (low pitches at top, high pitches at bottom)
    for (let pitch = data.min_pitch; pitch <= data.max_pitch; pitch++) {
      const y = (pitch - data.min_pitch) * rowHeight;
      const pc = ((pitch % 12) + 12) % 12;
      const isBlack = BLACK_KEY_PCS.has(pc);
      const isActive = activePitches.has(pitch);

      if (!isBlack) {
        ctx.fillStyle = isActive ? '#ff5a26' : '#f2f0ec';
        ctx.fillRect(0, y, keyRailWidth, rowHeight);
      } else {
        // Upper half belongs to pitch-1 (white key above); lower half belongs to pitch+1 (white key below)
        const aboveActive = activePitches.has(pitch - 1);
        const belowActive = activePitches.has(pitch + 1);
        const halfH = rowHeight / 2;
        ctx.fillStyle = aboveActive ? '#ff5a26' : '#f2f0ec';
        ctx.fillRect(0, y, keyRailWidth, halfH);
        ctx.fillStyle = belowActive ? '#ff5a26' : '#f2f0ec';
        ctx.fillRect(0, y + halfH, keyRailWidth, halfH);
      }

      // Draw crisp divider lines at natural white-key boundaries (E-F, B-C, or left tail of black-key rows)
      ctx.strokeStyle = '#9b9fa8';
      ctx.lineWidth = 1;
      if (pc === 4 || pc === 11) {
        ctx.beginPath();
        ctx.moveTo(0, y + rowHeight - 0.5);
        ctx.lineTo(keyRailWidth, y + rowHeight - 0.5);
        ctx.stroke();
      } else if (isBlack) {
        ctx.beginPath();
        ctx.moveTo(0, y + rowHeight / 2);
        ctx.lineTo(blackKeyX, y + rowHeight / 2);
        ctx.stroke();
      }

      if (!isBlack && (pc === 0 || isActive || hoveredNote?.pitch === pitch)) {
        ctx.fillStyle = isActive ? '#ffffff' : '#3a3d45';
        ctx.font = 'bold 10px "JetBrains Mono", monospace';
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'left';
        ctx.fillText(midiToName(pitch), 6, y + rowHeight / 2);
      }
    }

    // Pass 2: Shorter, narrower black keys raised on the right side (facing the note grid)
    for (let pitch = data.min_pitch; pitch <= data.max_pitch; pitch++) {
      const pc = ((pitch % 12) + 12) % 12;
      if (!BLACK_KEY_PCS.has(pc)) continue;
      const y = (pitch - data.min_pitch) * rowHeight;
      const isActive = activePitches.has(pitch);

      ctx.fillStyle = isActive ? '#ff5a26' : '#16171a';
      ctx.fillRect(blackKeyX, y + 1, blackKeyW, rowHeight - 2);
      ctx.strokeStyle = isActive ? '#ffb088' : '#34373e';
      ctx.lineWidth = 1;
      ctx.strokeRect(blackKeyX + 0.5, y + 1.5, blackKeyW - 1, rowHeight - 3);

      if (isActive || hoveredNote?.pitch === pitch) {
        ctx.fillStyle = isActive ? '#ffffff' : '#e4e6eb';
        ctx.font = 'bold 9px "JetBrains Mono", monospace';
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'right';
        ctx.fillText(midiToName(pitch), keyRailWidth - 5, y + rowHeight / 2);
        ctx.textAlign = 'left';
      }
    }
  }, [orientation, data, gridDimensions, activePitches, hoveredNote]);

  // Draw Top Measure & Chord Ruler (gliding right->left toward piano hit-line at x=0)
  useEffect(() => {
    if (orientation !== 'horizontal') return;
    const canvas = rulerCanvasRef.current;
    if (!canvas || !data) return;
    const dpr = window.devicePixelRatio || 1;
    const { width } = gridDimensions;
    canvas.width = width * dpr;
    canvas.height = rulerHeight * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${rulerHeight}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#141518';
    ctx.fillRect(0, 0, width, rulerHeight);

    const beatsPerBar = data.time_signature[0] || 4;
    const visibleBeatsSpan = width / pxPerBeat;
    const minBeat = Math.max(0, Math.floor(currentBeat - 1));
    const maxBeat = Math.min(Math.ceil(data.total_beats), Math.ceil(currentBeat + visibleBeatsSpan + 1));

    for (let b = minBeat; b <= maxBeat; b++) {
      const x = (b - currentBeat) * pxPerBeat;
      if (x < -2 || x > width + 2) continue;
      const isBar = b % beatsPerBar === 0;
      ctx.strokeStyle = isBar ? '#3a3d45' : '#22242a';
      ctx.lineWidth = isBar ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(x, isBar ? 18 : 30);
      ctx.lineTo(x, rulerHeight);
      ctx.stroke();

      if (isBar) {
        const barNum = Math.floor(b / beatsPerBar) + 1;
        ctx.fillStyle = '#8b8f99';
        ctx.font = '600 11px "JetBrains Mono", monospace';
        ctx.fillText(`M${barNum}`, x + 4, 34);
      }
    }

    // Chord symbols gliding with beat ruler
    ctx.font = 'bold 11px "JetBrains Mono", monospace';
    for (const ch of data.chords) {
      if (ch.beat < minBeat - 2 || ch.beat > maxBeat + 1) continue;
      const x = (ch.beat - currentBeat) * pxPerBeat + 4;
      if (x < -40 || x > width) continue;
      ctx.fillStyle = '#ff9872';
      ctx.fillText(ch.name, x, 14);
    }

    // Fixed NOW hit marker at left edge touching piano
    ctx.fillStyle = '#ff5a26';
    ctx.beginPath();
    ctx.moveTo(0, rulerHeight - 10);
    ctx.lineTo(8, rulerHeight - 10);
    ctx.lineTo(0, rulerHeight);
    ctx.closePath();
    ctx.fill();
  }, [orientation, data, gridDimensions, pxPerBeat, currentBeat]);

  // Draw Piano Roll Grid + Scrolling Notes flowing right->left into the piano at x=0
  useEffect(() => {
    if (orientation !== 'horizontal') return;
    const canvas = gridCanvasRef.current;
    if (!canvas || !data) return;
    const dpr = window.devicePixelRatio || 1;
    const { width, height } = gridDimensions;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    // Background row stripes (low pitches at top, high pitches at bottom)
    for (let pitch = data.min_pitch; pitch <= data.max_pitch; pitch++) {
      const y = (pitch - data.min_pitch) * rowHeight;
      const isBlack = BLACK_KEY_PCS.has(((pitch % 12) + 12) % 12);
      const isActive = activePitches.has(pitch);
      ctx.fillStyle = isActive
        ? 'rgba(255, 90, 38, 0.14)'
        : isBlack
          ? '#121316'
          : '#18191d';
      ctx.fillRect(0, y, width, rowHeight);

      ctx.strokeStyle = pitch % 12 === 11 ? '#2e3038' : '#202227';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, y + rowHeight - 0.5);
      ctx.lineTo(width, y + rowHeight - 0.5);
      ctx.stroke();
    }

    // Vertical beat & barlines scrolling toward x=0
    const beatsPerBar = data.time_signature[0] || 4;
    const visibleBeatsSpan = width / pxPerBeat;
    const minBeat = Math.max(0, Math.floor(currentBeat - 1));
    const maxBeat = Math.min(Math.ceil(data.total_beats), Math.ceil(currentBeat + visibleBeatsSpan + 1));

    for (let b = minBeat; b <= maxBeat; b++) {
      const x = (b - currentBeat) * pxPerBeat;
      if (x < -2 || x > width + 2) continue;
      const isBar = b % beatsPerBar === 0;
      ctx.strokeStyle = isBar ? '#34373e' : '#212329';
      ctx.lineWidth = isBar ? 1.4 : 1;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }

    // Notes flowing from right to left straight into the piano rail at x=0
    for (const note of data.notes) {
      const noteEnd = note.start_beat + note.duration_beats;
      if (noteEnd < currentBeat - 0.5 || note.start_beat > currentBeat + visibleBeatsSpan + 0.5) {
        continue;
      }
      const x = (note.start_beat - currentBeat) * pxPerBeat;
      const w = Math.max(5, note.duration_beats * pxPerBeat - 1.5);
      const y = (note.pitch - data.min_pitch) * rowHeight + 1.5;
      const h = rowHeight - 3;

      if (x + w < 0 || x > width) continue;

      const isActive = note.start_beat <= currentBeat && currentBeat <= noteEnd;
      const isHovered = hoveredNote?.id === note.id;

      const alpha = 0.62 + (note.velocity / 127) * 0.38;
      ctx.fillStyle = isActive
        ? '#ffd166'
        : isHovered
          ? '#ff9872'
          : `rgba(255, 90, 38, ${alpha.toFixed(2)})`;

      ctx.beginPath();
      ctx.roundRect(x, y, w, h, 3);
      ctx.fill();

      if (isActive || isHovered) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }

    // Fixed NOW hit-line glowing right at the piano edge (x=0)
    ctx.strokeStyle = '#ff5a26';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(1.5, 0);
    ctx.lineTo(1.5, height);
    ctx.stroke();
  }, [orientation, data, gridDimensions, pxPerBeat, currentBeat, activePitches, hoveredNote]);

  // Draw Vertical (Synthesia-style) Falling Notes Canvas
  useEffect(() => {
    if (orientation !== 'vertical') return;
    const canvas = vGridCanvasRef.current;
    if (!canvas || !data) return;

    const dpr = window.devicePixelRatio || 1;
    const { vWidth, vLayout } = gridDimensions;
    const height = verticalRollHeight;
    canvas.width = vWidth * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${vWidth}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    // Left measure/chord gutter background
    ctx.fillStyle = '#141518';
    ctx.fillRect(0, 0, verticalGutterWidth, height);

    // Pitch lane backgrounds: white lanes first, then narrower black-key lane guides
    for (let pitch = data.min_pitch; pitch <= data.max_pitch; pitch++) {
      const rect = vLayout.rects.get(pitch);
      if (!rect || rect.isBlack) continue;
      const pc = ((pitch % 12) + 12) % 12;
      const isActive = activePitches.has(pitch);

      ctx.fillStyle = isActive ? 'rgba(255, 90, 38, 0.14)' : '#18191d';
      ctx.fillRect(rect.x, 0, rect.w, height);

      ctx.strokeStyle = pc === 0 ? '#2f323a' : '#202227';
      ctx.lineWidth = pc === 0 ? 1.4 : 1;
      ctx.beginPath();
      ctx.moveTo(rect.x + 0.5, 0);
      ctx.lineTo(rect.x + 0.5, height);
      ctx.stroke();
    }
    for (let pitch = data.min_pitch; pitch <= data.max_pitch; pitch++) {
      const rect = vLayout.rects.get(pitch);
      if (!rect || !rect.isBlack) continue;
      const isActive = activePitches.has(pitch);
      ctx.fillStyle = isActive ? 'rgba(255, 90, 38, 0.16)' : 'rgba(14, 15, 18, 0.65)';
      ctx.fillRect(rect.x, 0, rect.w, height);
    }

    // Horizontal beat & measure lines (falling from top to bottom hit line)
    const beatsPerBar = data.time_signature[0] || 4;
    const visibleBeatsSpan = height / pxPerBeat;
    const minBeat = Math.max(0, Math.floor(currentBeat - 1));
    const maxBeat = Math.min(Math.ceil(data.total_beats), Math.ceil(currentBeat + visibleBeatsSpan + 1));

    for (let b = minBeat; b <= maxBeat; b++) {
      const y = height - (b - currentBeat) * pxPerBeat;
      if (y < -2 || y > height + 2) continue;
      const isBar = b % beatsPerBar === 0;
      ctx.strokeStyle = isBar ? '#34373e' : '#212329';
      ctx.lineWidth = isBar ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(vWidth, y);
      ctx.stroke();

      if (isBar) {
        const barNum = Math.floor(b / beatsPerBar) + 1;
        ctx.fillStyle = '#8b8f99';
        ctx.font = '600 11px "JetBrains Mono", monospace';
        ctx.fillText(`M${barNum}`, 8, y - 6);
      }
    }

    // Chord markers in left gutter
    ctx.font = 'bold 11px "JetBrains Mono", monospace';
    for (const ch of data.chords) {
      if (ch.beat < minBeat - 2 || ch.beat > maxBeat + 1) continue;
      const y = height - (ch.beat - currentBeat) * pxPerBeat;
      if (y < 12 || y > height) continue;
      ctx.fillStyle = '#ff9872';
      ctx.fillText(ch.name, 8, y - 20);
    }

    // Falling notes aligned to each white/black key width
    for (const note of data.notes) {
      const noteEnd = note.start_beat + note.duration_beats;
      if (noteEnd < currentBeat - 0.5 || note.start_beat > currentBeat + visibleBeatsSpan + 0.5) {
        continue;
      }
      const keyRect = vLayout.rects.get(note.pitch);
      if (!keyRect) continue;
      const x = keyRect.x + 1.5;
      const w = Math.max(7, keyRect.w - 3);
      const yBottom = height - (note.start_beat - currentBeat) * pxPerBeat;
      const noteH = Math.max(6, note.duration_beats * pxPerBeat - 2);
      const yTop = yBottom - noteH;

      if (yBottom < 0 || yTop > height) continue;

      const isActive = note.start_beat <= currentBeat && currentBeat <= noteEnd;
      const isHovered = hoveredNote?.id === note.id;
      const alpha = 0.65 + (note.velocity / 127) * 0.35;

      ctx.fillStyle = isActive
        ? '#ffd166'
        : isHovered
          ? '#ff9872'
          : keyRect.isBlack
            ? `rgba(219, 68, 22, ${alpha.toFixed(2)})`
            : `rgba(255, 90, 38, ${alpha.toFixed(2)})`;

      ctx.beginPath();
      ctx.roundRect(x, yTop, w, noteH, 3);
      ctx.fill();

      if (isActive || isHovered) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      if (noteH >= 15 && w >= 16) {
        ctx.fillStyle = '#141518';
        ctx.font = 'bold 9px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(note.note_name, x + w / 2, yBottom - Math.min(noteH / 2, 10));
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
      }
    }

    // Bottom hit-line glow
    ctx.strokeStyle = '#ff5a26';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(0, height - 1.5);
    ctx.lineTo(vWidth, height - 1.5);
    ctx.stroke();
  }, [orientation, data, gridDimensions, pxPerBeat, currentBeat, activePitches, hoveredNote]);

  // Draw Bottom Horizontal Piano Keyboard for Vertical Mode (real white & black key proportions)
  useEffect(() => {
    if (orientation !== 'vertical') return;
    const canvas = vKeysCanvasRef.current;
    if (!canvas || !data) return;

    const dpr = window.devicePixelRatio || 1;
    const { vWidth, vLayout } = gridDimensions;
    const height = verticalKeysHeight;
    canvas.width = vWidth * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${vWidth}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    // Left PIANO label block
    ctx.fillStyle = '#141518';
    ctx.fillRect(0, 0, verticalGutterWidth, height);
    ctx.fillStyle = '#8b8f99';
    ctx.font = 'bold 10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText('PIANO', verticalGutterWidth / 2, height / 2);
    ctx.textAlign = 'left';

    // Pass 1: White keys side-by-side (full height, wider width)
    for (let pitch = data.min_pitch; pitch <= data.max_pitch; pitch++) {
      const rect = vLayout.rects.get(pitch);
      if (!rect || rect.isBlack) continue;
      const pc = ((pitch % 12) + 12) % 12;
      const isActive = activePitches.has(pitch);

      ctx.fillStyle = isActive ? '#ff5a26' : '#f2f0ec';
      ctx.fillRect(rect.x, 0, rect.w, height);
      ctx.strokeStyle = '#6c707a';
      ctx.lineWidth = 1;
      ctx.strokeRect(rect.x + 0.5, 0.5, rect.w - 1, height - 1);

      if (pc === 0 || isActive || hoveredNote?.pitch === pitch) {
        ctx.fillStyle = isActive ? '#ffffff' : '#3a3d45';
        ctx.font = 'bold 9px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        ctx.fillText(midiToName(pitch), rect.x + rect.w / 2, height - 9);
        ctx.textAlign = 'left';
      }
    }

    // Pass 2: Shorter, narrower black keys raised on top of white-key seams
    const blackKeyH = Math.round(height * 0.62);
    for (let pitch = data.min_pitch; pitch <= data.max_pitch; pitch++) {
      const rect = vLayout.rects.get(pitch);
      if (!rect || !rect.isBlack) continue;
      const isActive = activePitches.has(pitch);

      ctx.fillStyle = isActive ? '#ff5a26' : '#16171a';
      ctx.beginPath();
      ctx.roundRect(rect.x, 0, rect.w, blackKeyH, [0, 0, 3, 3]);
      ctx.fill();

      ctx.strokeStyle = isActive ? '#ffb088' : '#34373e';
      ctx.lineWidth = 1;
      ctx.stroke();

      if (isActive || hoveredNote?.pitch === pitch) {
        ctx.fillStyle = isActive ? '#ffffff' : '#e4e6eb';
        ctx.font = 'bold 8px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        ctx.fillText(midiToName(pitch), rect.x + rect.w / 2, blackKeyH - 9);
        ctx.textAlign = 'left';
      }
    }
  }, [orientation, data, gridDimensions, activePitches, hoveredNote]);

  const seekToBeat = (beat: number) => {
    if (!data) return;
    const clamped = Math.max(0, Math.min(data.total_beats, beat));
    currentBeatRef.current = clamped;
    setCurrentBeat(clamped);
    if (isPlaying && audioCtxRef.current) {
      playStartBeatRef.current = clamped;
      playStartAudioTimeRef.current = audioCtxRef.current.currentTime;
      const idx = data.notes.findIndex((n) => n.start_beat >= clamped - 0.01);
      scheduledNoteIdxRef.current = idx === -1 ? data.notes.length : idx;
      nextMetronomeBeatRef.current = Math.ceil(clamped);
    }
  };

  const handleRulerClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!rulerCanvasRef.current) return;
    const rect = rulerCanvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    seekToBeat(currentBeat + x / pxPerBeat);
  };

  const findNoteAt = (x: number, y: number): PianoRollNote | null => {
    if (!data) return null;
    const beat = currentBeat + x / pxPerBeat;
    const pitch = data.min_pitch + Math.floor(y / rowHeight);
    for (const n of data.notes) {
      if (n.pitch === pitch && beat >= n.start_beat && beat <= n.start_beat + Math.max(0.15, n.duration_beats)) {
        return n;
      }
    }
    return null;
  };

  const handleGridClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!gridCanvasRef.current) return;
    const rect = gridCanvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const clickedNote = findNoteAt(x, y);
    if (clickedNote) {
      const ctx = ensureAudioContext().ctx;
      triggerSynthNote(clickedNote.pitch, ctx.currentTime, 0.45, clickedNote.velocity);
      seekToBeat(clickedNote.start_beat);
      return;
    }
    seekToBeat(currentBeat + x / pxPerBeat);
  };

  const handleGridMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!gridCanvasRef.current) return;
    const rect = gridCanvasRef.current.getBoundingClientRect();
    const note = findNoteAt(e.clientX - rect.left, e.clientY - rect.top);
    setHoveredNote(note);
  };

  const handleKeyRailClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!keysCanvasRef.current || !data) return;
    const rect = keysCanvasRef.current.getBoundingClientRect();
    const y = e.clientY - rect.top;
    const pitch = data.min_pitch + Math.floor(y / rowHeight);
    if (pitch >= data.min_pitch && pitch <= data.max_pitch) {
      const ctx = ensureAudioContext().ctx;
      triggerSynthNote(pitch, ctx.currentTime, 0.5, 95);
    }
  };

  const findVerticalPitchAtX = (x: number, yInKeys?: number): number | null => {
    if (!data || x < verticalGutterWidth) return null;
    const { rects } = gridDimensions.vLayout;
    const checkBlackFirst = yInKeys === undefined || yInKeys <= Math.round(verticalKeysHeight * 0.62);
    if (checkBlackFirst) {
      for (const [pitch, rect] of rects.entries()) {
        if (rect.isBlack && x >= rect.x && x <= rect.x + rect.w) {
          return pitch;
        }
      }
    }
    for (const [pitch, rect] of rects.entries()) {
      if (!rect.isBlack && x >= rect.x && x <= rect.x + rect.w) {
        return pitch;
      }
    }
    return null;
  };

  const findVerticalNoteAt = (x: number, y: number): PianoRollNote | null => {
    if (!data || x < verticalGutterWidth) return null;
    const beat = currentBeat + (verticalRollHeight - y) / pxPerBeat;
    const { rects } = gridDimensions.vLayout;
    for (const checkBlack of [true, false]) {
      for (const n of data.notes) {
        const rect = rects.get(n.pitch);
        if (
          rect &&
          rect.isBlack === checkBlack &&
          x >= rect.x &&
          x <= rect.x + rect.w &&
          beat >= n.start_beat &&
          beat <= n.start_beat + Math.max(0.15, n.duration_beats)
        ) {
          return n;
        }
      }
    }
    return null;
  };

  const handleVerticalGridClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!vGridCanvasRef.current) return;
    const rect = vGridCanvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const clickedNote = findVerticalNoteAt(x, y);
    if (clickedNote) {
      const ctx = ensureAudioContext().ctx;
      triggerSynthNote(clickedNote.pitch, ctx.currentTime, 0.45, clickedNote.velocity);
      seekToBeat(clickedNote.start_beat);
      return;
    }
    const targetBeat = currentBeat + (verticalRollHeight - y) / pxPerBeat;
    seekToBeat(targetBeat);
  };

  const handleVerticalGridMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!vGridCanvasRef.current) return;
    const rect = vGridCanvasRef.current.getBoundingClientRect();
    setHoveredNote(findVerticalNoteAt(e.clientX - rect.left, e.clientY - rect.top));
  };

  const handleVerticalWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const deltaBeats = -e.deltaY / pxPerBeat;
    seekToBeat(currentBeatRef.current + deltaBeats);
  };

  const handleVerticalKeysClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!vKeysCanvasRef.current || !data) return;
    const rect = vKeysCanvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const pitch = findVerticalPitchAtX(x, y);
    if (pitch !== null) {
      const ctx = ensureAudioContext().ctx;
      triggerSynthNote(pitch, ctx.currentTime, 0.5, 95);
    }
  };

  if (loading) {
    return <div style={{ padding: 24, color: 'var(--muted)' }}>Memuat data Piano Roll...</div>;
  }

  if (error || !data) {
    return <div className="error-box">{error || 'Data Piano Roll tidak tersedia.'}</div>;
  }

  const beatsPerBar = data.time_signature[0] || 4;
  const displayBar = Math.floor(currentBeat / beatsPerBar) + 1;
  const displayBeat = (currentBeat % beatsPerBar) + 1;

  return (
    <div>
      <div className="toolbar">
        <div className="toolbar-group">
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => (isPlaying ? stopPlayback(false) : setIsPlaying(true))}
          >
            {isPlaying ? <Pause size={16} /> : <Play size={16} />}
            {isPlaying ? 'Jeda' : 'Putar Piano Roll'}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => stopPlayback(true)}
          >
            <Square size={15} />
            Stop
          </button>
          <button
            type="button"
            className={`btn btn-sm ${metronome ? 'btn-active' : ''}`}
            onClick={() => setMetronome((v) => !v)}
          >
            <Volume2 size={15} />
            Metronom
          </button>

          <button
            type="button"
            className={`btn btn-sm ${orientation === 'horizontal' ? 'btn-active' : ''}`}
            onClick={() => setOrientation('horizontal')}
          >
            <AlignHorizontalJustifyStart size={15} />
            Horizontal
          </button>
          <button
            type="button"
            className={`btn btn-sm ${orientation === 'vertical' ? 'btn-active' : ''}`}
            onClick={() => setOrientation('vertical')}
          >
            <AlignVerticalJustifyEnd size={15} />
            Vertikal
          </button>

          <select
            aria-label="Kecepatan Piano Roll"
            value={speed}
            onChange={(e) => handleSpeedChange(Number(e.target.value))}
            style={{
              background: 'var(--surface-alt)',
              color: 'var(--text)',
              border: '1px solid var(--border)',
              borderRadius: '8px',
              padding: '6px 10px',
              fontSize: '0.82rem',
            }}
          >
            <option value={0.5}>0.5x</option>
            <option value={0.75}>0.75x</option>
            <option value={1.0}>1.0x</option>
            <option value={1.25}>1.25x</option>
          </select>

          <span style={{ fontSize: '0.82rem', color: 'var(--muted)', fontVariantNumeric: 'tabular-nums' }}>
            Bar {displayBar} · Beat {displayBeat.toFixed(1)}
          </span>
        </div>

        <div className="toolbar-group">
          {hoveredNote && (
            <span
              style={{
                fontSize: '0.76rem',
                fontFamily: 'var(--mono)',
                padding: '4px 10px',
                borderRadius: 6,
                background: 'var(--surface-alt)',
                border: '1px solid var(--border)',
                color: '#ff9872',
              }}
            >
              {hoveredNote.note_name} · M{hoveredNote.measure} · Dur {hoveredNote.duration_beats}b
              {hoveredNote.string && hoveredNote.fret !== null
                ? ` · S${hoveredNote.string} Fret ${hoveredNote.fret}`
                : ''}
            </span>
          )}
          <button
            type="button"
            className="btn btn-sm"
            title="Perkecil Horizontal"
            onClick={() => setPxPerBeat((v) => Math.max(28, v - 12))}
          >
            <ZoomOut size={15} />
          </button>
          <button
            type="button"
            className="btn btn-sm"
            title="Perbesar Horizontal"
            onClick={() => setPxPerBeat((v) => Math.min(120, v + 12))}
          >
            <ZoomIn size={15} />
          </button>
        </div>
      </div>

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 12,
          marginBottom: 10,
          padding: '8px 12px',
          background: 'var(--surface-alt)',
          borderRadius: 10,
          border: '1px solid var(--border)',
        }}
      >
        <span style={{ fontSize: '0.78rem', color: 'var(--muted)', fontWeight: 600 }}>
          Posisi Lagu:
        </span>
        <input
          type="range"
          aria-label="Posisi Beat Piano Roll"
          min={0}
          max={data.total_beats}
          step={0.25}
          value={currentBeat}
          onChange={(e) => seekToBeat(Number(e.target.value))}
          style={{ flex: 1, accentColor: 'var(--accent)' }}
        />
        <span style={{ fontSize: '0.78rem', color: 'var(--muted)', fontVariantNumeric: 'tabular-nums' }}>
          {Math.round((currentBeat / Math.max(1, data.total_beats)) * 100)}%
        </span>
      </div>

      {orientation === 'horizontal' ? (
        <div
          style={{
            border: '1px solid var(--border)',
            borderRadius: 8,
            overflow: 'auto',
            maxHeight: '68vh',
            background: '#101113',
            position: 'relative',
          }}
        >
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: `${keyRailWidth}px ${gridDimensions.width}px`,
              gridTemplateRows: `${rulerHeight}px ${gridDimensions.height}px`,
              width: keyRailWidth + gridDimensions.width,
            }}
          >
            {/* Top-left corner */}
            <div
              style={{
                position: 'sticky',
                top: 0,
                left: 0,
                zIndex: 4,
                background: '#141518',
                borderRight: '1px solid var(--border)',
                borderBottom: '1px solid var(--border)',
                display: 'grid',
                placeItems: 'center',
                fontSize: '0.68rem',
                fontFamily: 'var(--mono)',
                color: 'var(--muted)',
                fontWeight: 600,
              }}
            >
              PIANO
            </div>

            {/* Sticky top measure/chord ruler */}
            <div
              style={{
                position: 'sticky',
                top: 0,
                zIndex: 3,
                borderBottom: '1px solid var(--border)',
              }}
            >
              <canvas
                ref={rulerCanvasRef}
                onClick={handleRulerClick}
                style={{ display: 'block', cursor: 'pointer' }}
              />
            </div>

            {/* Sticky left piano keyboard */}
            <div
              style={{
                position: 'sticky',
                left: 0,
                zIndex: 2,
                borderRight: '1px solid var(--border)',
              }}
            >
              <canvas
                ref={keysCanvasRef}
                onClick={handleKeyRailClick}
                style={{ display: 'block', cursor: 'pointer' }}
              />
            </div>

            {/* Main note grid */}
            <div>
              <canvas
                ref={gridCanvasRef}
                onClick={handleGridClick}
                onMouseMove={handleGridMove}
                onMouseLeave={() => setHoveredNote(null)}
                style={{ display: 'block', cursor: 'crosshair' }}
              />
            </div>
          </div>
        </div>
      ) : (
        <div
          style={{
            border: '1px solid var(--border)',
            borderRadius: 8,
            overflowX: 'auto',
            overflowY: 'hidden',
            background: '#101113',
          }}
        >
          <div style={{ width: gridDimensions.vWidth }}>
            <canvas
              ref={vGridCanvasRef}
              onClick={handleVerticalGridClick}
              onMouseMove={handleVerticalGridMove}
              onMouseLeave={() => setHoveredNote(null)}
              onWheel={handleVerticalWheel}
              style={{ display: 'block', cursor: 'crosshair' }}
            />
            <canvas
              ref={vKeysCanvasRef}
              onClick={handleVerticalKeysClick}
              style={{ display: 'block', cursor: 'pointer', borderTop: '1px solid var(--border)' }}
            />
          </div>
        </div>
      )}
    </div>
  );
}
