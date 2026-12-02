import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import {
  Disc3,
  Download,
  FileCode2,
  FileMusic,
  Guitar,
  Loader2,
  Piano,
  Play,
  Upload,
} from 'lucide-react';
import { AlphaTabViewer } from './components/AlphaTabViewer';
import { PianoRollViewer } from './components/PianoRollViewer';

interface TuningOption {
  id: string;
  label: string;
}

interface JobResponse {
  job_id: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  stage: string;
  progress: number;
  message: string;
  error?: string | null;
  ascii_tab?: string | null;
  available_files?: string[];
  metadata?: {
    title: string;
    tuning: string;
    capo: number;
    bpm: number;
    time_signature: string;
    key_signature: string;
    stats: Record<string, number | string>;
  };
}

const DEFAULT_TUNINGS: TuningOption[] = [
  { id: 'standard', label: 'Standard (E A D G B E)' },
  { id: 'drop_d', label: 'Drop D (D A D G B E)' },
  { id: 'half_step_down', label: 'Half-Step Down (Eb Ab Db Gb Bb Eb)' },
  { id: 'dadgad', label: 'DADGAD (D A D G A D)' },
  { id: 'open_g', label: 'Open G (D G D G B D)' },
];

function StudioToggle({
  title,
  desc,
  checked,
  onChange,
}: {
  title: string;
  desc: string;
  checked: boolean;
  onChange: (next: boolean) => void;
}) {
  return (
    <div
      role="switch"
      aria-checked={checked}
      tabIndex={0}
      className="toggle-row"
      onClick={() => onChange(!checked)}
      onKeyDown={(e) => {
        if (e.key === ' ' || e.key === 'Enter') {
          e.preventDefault();
          onChange(!checked);
        }
      }}
    >
      <div className="toggle-text">
        <span className="toggle-title">{title}</span>
        <span className="toggle-desc">{desc}</span>
      </div>
      <div className={`switch-track ${checked ? 'on' : ''}`}>
        <div className="switch-thumb" />
      </div>
    </div>
  );
}

export function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [backendOnline, setBackendOnline] = useState(false);
  const [tunings, setTunings] = useState<TuningOption[]>(DEFAULT_TUNINGS);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [title, setTitle] = useState('');
  const [tuningId, setTuningId] = useState('standard');
  const [capo, setCapo] = useState(0);
  const [soloGuitar, setSoloGuitar] = useState(false);
  const [subdivision, setSubdivision] = useState(4);
  const [dspPreprocess, setDspPreprocess] = useState(true);

  const [submitting, setSubmitting] = useState(false);
  const [job, setJob] = useState<JobResponse | null>(null);
  const [uiError, setUiError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<'interactive' | 'pianoroll' | 'ascii'>('interactive');
  const [scoreSource, setScoreSource] = useState<'gp5' | 'musicxml'>('gp5');

  useEffect(() => {
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : Promise.reject()))
      .then((data) => {
        setBackendOnline(true);
        if (Array.isArray(data.tunings) && data.tunings.length > 0) {
          setTunings(data.tunings);
        }
      })
      .catch(() => setBackendOnline(false));
  }, []);

  useEffect(() => {
    if (!job || job.status === 'completed' || job.status === 'failed') {
      return;
    }

    const timer = window.setInterval(async () => {
      try {
        const res = await fetch(`/api/jobs/${job.job_id}`);
        if (!res.ok) return;
        const next: JobResponse = await res.json();
        setJob(next);
      } catch {
        // Keep polling while server processes audio
      }
    }, 1500);

    return () => window.clearInterval(timer);
  }, [job]);

  const handleFileChosen = (file: File | null) => {
    if (!file) return;
    setSelectedFile(file);
    setUiError(null);
    if (!title.trim()) {
      setTitle(file.name.replace(/\.[^/.]+$/, ''));
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0] ?? null;
    handleFileChosen(file);
  };

  const handleFileInput = (e: ChangeEvent<HTMLInputElement>) => {
    handleFileChosen(e.target.files?.[0] ?? null);
  };

  const handleSubmit = async () => {
    if (!selectedFile) {
      setUiError('Pilih file MP3 atau audio terlebih dahulu.');
      return;
    }

    setSubmitting(true);
    setUiError(null);
    setJob(null);

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);
      formData.append('title', title.trim() || selectedFile.name);
      formData.append('tuning_id', tuningId);
      formData.append('capo', String(capo));
      formData.append('solo_guitar', String(soloGuitar));
      formData.append('subdivision', String(subdivision));
      formData.append('dsp_preprocess', String(dspPreprocess));

      const res = await fetch('/api/transcribe', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server mengembalikan status ${res.status}`);
      }

      const data = await res.json();
      setJob({
        job_id: data.job_id,
        status: 'queued',
        stage: 'queued',
        progress: 2,
        message: 'Mengunggah file dan memulai antrean...',
      });
    } catch (err) {
      setUiError(err instanceof Error ? err.message : 'Gagal mengirim file ke server.');
    } finally {
      setSubmitting(false);
    }
  };

  const isProcessing = job !== null && (job.status === 'queued' || job.status === 'processing');

  return (
    <div className="studio-shell">
      <header className="studio-topbar">
        <div className="studio-brand">
          <div className="brand-mark">
            <Guitar size={17} strokeWidth={2.3} />
          </div>
          <span className="brand-title">FRETLAB</span>
          <span className="brand-sub">MP3 → TAB &amp; PARTITUR WORKSTATION</span>
        </div>

        <div className="topbar-right">
          <div className="led-pill">
            <span className={`led-dot ${backendOnline ? 'online' : ''}`} />
            {backendOnline ? 'ENGINE ONLINE' : 'ENGINE OFFLINE'}
          </div>
        </div>
      </header>

      <div className="workstation">
        <aside className="rack-panel">
          <div>
            <div className="rack-section-label">
              <span>01 / Audio Source</span>
              <span>MP3 · WAV · FLAC</span>
            </div>
            <div
              className={`audio-bay ${isDragging ? 'dragging' : ''}`}
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".mp3,.wav,.flac,.ogg,.m4a,audio/*"
                hidden
                onChange={handleFileInput}
              />
              <div className="audio-bay-head">
                <div className="audio-bay-icon">
                  <Upload size={16} />
                </div>
                <div>
                  <div className="audio-bay-title">
                    {selectedFile ? 'Ganti File Audio' : 'Muat Track Audio'}
                  </div>
                  <div className="audio-bay-sub">Klik atau seret file ke bay ini</div>
                </div>
              </div>

              {selectedFile && (
                <div className="loaded-file-chip">
                  <span>{selectedFile.name}</span>
                  <span>{(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</span>
                </div>
              )}
            </div>
          </div>

          <div>
            <div className="rack-section-label">
              <span>02 / Session Parameters</span>
            </div>
            <div className="controls-grid">
              <div className="ctrl-field full">
                <label htmlFor="song-title">Judul Lagu</label>
                <input
                  id="song-title"
                  type="text"
                  placeholder="Nama track pada partitur..."
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                />
              </div>

              <div className="ctrl-field full">
                <label htmlFor="tuning">Tuning Gitar</label>
                <select
                  id="tuning"
                  value={tuningId}
                  onChange={(e) => setTuningId(e.target.value)}
                >
                  {tunings.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="ctrl-field">
                <label htmlFor="capo">Capo (Fret)</label>
                <input
                  id="capo"
                  type="number"
                  min={0}
                  max={12}
                  value={capo}
                  onChange={(e) => setCapo(Number(e.target.value))}
                />
              </div>

              <div className="ctrl-field">
                <label htmlFor="subdivision">Kuantisasi</label>
                <select
                  id="subdivision"
                  value={subdivision}
                  onChange={(e) => setSubdivision(Number(e.target.value))}
                >
                  <option value={1}>1/4 Note</option>
                  <option value={2}>1/8 Note</option>
                  <option value={3}>1/8 Triplet</option>
                  <option value={4}>1/16 Note</option>
                </select>
              </div>
            </div>
          </div>

          <div>
            <div className="rack-section-label">
              <span>03 / Signal Routing</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <StudioToggle
                title="Gitar Solo (Skip Demucs)"
                desc="Aktifkan jika audio tanpa drum/vokal"
                checked={soloGuitar}
                onChange={setSoloGuitar}
              />
              <StudioToggle
                title="Audio DSP Cleanup"
                desc="HPF 72Hz + HPSS peredam transien pick"
                checked={dspPreprocess}
                onChange={setDspPreprocess}
              />
            </div>
          </div>

          <button
            type="button"
            className="btn btn-primary"
            style={{ width: '100%', padding: '11px 16px' }}
            disabled={!selectedFile || submitting || isProcessing}
            onClick={handleSubmit}
          >
            {submitting || isProcessing ? (
              <Loader2 size={16} className="spin" />
            ) : (
              <Play size={15} fill="currentColor" />
            )}
            {isProcessing ? 'MEMPROSES SIGNAL...' : 'GENERATE TAB & PARTITUR'}
          </button>

          {uiError && <div className="error-box">{uiError}</div>}

          {job && job.status !== 'completed' && (
            <div className="rack-progress">
              <div className="progress-head">
                <span>STAGE: {job.stage.toUpperCase()}</span>
                <span>{job.progress}%</span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${job.progress}%` }} />
              </div>
              <div className="progress-msg">{job.message}</div>
              {job.status === 'failed' && job.error && (
                <div className="error-box" style={{ marginTop: 10 }}>{job.error}</div>
              )}
            </div>
          )}
        </aside>

        <main className="stage-panel">
          {!job || job.status !== 'completed' || !job.metadata ? (
            <div className="empty-stage">
              <div>
                <div className="rack-section-label" style={{ marginBottom: 6 }}>
                  <span>SIGNAL PIPELINE READY</span>
                </div>
                <h2>Ubah Rekaman Audio Menjadi Notasi Gitar Siap Main</h2>
                <p>
                  Pilih file MP3 atau WAV di panel kontrol sebelah kiri. Sistem akan memisahkan
                  instrumen gitar, melacak birama, mentranskripsi nada polifonik, mengoptimalkan
                  posisi fret, lalu merender partitur, chord, dan piano roll interaktif.
                </p>
              </div>

              <div className="signal-chain">
                <div className="signal-node">
                  <span className="signal-step">01 · ISOLATE</span>
                  <span className="signal-name">Demucs v4 + DSP</span>
                  <span className="signal-detail">
                    Ekstraksi stem gitar + filter 72Hz &amp; HPSS.
                  </span>
                </div>
                <div className="signal-node">
                  <span className="signal-step">02 · CLOCK</span>
                  <span className="signal-name">Beat This! Tracker</span>
                  <span className="signal-detail">
                    Deteksi BPM &amp; garis birama akurat tanpa drift.
                  </span>
                </div>
                <div className="signal-node">
                  <span className="signal-step">03 · TRANSCRIBE</span>
                  <span className="signal-name">YourMT3+ Transformer</span>
                  <span className="signal-detail">
                    Konversi polifoni ke MIDI dengan VRAM/RAM offload.
                  </span>
                </div>
                <div className="signal-node">
                  <span className="signal-step">04 · FRETBOARD</span>
                  <span className="signal-name">Viterbi + Chords</span>
                  <span className="signal-detail">
                    Optimasi senar-fret ergonomis &amp; chord relatif capo.
                  </span>
                </div>
                <div className="signal-node">
                  <span className="signal-step">05 · RENDER</span>
                  <span className="signal-name">Score · Tab · Piano Roll</span>
                  <span className="signal-detail">
                    Ekspor .gp5, .musicxml, .mid, dan playback interaktif.
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <>
              <div className="telemetry-bar">
                <div className="telemetry-cell">
                  <span className="t-label">Tempo / Meter</span>
                  <span className="t-val">
                    {job.metadata.bpm} BPM · {job.metadata.time_signature}
                  </span>
                </div>
                <div className="telemetry-cell">
                  <span className="t-label">Key</span>
                  <span className="t-val">{job.metadata.key_signature}</span>
                </div>
                <div className="telemetry-cell">
                  <span className="t-label">Tuning &amp; Capo</span>
                  <span className="t-val">
                    {job.metadata.tuning.split(' ')[0]} · Capo {job.metadata.capo}
                  </span>
                </div>
                <div className="telemetry-cell">
                  <span className="t-label">Output Density</span>
                  <span className="t-val">
                    {job.metadata.stats.quantized_notes} not · {job.metadata.stats.measures} bar
                  </span>
                </div>
                {typeof job.metadata.stats.chords_preview === 'string' &&
                  job.metadata.stats.chords_preview.length > 0 && (
                    <div className="telemetry-cell">
                      <span className="t-label">
                        Chords{job.metadata.capo > 0 ? ` (Capo ${job.metadata.capo})` : ''} ·{' '}
                        {job.metadata.stats.chord_changes}x
                      </span>
                      <span className="t-val accent" style={{ fontSize: '0.82rem' }}>
                        {job.metadata.stats.chords_preview}
                      </span>
                    </div>
                  )}
              </div>

              <div className="stage-toolbar">
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                  <div className="segmented">
                    <button
                      type="button"
                      className={`seg-btn ${activeTab === 'interactive' ? 'active' : ''}`}
                      onClick={() => setActiveTab('interactive')}
                    >
                      <FileMusic size={14} />
                      Partitur &amp; Tab
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${activeTab === 'pianoroll' ? 'active' : ''}`}
                      onClick={() => setActiveTab('pianoroll')}
                    >
                      <Piano size={14} />
                      Piano Roll
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${activeTab === 'ascii' ? 'active' : ''}`}
                      onClick={() => setActiveTab('ascii')}
                    >
                      <FileCode2 size={14} />
                      ASCII Tab
                    </button>
                  </div>

                  {activeTab === 'interactive' && (
                    <select
                      aria-label="Sumber file alphaTab"
                      className="select-inline"
                      value={scoreSource}
                      onChange={(e) => setScoreSource(e.target.value as 'gp5' | 'musicxml')}
                    >
                      <option value="gp5">Source: .gp5</option>
                      <option value="musicxml">Source: .musicxml</option>
                    </select>
                  )}
                </div>

                <div className="toolbar-group">
                  <a className="btn btn-sm" href={`/api/jobs/${job.job_id}/files/gp5`} download>
                    <Download size={13} /> .gp5
                  </a>
                  <a className="btn btn-sm" href={`/api/jobs/${job.job_id}/files/musicxml`} download>
                    <Download size={13} /> .musicxml
                  </a>
                  <a className="btn btn-sm" href={`/api/jobs/${job.job_id}/files/midi`} download>
                    <Download size={13} /> .mid
                  </a>
                  <a className="btn btn-sm" href={`/api/jobs/${job.job_id}/files/txt`} download>
                    <Download size={13} /> .txt
                  </a>
                  <a className="btn btn-sm" href={`/api/jobs/${job.job_id}/files/guitar_wav`} download>
                    <Download size={13} /> Stem .wav
                  </a>
                </div>
              </div>

              <div className="stem-monitor">
                <Disc3 size={16} color="var(--accent)" />
                <span className="stem-label">Isolated Guitar Stem</span>
                <audio
                  controls
                  src={`/api/jobs/${job.job_id}/files/guitar_wav`}
                  style={{ height: 30, flex: 1, minWidth: 220 }}
                />
              </div>

              <div>
                {activeTab === 'interactive' ? (
                  <AlphaTabViewer fileUrl={`/api/jobs/${job.job_id}/files/${scoreSource}`} />
                ) : activeTab === 'pianoroll' ? (
                  <PianoRollViewer key={job.job_id} fileUrl={`/api/jobs/${job.job_id}/files/pianoroll`} />
                ) : (
                  <pre className="ascii-pre">{job.ascii_tab || 'ASCII tab kosong.'}</pre>
                )}
              </div>
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
