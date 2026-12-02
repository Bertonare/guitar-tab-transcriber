import { useEffect, useRef, useState } from 'react';
import * as alphaTab from '@coderline/alphatab';
import { Pause, Play, Square, Volume2, ZoomIn, ZoomOut } from 'lucide-react';

interface AlphaTabViewerProps {
  fileUrl: string;
}

type StaveView = 'score_tab' | 'tab' | 'score';

export function AlphaTabViewer({ fileUrl }: AlphaTabViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const scrollWrapRef = useRef<HTMLDivElement | null>(null);
  const apiRef = useRef<alphaTab.AlphaTabApi | null>(null);

  const [isReady, setIsReady] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [staveView, setStaveView] = useState<StaveView>('score_tab');
  const [speed, setSpeed] = useState<number>(1.0);
  const [metronome, setMetronome] = useState<boolean>(false);
  const [zoom, setZoom] = useState<number>(1.0);
  const zoomRef = useRef<number>(1.0);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    const scrollEl = scrollWrapRef.current;
    if (!el || !scrollEl) return;

    setIsReady(false);
    setIsPlaying(false);
    setLoadError(null);

    const settings = new alphaTab.Settings();
    settings.core.file = fileUrl;
    settings.core.fontDirectory = '/font/';
    settings.display.layoutMode = alphaTab.LayoutMode.Page;
    settings.display.staveProfile = alphaTab.StaveProfile.ScoreTab;
    settings.display.scale = zoomRef.current;
    settings.player.enablePlayer = true;
    settings.player.enableCursor = true;
    settings.player.soundFont = '/soundfont/sonivox.sf2';
    settings.player.scrollElement = scrollEl;

    const api = new alphaTab.AlphaTabApi(el, settings);
    apiRef.current = api;

    api.scoreLoaded.on(() => {
      setIsReady(true);
      setLoadError(null);
    });

    api.playerStateChanged.on((args) => {
      setIsPlaying(args.state === alphaTab.synth.PlayerState.Playing);
    });

    api.error.on((err) => {
      setLoadError(err.message || 'Gagal merender partitur dengan alphaTab.');
    });

    return () => {
      api.destroy();
      apiRef.current = null;
    };
  }, [fileUrl]);

  const handleStaveChange = (next: StaveView) => {
    setStaveView(next);
    const api = apiRef.current;
    if (!api) return;
    if (next === 'score_tab') {
      api.settings.display.staveProfile = alphaTab.StaveProfile.ScoreTab;
    } else if (next === 'tab') {
      api.settings.display.staveProfile = alphaTab.StaveProfile.Tab;
    } else {
      api.settings.display.staveProfile = alphaTab.StaveProfile.Score;
    }
    api.updateSettings();
    api.render();
  };

  const handleSpeedChange = (nextSpeed: number) => {
    setSpeed(nextSpeed);
    if (apiRef.current) {
      apiRef.current.playbackSpeed = nextSpeed;
    }
  };

  const handleMetronomeToggle = () => {
    const next = !metronome;
    setMetronome(next);
    if (apiRef.current) {
      apiRef.current.metronomeVolume = next ? 1 : 0;
    }
  };

  const handleZoomChange = (delta: number) => {
    const next = Math.max(0.6, Math.min(1.5, Number((zoom + delta).toFixed(2))));
    zoomRef.current = next;
    setZoom(next);
    if (apiRef.current) {
      apiRef.current.settings.display.scale = next;
      apiRef.current.updateSettings();
      apiRef.current.render();
    }
  };

  return (
    <div>
      <div className="toolbar">
        <div className="toolbar-group">
          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={!isReady}
            onClick={() => apiRef.current?.playPause()}
          >
            {isPlaying ? <Pause size={15} /> : <Play size={15} />}
            {isPlaying ? 'Jeda' : 'Putar Tab'}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            disabled={!isReady}
            onClick={() => apiRef.current?.stop()}
          >
            <Square size={14} />
            Stop
          </button>
          <button
            type="button"
            className={`btn btn-sm ${metronome ? 'btn-active' : ''}`}
            disabled={!isReady}
            onClick={handleMetronomeToggle}
          >
            <Volume2 size={14} />
            Metronom
          </button>

          <select
            aria-label="Kecepatan playback"
            className="select-inline"
            value={speed}
            onChange={(e) => handleSpeedChange(Number(e.target.value))}
          >
            <option value={0.5}>0.5x</option>
            <option value={0.75}>0.75x</option>
            <option value={1.0}>1.0x</option>
            <option value={1.25}>1.25x</option>
          </select>
        </div>

        <div className="toolbar-group">
          <button
            type="button"
            className={`btn btn-sm ${staveView === 'score_tab' ? 'btn-active' : ''}`}
            onClick={() => handleStaveChange('score_tab')}
          >
            Partitur + Tab
          </button>
          <button
            type="button"
            className={`btn btn-sm ${staveView === 'tab' ? 'btn-active' : ''}`}
            onClick={() => handleStaveChange('tab')}
          >
            Tab Saja
          </button>
          <button
            type="button"
            className={`btn btn-sm ${staveView === 'score' ? 'btn-active' : ''}`}
            onClick={() => handleStaveChange('score')}
          >
            Partitur Saja
          </button>

          <button
            type="button"
            className="btn btn-sm"
            title="Perkecil"
            onClick={() => handleZoomChange(-0.1)}
          >
            <ZoomOut size={14} />
          </button>
          <span
            style={{
              fontFamily: 'var(--font-mono)',
              fontSize: '0.76rem',
              color: 'var(--muted)',
              minWidth: 38,
              textAlign: 'center',
            }}
          >
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            className="btn btn-sm"
            title="Perbesar"
            onClick={() => handleZoomChange(0.1)}
          >
            <ZoomIn size={14} />
          </button>
        </div>
      </div>

      {loadError && <div className="error-box" style={{ marginBottom: 12 }}>{loadError}</div>}

      <div ref={scrollWrapRef} className="score-paper">
        <div ref={containerRef} />
      </div>
    </div>
  );
}
