# FRETLAB — Audio to Guitar Tab & Partitur Workstation

Aplikasi web & CLI untuk mengonversi file audio **MP3 / WAV / FLAC / OGG / M4A** menjadi **Guitar Tab** (`.gp5`, ASCII `.txt`), **Partitur / Standard Notation** (`.musicxml`), **MIDI** (`.mid`), dan **Piano Roll interaktif**, lengkap dengan pemutar partitur langsung di browser menggunakan **alphaTab**.

> **Repositori Git Ringan (Tanpa Model AI):** Bobot model AI (`YourMT3+`, `Demucs`, `Beat This!`), `.venv`, `node_modules`, dan cache audio runtime **tidak disimpan di Git**. Seluruh model akan diunduh otomatis ke cache lokal (`~/.cache/`) saat pertama kali dijalankan atau melalui skrip setup. Lihat detail lengkap di [MODELS.md](MODELS.md).

---

## Arsitektur Pipeline

1. **Audio Preprocessing (`imageio-ffmpeg`)**: Dekode & normalisasi input audio ke WAV 44.1 kHz.
2. **Source Separation (`demucs` `htdemucs_6s`)**: Memisahkan stem `guitar.wav` dari drum, bass, vokal, dan instrumen lain (bisa di-bypass untuk rekaman **Gitar Solo**).
3. **Audio DSP Cleanup (`librosa` / `scipy`)**: High-pass filter 72 Hz, normalisasi puncak, serta *Harmonic-Percussive Source Separation* (HPSS) untuk meredam transien pick/bising senar.
4. **Beat & Downbeat Tracking (`beat_this` / fallback `librosa`)**: Mendeteksi tempo (BPM), posisi ketukan, dan sukat birama dari audio penuh.
5. **Audio-to-MIDI (`YourMT3+`)**: Transkripsi polifonik menggunakan model transformer `YPTF.MoE+Multi` dalam subprocess terisolasi (GPU FP16 dengan fallback otomatis ke System RAM/CPU).
6. **CQT Verification, Quantization & Ergonomic Tab (`Viterbi DP`)**:
   - Verifikasi spektral CQT, penekanan overtone/harmonik palsu, *semitone bleed*, dan *sub-octave ghost notes*.
   - Kuantisasi ritme (`1/4`, `1/8`, `1/8 Triplet`, `1/16`) dan deteksi chord relatif terhadap posisi **Capo**.
   - Optimasi posisi senar-fret ergonomis memakai **Viterbi Dynamic Programming** sesuai tuning (*Standard*, *Drop D*, *Half-Step Down*, *DADGAD*, *Open G*).
7. **Exporters & Studio Web UI**:
   - Ekspor `.gp5`, `.musicxml` (2-voice + `<harmony>` + TAB), `.mid`, `.txt` (ASCII Tab), dan `pianoroll.json`.
   - Antarmuka workstation React + TypeScript + `@coderline/alphatab` + Piano Roll (mode Vertikal *Synthesia-style* & Horizontal).

---

## Setup Setelah `git clone`

### Cara Cepat (`setup.sh`)

```bash
git clone <URL_REPO_ANDA>
cd guitar-tab-transcriber

# Setup backend .venv + frontend node_modules saja (model otomatis diunduh saat dipakai):
./setup.sh

# Atau langsung pra-unduh seluruh model AI ke ~/.cache:
./setup.sh --with-models
```

### Cara Manual

#### 1. Backend (Python 3.11)

```bash
cd backend
uv venv --python 3.11 .venv   # atau: python3 -m venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Opsional: pra-unduh model AI ke ~/.cache (tidak masuk ke Git)
.venv/bin/python scripts/download_models.py
```

#### 2. Frontend (Node.js 20+)

```bash
cd frontend
npm install
```

*(Aset font & soundfont alphaTab di `frontend/public/font/` dan `frontend/public/soundfont/` otomatis disalin oleh plugin `@coderline/alphatab-vite` saat `npm run dev` atau `npm run build`.)*

---

## Menjalankan Aplikasi

### 1. Jalankan Backend API (FastAPI — Port 8001)

```bash
cd backend
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

### 2. Jalankan Frontend Web (Vite — Port 5173)

```bash
cd frontend
npm run dev -- --host 0.0.0.0 --port 5173
```

Buka **`http://localhost:5173`** di browser.

### 3. CLI Tool (Tanpa Web UI)

```bash
cd backend
.venv/bin/python -m app.cli /path/ke/lagu.mp3 --tuning standard --capo 0 --subdivision 4

# Untuk rekaman gitar solo (lebih cepat, melewati Demucs):
.venv/bin/python -m app.cli /path/ke/gitar_solo.mp3 --solo-guitar
```

---

## Pengujian & Verifikasi

```bash
# Backend unit & end-to-end API tests
cd backend && .venv/bin/pytest -v

# Frontend lint & build
cd frontend && npm run lint && npm run build
```
