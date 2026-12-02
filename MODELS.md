# Setup Model AI (Tidak Diunggah ke Git)

Proyek **FRETLAB** sengaja **tidak menyertakan bobot model AI, file checkpoint, maupun repositori pihak ketiga** di dalam Git agar ukuran repositori tetap ringan dan bebas dari file biner ratusan MB–GB.

## Perlindungan di `.gitignore`

File [`.gitignore`](.gitignore) memblokir seluruh artefak berat berikut agar tidak pernah ikut ter-commit:

- Ekstensi bobot model: `*.ckpt`, `*.pt`, `*.pth`, `*.safetensors`, `*.bin`, `*.onnx`, `*.h5`, `*.tflite`, `*.pb`, `*.th`
- Direktori cache & model: `.cache/`, `models/`, `checkpoints/`
- Source pihak ketiga & data job runtime: `backend/third_party/`, `backend/jobs_data/`, `backend/output/`, `backend/.venv/`
- Aset build & font yang di-generate otomatis: `frontend/node_modules/`, `frontend/dist/`, `frontend/public/font/`, `frontend/public/soundfont/`

---

## Daftar Model AI & Lokasi Cache Lokal

Saat dijalankan di mesin baru, model diunduh **otomatis ke cache pengguna** (di luar repositori Git):

| Komponen | Model / Repo | Sumber | Lokasi Cache Lokal |
| :--- | :--- | :--- | :--- |
| **Source Separation** | `demucs` (`htdemucs_6s`) | PyTorch / Demucs Hub | `~/.cache/torch/hub/checkpoints/` |
| **Beat & Downbeat** | `beat_this` (`final0`) | CPJKU Beat This Hub | `~/.cache/torch/hub/` |
| **Audio-to-MIDI** | `YourMT3+` (`YPTF.MoE+Multi`) | `mimbres/YourMT3` (HF Space) | `backend/third_party/yourmt3` *(gitignored)* + `~/.cache/huggingface/hub/` (~561 MB `last.ckpt`) |

> **Catatan YourMT3+:** Jika `backend/third_party/yourmt3` belum ada setelah `git clone`, `ensure_yourmt3_source()` di [yourmt3_engine.py](backend/app/pipeline/yourmt3_engine.py) otomatis melakukan shallow clone `https://huggingface.co/spaces/mimbres/YourMT3` dengan `GIT_LFS_SKIP_SMUDGE=1` (hanya mengambil kode Python ~3 MB), lalu mengunduh satu file checkpoint yang dipakai (`last.ckpt`) lewat `huggingface_hub`.

---

## Cara Unduh Model Secara Manual (Opsional / Pra-unduh)

Jika ingin mengunduh semua model sekaligus sebelum menjalankan server:

```bash
cd /path/to/guitar-tab-transcriber/backend
.venv/bin/python scripts/download_models.py
```

Opsi selektif juga tersedia:

```bash
.venv/bin/python scripts/download_models.py --skip-demucs
.venv/bin/python scripts/download_models.py --skip-beat-this
.venv/bin/python scripts/download_models.py --skip-yourmt3
```

---

## Manajemen Memori GPU/RAM Saat Inferensi

- **Demucs (`htdemucs_6s`)**: memakai `--segment 7` di CUDA, dan fallback otomatis ke CPU bila VRAM terbatas.
- **Beat This!**: dijalankan di CUDA lalu dibersihkan dari VRAM sebelum tahap transkripsi.
- **YourMT3+**: dijalankan di subprocess terisolasi dengan `FP16` (`autocast`) di GPU (`bsz=2` -> `bsz=1`), dan fallback otomatis ke **System RAM + CPU** jika terjadi CUDA Out-of-Memory agar aman di GPU 4 GB VRAM.
