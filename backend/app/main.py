"""FastAPI backend for MP3 to Guitar Tab & Sheet Music transcription."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
import shutil
import threading
import uuid
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.pipeline.orchestrator import TranscriptionOptions, run_transcription_pipeline
from app.pipeline.tunings import TUNINGS


JOBS_ROOT = Path(__file__).resolve().parent.parent / "jobs_data"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

executor = ThreadPoolExecutor(max_workers=1)
jobs_lock = threading.Lock()


@dataclass
class JobState:
    job_id: str
    status: str = "queued"  # queued | processing | completed | failed
    stage: str = "queued"
    progress: int = 0
    message: str = "Menunggu antrean..."
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    ascii_tab: str | None = None
    files: dict[str, str] = field(default_factory=dict)


jobs: dict[str, JobState] = {}

app = FastAPI(title="Guitar Tab & Partitur Transcriber API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _update_job(job_id: str, **kwargs: Any) -> None:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        for key, value in kwargs.items():
            setattr(job, key, value)


def _run_job(job_id: str, input_path: Path, work_dir: Path, options: TranscriptionOptions) -> None:
    _update_job(job_id, status="processing", stage="preprocessing", progress=5, message="Memulai proses...")

    def on_progress(stage: str, percent: int, message: str) -> None:
        _update_job(job_id, stage=stage, progress=percent, message=message)

    try:
        artifacts = run_transcription_pipeline(
            input_audio_path=input_path,
            work_dir=work_dir,
            options=options,
            on_progress=on_progress,
        )
        _update_job(
            job_id,
            status="completed",
            stage="completed",
            progress=100,
            message="Transkripsi selesai!",
            ascii_tab=artifacts.ascii_tab,
            metadata={
                "title": artifacts.score.title,
                "tuning": artifacts.score.tuning_name,
                "capo": artifacts.score.capo,
                "bpm": artifacts.score.bpm,
                "time_signature": f"{artifacts.score.time_signature[0]}/{artifacts.score.time_signature[1]}",
                "key_signature": artifacts.score.key_signature,
                "stats": artifacts.score.stats,
            },
            files={
                "gp5": str(artifacts.gp5_path),
                "musicxml": str(artifacts.musicxml_path),
                "midi": str(artifacts.midi_path),
                "txt": str(artifacts.ascii_path),
                "pianoroll": str(artifacts.pianoroll_path),
                "guitar_wav": str(artifacts.guitar_wav_path),
                "original": str(input_path),
            },
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            stage="failed",
            message=f"Gagal memproses audio: {exc}",
            error=str(exc),
        )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "tunings": [
            {"id": t.id, "label": t.label}
            for t in TUNINGS.values()
        ],
    }


@app.post("/api/transcribe")
async def create_transcription_job(
    file: UploadFile = File(...),
    title: str = Form(""),
    tuning_id: str = Form("standard"),
    capo: int = Form(0),
    solo_guitar: bool = Form(False),
    subdivision: int = Form(4),
    dsp_preprocess: bool = Form(True),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nama file audio kosong.")

    ext = Path(file.filename).suffix.lower() or ".mp3"
    if ext not in {".mp3", ".wav", ".flac", ".ogg", ".m4a"}:
        raise HTTPException(
            status_code=400,
            detail="Format file tidak didukung. Gunakan MP3, WAV, FLAC, OGG, atau M4A.",
        )

    job_id = uuid.uuid4().hex[:12]
    work_dir = JOBS_ROOT / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    input_path = work_dir / f"input{ext}"

    with input_path.open("wb") as out_f:
        shutil.copyfileobj(file.file, out_f)

    clean_title = title.strip() or Path(file.filename).stem
    options = TranscriptionOptions(
        title=clean_title,
        tuning_id=tuning_id if tuning_id in TUNINGS else "standard",
        capo=max(0, min(12, capo)),
        solo_guitar=solo_guitar,
        subdivision=subdivision if subdivision in (1, 2, 3, 4) else 4,
        dsp_preprocess=dsp_preprocess,
    )

    with jobs_lock:
        jobs[job_id] = JobState(job_id=job_id)

    executor.submit(_run_job, job_id, input_path, work_dir, options)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
        payload = asdict(job)
        payload["available_files"] = list(job.files.keys())
        payload.pop("files", None)
        return payload


@app.get("/api/jobs/{job_id}/files/{file_key}")
def download_job_file(job_id: str, file_key: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
        path_str = job.files.get(file_key)

    if not path_str:
        raise HTTPException(status_code=404, detail=f"File '{file_key}' tidak tersedia.")

    file_path = Path(path_str)
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File tidak ditemukan di disk.")

    media_types = {
        "gp5": "application/octet-stream",
        "musicxml": "application/vnd.recordare.musicxml+xml",
        "midi": "audio/midi",
        "txt": "text/plain; charset=utf-8",
        "pianoroll": "application/json; charset=utf-8",
        "guitar_wav": "audio/wav",
        "original": "application/octet-stream",
    }
    ext_map = {
        "gp5": ".gp5",
        "musicxml": ".musicxml",
        "midi": ".mid",
        "txt": ".txt",
        "pianoroll": "_pianoroll.json",
        "guitar_wav": "_guitar.wav",
        "original": file_path.suffix,
    }
    safe_name = (job.metadata.get("title") or "guitar_tab").replace(" ", "_")
    filename = f"{safe_name}{ext_map.get(file_key, '')}"
    return FileResponse(
        path=str(file_path),
        media_type=media_types.get(file_key, "application/octet-stream"),
        filename=filename,
    )
