"""HTTP API. One background thread does the slow work so requests stay fast."""
import os
import shutil
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from detect import Detector                      # noqa: E402
from video import BadInput, probe, process       # noqa: E402

VERSION = "1.0.0"
MAX_BYTES = 200 * 1024 * 1024
JOBS_DIR = Path(os.environ.get("JOBS_DIR", tempfile.gettempdir())) / "keep-the-id-jobs"

app = FastAPI(title="Keep the ID", version=VERSION)
detector = Detector()
# ponytail: one worker and jobs held in memory. A restart forgets them; use a
# real queue and a database when more than one machine or user needs this.
worker = ThreadPoolExecutor(max_workers=1)
jobs = {}


def run(job_id, src):
    job = jobs[job_id]
    job["status"] = "processing"
    try:
        job["tracks"] = process(src, src.parent, detector,
                                lambda f: job.update(progress=round(f, 3)))
        job.update(status="done", progress=1.0, video_url=f"/track/{job_id}/video")
    except BadInput as e:
        job.update(status="error", error=str(e))
    except Exception as e:                       # never leave a job "processing"
        print(f"job {job_id} failed: {e!r}", file=sys.stderr, flush=True)
        job.update(status="error", error="Processing failed. The server log has the details.")
    finally:
        src.unlink(missing_ok=True)


@app.get("/health")
def health():
    return {"version": VERSION, "ready": True,
            "waiting_jobs": sum(j["status"] == "queued" for j in list(jobs.values()))}


@app.post("/track", status_code=202)
def submit(file: UploadFile = File(...)):
    job_id = uuid.uuid4().hex
    folder = JOBS_DIR / job_id
    folder.mkdir(parents=True)
    src = folder / "upload"                      # the client's file name is never used
    try:
        with src.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        size = src.stat().st_size
        if size == 0:
            raise BadInput("The file is empty.")
        if size > MAX_BYTES:
            raise BadInput("The file is larger than 200 MB.")
        probe(src)                               # reject obvious problems right away
    except BadInput as e:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, str(e))
    jobs[job_id] = {"job_id": job_id, "status": "queued", "progress": 0.0}
    worker.submit(run, job_id, src)
    return {"job_id": job_id}


@app.get("/track/{job_id}")
def status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "No job with this ID. Jobs are forgotten when the service restarts.")
    return jobs[job_id]


@app.get("/track/{job_id}/video")
def video(job_id: str):
    if jobs.get(job_id, {}).get("status") != "done":
        raise HTTPException(404, "No finished video for this job.")
    return FileResponse(JOBS_DIR / job_id / "result.mp4", media_type="video/mp4")
