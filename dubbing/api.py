"""Local FastAPI entry point for submitting and retrieving dubbing jobs."""

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from dubbing.api_jobs import DubRequest, JobQueue, JobStatus, QueueFull
from dubbing.cli import configure


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure()
    queue = JobQueue()
    app.state.jobs = queue
    try:
        yield
    finally:
        queue.close()


app = FastAPI(title="Video dubbing", lifespan=lifespan)


@app.post("/jobs", status_code=202)
def submit(payload: DubRequest, request: Request) -> JobStatus:
    try:
        return request.app.state.jobs.submit(payload)
    except QueueFull as error:
        raise HTTPException(status_code=429, detail=str(error)) from error


def job(request: Request, job_id: UUID) -> tuple[JobStatus, Path | None]:
    result = request.app.state.jobs.get(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Unknown job ID.")
    return result


@app.get("/jobs/{job_id}")
def status(job_id: UUID, request: Request) -> JobStatus:
    state, _ = job(request, job_id)
    return state


@app.get("/jobs/{job_id}/output", response_class=FileResponse)
def download(job_id: UUID, request: Request):
    state, output = job(request, job_id)
    if state.status != "complete" or output is None:
        raise HTTPException(status_code=409, detail="The job has no completed output.")
    if not output.is_file():
        raise HTTPException(status_code=404, detail="The output file is missing.")
    media_type = "video/mp4" if output.suffix == ".mp4" else "video/x-matroska"
    return FileResponse(output, filename=output.name, media_type=media_type)
