"""Queue dubbing work and expose the existing stage and progress events."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator

from dubbing.cli import parser, validate
from dubbing.core.reporting import redact
from dubbing.core.storage import local
from dubbing.media.ingest import video_id

Device = Literal["auto", "cpu", "cuda"]


class DubRequest(BaseModel):
    url: str = Field(max_length=2048)
    model: Literal["small", "medium", "large-v3"] = "medium"
    device: Device = "auto"
    tts_device: Device = "auto"
    fast: bool = True
    resume: bool = False

    @field_validator("url")
    @classmethod
    def youtube_url(cls, url: str) -> str:
        url = url.strip()
        video_id(url)
        return url


class JobStatus(BaseModel):
    id: UUID
    status: Literal["queued", "running", "complete", "failed"] = "queued"
    stage: str | None = None
    detail: str | None = None
    completed: int | None = None
    total: int | None = None
    error: str | None = None
    output_url: str | None = None


@dataclass
class JobRecord:
    state: JobStatus
    output: Path | None = None


class QueueFull(Exception):
    pass


class JobQueue:
    def __init__(self, limit=8):
        self.limit = limit
        self.records = {}
        self.lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dub")

    def close(self):
        self.worker.shutdown(cancel_futures=True)

    def submit(self, payload):
        with self.lock:
            active = sum(
                job.state.status in {"queued", "running"}
                for job in self.records.values()
            )
            if active >= self.limit:
                raise QueueFull("The dubbing queue is full. Try again later.")
            state = JobStatus(id=uuid4())
            self.records[state.id] = JobRecord(state)
            self.worker.submit(self.run, state.id, payload)
            return state

    def get(self, job_id):
        with self.lock:
            record = self.records.get(job_id)
            if record is not None:
                return record.state, record.output

    def update(self, job_id, *, output=None, **values):
        with self.lock:
            record = self.records[job_id]
            record.state = record.state.model_copy(update=values)
            if output is not None:
                record.output = output

    def run(self, job_id, payload):
        self.update(job_id, status="running")
        try:
            from dubbing.pipeline import run

            start = time.monotonic()
            key = video_id(payload.url)
            args = parser().parse_args(
                [
                    payload.url,
                    "--output",
                    str(local(f".api-output/{job_id}/{key}-dub.mp4")),
                    "--model",
                    payload.model,
                    "--device",
                    payload.device,
                    "--tts-device",
                    payload.tts_device,
                ]
            )
            args.fast = payload.fast
            args.resume = payload.resume
            validate(args)
            output = run(args, key, start, display=JobProgress(self, job_id))
        except Exception as error:  # noqa: BLE001 - report failures across the worker boundary
            self.update(job_id, status="failed", error=redact(error))
        else:
            self.update(
                job_id,
                status="complete",
                detail=None,
                completed=None,
                total=None,
                output=output,
                output_url=f"/jobs/{job_id}/output",
            )


class JobProgress:
    def __init__(self, queue, job_id):
        self.publish = lambda **values: queue.update(job_id, **values)
        self.stages = []

    def begin(self, name):
        self.stages.append(name)
        self.publish(stage=name, detail=None, completed=None, total=None)
        return name

    def update(self, detail, *, completed=None, total=None):
        self.publish(detail=detail, completed=completed, total=total)

    def end(self, task, state):
        self.stages.pop()
        if state == "Done" and self.stages:
            self.publish(stage=self.stages[-1], detail=None, completed=None, total=None)
