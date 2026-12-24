import time
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest


@pytest.fixture
def client(monkeypatch, tmp_path):
    testclient = pytest.importorskip("fastapi.testclient")
    from dubbing import api, api_jobs

    monkeypatch.setattr(api, "configure", lambda: None)
    monkeypatch.setattr(api_jobs, "local", lambda path: tmp_path / path)
    monkeypatch.setattr(api_jobs, "validate", lambda args: None)
    with testclient.TestClient(api.app) as client:
        yield client


def wait_status(client, job_id, expected):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        state = client.get(f"/jobs/{job_id}").json()
        if state["status"] == expected:
            return state
        time.sleep(0.01)
    pytest.fail(f"Job did not reach {expected}")


def test_submit_poll_and_download(client, monkeypatch):
    from dubbing import pipeline

    running = Event()
    release = Event()

    def dub(args, key, start, *, display):
        assert args.fast and args.resume and args.model == "medium"
        assert key == "9kvItuiSh2I"
        task = display.begin("Dubbing")
        display.update("1/2 cues", completed=1, total=2)
        running.set()
        assert release.wait(3)
        output = Path(args.output).with_suffix(".mkv")
        output.parent.mkdir(parents=True)
        output.write_bytes(b"verified export")
        display.end(task, "Done")
        return output

    monkeypatch.setattr(pipeline, "run", dub)
    client.app.state.jobs.limit = 1
    response = client.post(
        "/jobs", json={"url": "https://youtu.be/9kvItuiSh2I", "resume": True}
    )
    assert response.status_code == 202
    job_id = response.json()["id"]
    try:
        assert running.wait(3)
        state = client.get(f"/jobs/{job_id}").json()
        assert (state["stage"], state["completed"], state["total"]) == ("Dubbing", 1, 2)
        assert client.get(f"/jobs/{job_id}/output").status_code == 409
        assert (
            client.post(
                "/jobs", json={"url": "https://youtu.be/9kvItuiSh2I"}
            ).status_code
            == 429
        )
    finally:
        release.set()
    state = wait_status(client, job_id, "complete")
    output = client.get(state["output_url"])
    assert output.status_code == 200
    assert output.headers["content-type"] == "video/x-matroska"
    assert output.content == b"verified export"


def test_invalid_url_unknown_job_and_pipeline_failure(client, monkeypatch):
    from dubbing import pipeline

    def fail(*args, **kwargs):
        raise ValueError("Timing review required")

    monkeypatch.setattr(pipeline, "run", fail)
    assert client.post("/jobs", json={"url": "https://example.com"}).status_code == 422
    assert client.get(f"/jobs/{uuid4()}").status_code == 404
    response = client.post("/jobs", json={"url": "https://youtu.be/9kvItuiSh2I"})
    assert response.status_code == 202
    state = wait_status(client, response.json()["id"], "failed")
    assert state["error"] == "Timing review required"
    assert state["output_url"] is None
