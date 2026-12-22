import json
import time

import pytest

from dubbing.core.reporting import Report, redact
from dubbing.translation.gemini import Gemini


def test_multilingual_repair(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    report = Report(time.monotonic(), False)
    client = Gemini("gemini-flash", report)
    rows = [
        {"id": "de", "text": "Nicht zwölf.", "window_ms": 1200},
        {"id": "hi", "text": "बारह नहीं।", "window_ms": 1100},
        {"id": "fr", "text": "Pas douze.", "window_ms": 1300},
    ]
    sent = []

    def request(payload):
        raw = payload["contents"][0]["parts"][0]["text"]
        assert "test-key" not in raw
        targets = json.loads(raw)["targets"]
        sent.append([t["id"] for t in targets])
        result = [
            {"id": t["id"], "english_text": "Not twelve."} for t in reversed(targets)
        ]
        if len(sent) == 1:
            result.append(result[1])
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(result)}]}}]}

    monkeypatch.setattr(client, "request", request)
    try:
        assert client.generate(rows, [], []) == dict.fromkeys(
            ["hi", "fr", "de"], "Not twelve."
        )
        assert sent == [["de", "hi", "fr"], ["hi"]]
        assert "test-key" not in redact("test-key")
    finally:
        report.stop.set()


def test_invalid_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")

    class Denied:
        is_success = False
        status_code = 403

    monkeypatch.setattr(
        "dubbing.translation.gemini.httpx.get", lambda *a, **k: Denied()
    )
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        Gemini("gemini-flash", None).request()
