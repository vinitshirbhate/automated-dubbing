import time
from io import StringIO

from rich.console import Console

from dubbing.cli import main, parser
from dubbing.core.reporting import Report
from dubbing.ui.progress import LiveProgress
from dubbing.ui.prompts import guide

URL = "https://youtu.be/9kvItuiSh2I"


def test_guided_input_retries_invalid_values(monkeypatch):
    args = parser().parse_args([])
    answers = iter(["bad URL", URL, "bad.txt", "my-dub.mp4", "fast"])
    monkeypatch.setattr("dubbing.ui.prompts.Prompt.ask", lambda *a, **kw: next(answers))
    monkeypatch.setattr("dubbing.ui.prompts.Confirm.ask", lambda *a, **kw: True)
    monkeypatch.setattr("dubbing.ui.prompts.local", lambda _: ExistingJob())

    class ExistingJob:
        def is_file(self):
            return True

    def validate_path(value, overwrite):
        if not value.endswith(".mp4"):
            raise ValueError("Choose a video filename.")
        return value

    out = StringIO()
    guide(args, Console(file=out), validate_path)
    assert args.url == URL and args.output == "my-dub.mp4"
    assert args.fast and args.resume
    assert "Provide a single YouTube video URL" in out.getvalue()
    assert "Choose a video filename." in out.getvalue()


def test_progress_shows_real_counts_and_failed_stage(monkeypatch):
    monkeypatch.setattr("dubbing.core.reporting.gpu", list)
    out = StringIO()
    display = LiveProgress(Console(file=out, force_terminal=True, width=100))
    report = Report(time.monotonic(), False, display=display)
    with display:
        with report.stage("Download"):
            report.log("Download", "Video 25%", completed=25, total=100)
            task = display.view.tasks[0]
            assert task.completed == 25 and task.total == 100
            assert task.fields["detail"] == "Video 25%"
        try:
            with report.stage("Export"):
                raise ValueError("Bad stream")
        except ValueError:
            pass
    assert not display.active
    assert [task.fields["state"] for task in display.view.tasks] == ["Done", "Failed"]
    assert "Failed Export" in out.getvalue()


def test_plain_cli_keeps_direct_defaults(monkeypatch):
    monkeypatch.setattr("dubbing.cli.configure", lambda: None)
    monkeypatch.setattr("dubbing.cli.shutil.which", lambda _: True)
    monkeypatch.setattr("dubbing.cli.output_path", lambda name, _: name)
    calls = []
    monkeypatch.setattr(
        "dubbing.pipeline.run",
        lambda args, key, start, *, display: calls.append((args, key, display)),
    )
    assert main([URL, "--plain"]) == 0
    args, key, display = calls[0]
    assert args.output == "dub.mp4" and not args.fast
    assert key == "9kvItuiSh2I" and display is None
