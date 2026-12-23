import os
import platform
import re
import subprocess
import threading
import time
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version

from rich.console import Console

from dubbing.core.storage import read, save

console = Console(highlight=False, markup=False)


def redact(message):
    text = str(message)
    for name in ("GEMINI_API_KEY", "HF_TOKEN"):
        if secret := os.getenv(name):
            text = text.replace(secret, "[redacted]")
    return re.sub(r"https?://\S+\?\S+", "[URL]", text)


def gpu():
    try:
        return (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                    "-i",
                    "0",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=4,
            )
            .strip()
            .split(", ")
        )
    except (OSError, subprocess.SubprocessError):
        return []


class Report:
    def __init__(self, start, resume, *, display=None):
        self.start = start
        self.display = display
        self.times = Counter()
        self.stop = threading.Event()
        self.data = {
            "resume_requested": resume,
            "hardware": platform.platform(),
            "gpu": gpu(),
            "packages": {
                n: version(n)
                for n in ("faster-whisper", "kokoro-onnx", "yt-dlp", "ctranslate2")
            },
            "retries": 0,
            "warnings": [],
            "status": "running",
        }
        if self.data["gpu"]:
            self.peak = int(self.data["gpu"][1])
            threading.Thread(target=self.monitor, daemon=True).start()

    def monitor(self):
        while not self.stop.wait(3):
            if sample := gpu():
                self.peak = max(self.peak, int(sample[1]))

    def log(self, stage, message, *, completed=None, total=None, activity=False):
        detail = redact(message)
        if self.display:
            if activity or total is not None:
                self.display.update(detail, completed=completed, total=total)
                return
            if stage == "Warning" and len(self.data["warnings"]) > 3:
                return
        console.print(f"[{time.monotonic() - self.start:7.1f}s] {stage}  {detail}")

    def warn(self, message):
        self.data["warnings"].append(redact(message))
        self.log("Warning", message)

    @contextmanager
    def stage(self, name):
        self.data["stage"] = name
        if self.display:
            task = self.display.begin(name)
        else:
            self.log(name, "Starting")
        begin = time.monotonic()
        state = "Done"
        try:
            yield
        except KeyboardInterrupt:
            state = "Stopped"
            raise
        except BaseException:
            state = "Failed"
            raise
        finally:
            self.times[name] += time.monotonic() - begin
            if self.display:
                self.display.end(task, state)

    def finish(self, folder):
        self.stop.set()
        elapsed = time.monotonic() - self.start
        self.data.update(
            elapsed_seconds=elapsed,
            stage_seconds=dict(self.times),
            peak_gpu_used_mib=getattr(self, "peak", None),
        )
        if duration := self.data.get("duration_ms"):
            self.data["real_time_factor"] = elapsed * 1000 / duration
        if folder:
            path = folder / "metrics.json"
            save(path, [*read(path, []), self.data])
        summary = f"Elapsed {elapsed:.2f}s"
        if duration:
            summary += f" | RTF {self.data['real_time_factor']:.3f}"
        if self.data["warnings"]:
            summary += (
                f" | {len(self.data['warnings'])} warnings to review in metrics.json"
            )
        self.log(self.data["status"], summary)
