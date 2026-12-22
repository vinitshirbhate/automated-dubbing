"""Project-local paths, atomic writes and content-addressed checkpoints."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]


def local(path, root=ROOT):
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"Path must stay inside {root}")
    return result


def fingerprint(*parts):
    data = json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic(path, *, replace=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.stem}.{uuid4().hex}{path.suffix}")
    try:
        yield temp
        if replace:
            temp.replace(path)
        else:
            os.link(temp, path)  # fail atomically if another job published first
    finally:
        temp.unlink(missing_ok=True)


def read(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    with atomic(path) as temp:
        temp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def jsonl(path, records):
    with atomic(path) as temp, temp.open("w", encoding="utf-8") as stream:
        for row in records:
            print(json.dumps(row, ensure_ascii=False), file=stream)


@contextmanager
def job_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Job already running. Wait for it to finish.") from exc
        yield


class Cache:
    def __init__(self, folder, resume, settings):
        self.folder = folder
        self.resume = resume
        self.path = folder / "manifest.json"
        self.entries = read(self.path, {}).get("artifacts", {}) if resume else {}
        self.settings = settings
        self.hits = 0
        self.flush()

    def flush(self):
        save(self.path, {"settings": self.settings, "artifacts": self.entries})

    def valid(self, name, key):
        entry = self.entries.get(name)
        path = local(name, self.folder)
        if (
            self.resume
            and entry
            and entry["input"] == key
            and path.is_file()
            and checksum(path) == entry["sha256"]
        ):
            self.hits += 1
            return True
        return False

    def commit(self, name, key, *, flush=True):
        self.entries[name] = {
            "input": key,
            "sha256": checksum(local(name, self.folder)),
            "state": "complete",
        }
        if flush:
            self.flush()
