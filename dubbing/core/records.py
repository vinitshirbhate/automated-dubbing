"""Times are integer milliseconds from the first video frame."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Media:
    path: Path
    duration_ms: int
    offset_ms: int
    codec: str


@dataclass(frozen=True)
class Word:
    start_ms: int
    end_ms: int
    text: str
    partition_id: int = 0
    speaker_id: str = "SPEAKER_00"
    review_reason: str = ""


@dataclass(frozen=True)
class Turn:
    start_ms: int
    end_ms: int
    speaker_id: str
    overlap: bool = False


@dataclass
class Line:
    id: str
    start_ms: int
    end_ms: int
    source_text: str
    speaker_id: str
    partition_id: int
    voice: str = ""
    english_text: str = ""
    attempts: int = 0
    status: str = "pending"
    review_reason: str = ""
    wav_path: str = ""
    samples: int = 0
    rate_hz: int = 24000
    tempo: float = 1.0
    window_ms: int = 0
    notes: list[str] = field(default_factory=list)

    def flag(self, reason):
        self.review_reason = "; ".join(filter(None, [self.review_reason, reason]))
        self.status = "review"
