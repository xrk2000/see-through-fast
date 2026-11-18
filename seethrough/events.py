"""Events shared by the inference engine and its adapters (standard library only)."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class InferenceEvent:
    kind: str
    payload: Any = None

    def as_legacy_tuple(self):
        return self.kind, self.payload


@dataclass(frozen=True)
class ProgressEvent:
    stage: str
    substage: str
    current: int
    total: int
