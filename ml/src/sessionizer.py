"""Rolling per-entity sessionizer for sequence anomaly detection.

Keys windows by ``trace_id`` when present, otherwise ``f"{node_id}:{service}"``.
Computes ``delta_t_sec`` strictly within each session so hosts/services never mix.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import torch


@dataclass(frozen=True)
class SessionStep:
    """Single step stored inside an entity's rolling session window."""

    timestamp_epoch: float
    delta_t_sec: float
    template: str
    raw_message: str
    feature_vector: np.ndarray


def session_key_for_event(node_id: str, service: str, trace_id: str | None = None) -> str:
    """Derive the canonical session key for a log event."""
    if trace_id:
        cleaned = trace_id.strip()
        if cleaned:
            return cleaned
    return f"{node_id}:{service}"


def parse_timestamp(ts: str | datetime) -> float:
    """Parse an ISO-8601 timestamp string or datetime into UTC epoch seconds."""
    if isinstance(ts, datetime):
        dt = ts
    else:
        raw = ts.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return float(dt.timestamp())


class SessionWindowManager:
    """Bounded LRU registry of rolling ``deque(maxlen=window_size)`` entity windows."""

    def __init__(
        self,
        window_size: int = 20,
        feature_dim: int = 386,
        max_sessions: int = 10_000,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {feature_dim}")
        if max_sessions < 1:
            raise ValueError(f"max_sessions must be >= 1, got {max_sessions}")

        self.window_size = window_size
        self.feature_dim = feature_dim
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, deque[SessionStep]] = OrderedDict()

    def _get_or_create_window(self, key: str) -> deque[SessionStep]:
        window = self._sessions.get(key)
        if window is None:
            window = deque(maxlen=self.window_size)
            self._sessions[key] = window
        self._sessions.move_to_end(key)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return window

    def compute_delta_t(
        self,
        node_id: str,
        service: str,
        timestamp: str | datetime,
        trace_id: str | None = None,
    ) -> tuple[str, float, float]:
        """Compute ``(session_key, current_epoch, delta_t_sec)`` without mutating state."""
        key = session_key_for_event(node_id, service, trace_id)
        current_epoch = parse_timestamp(timestamp)
        window = self._sessions.get(key)
        if not window:
            return key, current_epoch, 0.0
        prev_epoch = window[-1].timestamp_epoch
        return key, current_epoch, max(0.0, current_epoch - prev_epoch)

    def push(
        self,
        session_key: str,
        timestamp_epoch: float,
        delta_t_sec: float,
        template: str,
        raw_message: str,
        feature_vector: np.ndarray,
    ) -> tuple[torch.Tensor, list[SessionStep]]:
        """Append a step to its session window and return a padded ``(1, W, D)`` tensor."""
        vec = np.asarray(feature_vector, dtype=np.float32)
        if vec.shape != (self.feature_dim,):
            raise ValueError(f"Expected feature vector shape ({self.feature_dim},), got {vec.shape}")

        window = self._get_or_create_window(session_key)
        window.append(
            SessionStep(
                timestamp_epoch=timestamp_epoch,
                delta_t_sec=max(0.0, float(delta_t_sec)),
                template=template,
                raw_message=raw_message,
                feature_vector=vec,
            )
        )

        steps = list(window)
        padded = np.zeros((self.window_size, self.feature_dim), dtype=np.float32)
        start = self.window_size - len(steps)
        for idx, step in enumerate(steps):
            padded[start + idx] = step.feature_vector

        tensor = torch.from_numpy(padded).unsqueeze(0)
        return tensor, steps

    @property
    def active_sessions(self) -> int:
        return len(self._sessions)
