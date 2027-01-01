"""Online log template parser built on Drain3 with fault-preserving masking rules (v3).

Drop-in upgrade for ``ml/src/parser.py``.
Key change vs v1:
- Preserves HTTP status codes (e.g. ``status: 200`` -> ``status: HTTP_200``,
  ``status: 401`` -> ``status: HTTP_401``, ``status: 500`` -> ``status: HTTP_500``)
  *before* Drain3 applies generic ``<NUM>`` masking, so Stage 1 stops flagging healthy
  HTTP 200 access logs as anomalies and Stage 2 can still detect 401/403 auth failures.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

_TOKEN_CLEAN_RE = re.compile(r"[^A-Za-z0-9_<>/.-]+")
# Protect HTTP status codes before <NUM> masking strips them.
_HTTP_STATUS_RE = re.compile(r"\b(status[\"']?\s*[:=]\s*)([1-5]\d{2})\b", re.I)


@dataclass(frozen=True)
class ParsedTemplate:
    """Normalized Drain3 parse output for a single log message."""

    template_id: int
    template: str
    template_hash: str
    raw_message: str
    parameters: tuple[str, ...]


def protect_fault_tokens(text: str) -> str:
    """Tag high-signal discrete codes (like HTTP status codes) before numeric masking."""
    return _HTTP_STATUS_RE.sub(lambda m: f"{m.group(1)}HTTP_{m.group(2)}", text)


def _build_default_config(depth: int = 4, sim_th: float = 0.4) -> TemplateMinerConfig:
    config = TemplateMinerConfig()
    config.drain_depth = depth
    config.drain_sim_th = sim_th
    config.drain_max_children = 100
    config.drain_max_clusters = 1024
    config.masking_instructions = [
        # ISO-8601 and syslog-style timestamps.
        MaskingInstruction(
            r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b",
            "TS",
        ),
        MaskingInstruction(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b", "TS"),
        # UUIDs.
        MaskingInstruction(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
            "UUID",
        ),
        # IPv4 (with optional port) and IPv6 addresses.
        MaskingInstruction(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b", "IP"),
        MaskingInstruction(r"\b(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}\b", "IP"),
        # Hex literals and long hex identifiers.
        MaskingInstruction(r"\b0x[0-9a-fA-F]+\b", "HEX"),
        MaskingInstruction(r"\b[0-9a-fA-F]{8,}\b", "HEX"),
        # Standalone numeric IDs (HTTP_xxx codes are already alphabetic-prefixed so they survive).
        MaskingInstruction(r"\b\d+\b", "NUM"),
    ]
    return config


def hash_template(template: str) -> str:
    """Return a deterministic SHA-256 hex hash for a normalized log template."""
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def tokenize_template(template: str) -> list[str]:
    """Extract informative tokens from a template string for XAI reporting."""
    tokens: list[str] = []
    for raw in template.split():
        cleaned = _TOKEN_CLEAN_RE.sub("", raw).strip(".,;:()[]{}")
        if cleaned and not cleaned.startswith("<"):
            tokens.append(cleaned)
    return tokens


class LogTemplateParser:
    """Stateful online Drain3 log parser with template hashing and HTTP status preservation."""

    def __init__(self, depth: int = 4, sim_th: float = 0.4, preserve_http_status: bool = True) -> None:
        self._preserve_http_status = preserve_http_status
        self._config = _build_default_config(depth=depth, sim_th=sim_th)
        self._miner = TemplateMiner(config=self._config)

    def parse(self, message: str) -> ParsedTemplate:
        """Parse a raw log message into a normalized template and stable hash."""
        text = (message or "").strip()
        if not text:
            empty_template = "<EMPTY>"
            return ParsedTemplate(
                template_id=0,
                template=empty_template,
                template_hash=hash_template(empty_template),
                raw_message=message,
                parameters=(),
            )

        prepped = protect_fault_tokens(text) if self._preserve_http_status else text
        result: dict[str, Any] = self._miner.add_log_message(prepped)
        template = str(result.get("template_mined") or prepped)
        template_id = int(result.get("cluster_id") or 0)
        params_raw = result.get("parameter_list") or []
        parameters = tuple(str(p) for p in params_raw)
        return ParsedTemplate(
            template_id=template_id,
            template=template,
            template_hash=hash_template(template),
            raw_message=message,
            parameters=parameters,
        )

    @property
    def cluster_count(self) -> int:
        """Number of unique Drain3 clusters learned so far."""
        return len(self._miner.drain.clusters)