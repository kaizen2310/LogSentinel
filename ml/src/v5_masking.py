"""Stateless log masking for LogSentinel v5.1 (exact parity with training notebook).

Zero mutable Drain3 state: identical inputs always produce identical masked strings
across restarts while preserving high-signal fault tokens (HTTP_xxx, ERRNO_x).
"""

from __future__ import annotations

import hashlib
import re

_HTTP_STATUS_RE = re.compile(r'\b(status["\']?\s*[:=]\s*)([1-5]\d{2})\b', re.I)
_ERRNO_RE = re.compile(r'\b(errno\s*[:=]?\s*\d+)\b', re.I)
_TS_RE = re.compile(
    r'\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b'
    r'|\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b'
)
_UUID_RE = re.compile(
    r'\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b'
    r'|\breq-[0-9a-fA-F-]+\b'
)
_BLK_RE = re.compile(r'\bblk_-?\d+\b')
_IP_RE = re.compile(
    r'\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b'
    r'|\b(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}\b'
)
_HEX_RE = re.compile(r'\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{8,}\b')
_SSH_USER_RE = re.compile(r'\b(for\s+(?:invalid\s+user\s+)?|Invalid\s+user\s+)([^\s]+)', re.I)
_SSH_KV_RE = re.compile(r'\b(rhost|ruser|user|uid)=([^\s,;]+)', re.I)
_SSH_BY_HOST_RE = re.compile(
    r'\b(Received disconnect from|Connection closed by|Did not receive identification string from|Disconnected from)\s+(\S+)',
    re.I,
)
_NUM_RE = re.compile(r'\b\d+(?:\.\d+)?\b')


def mask_log(msg: str) -> str:
    """Deterministically mask volatile tokens while keeping fault signals intact."""
    s = (msg or "").strip()
    if not s:
        return "<EMPTY>"
    s = _HTTP_STATUS_RE.sub(lambda m: f"{m.group(1)}HTTP_{m.group(2)}", s)
    s = _ERRNO_RE.sub(lambda m: m.group(1).replace(" ", "_").upper(), s)
    s = _TS_RE.sub("<TS>", s)
    s = _UUID_RE.sub("<UUID>", s)
    s = _BLK_RE.sub("<BLK>", s)
    s = _IP_RE.sub("<IP>", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _SSH_USER_RE.sub(lambda m: f"{m.group(1)}<USER>", s)
    s = _SSH_KV_RE.sub(lambda m: f"{m.group(1)}=<VAL>", s)
    s = _SSH_BY_HOST_RE.sub(lambda m: f"{m.group(1)} <HOST>", s)
    s = _NUM_RE.sub("<NUM>", s)
    return re.sub(r"\s+", " ", s)


def template_hash(masked: str) -> str:
    """Stable SHA-256 hex digest for deduplication and caching."""
    return hashlib.sha256(masked.encode("utf-8")).hexdigest()
