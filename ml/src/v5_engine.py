"""LogSentinel v5.1 inference engine (CPU-first, stateless masking, Path A + Path B + Stage 2 + P0 rule guards)."""

from __future__ import annotations

import json
import re
import time
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.v5_masking import mask_log, template_hash

EVENT_DOMAINS: tuple[str, ...] = ("openstack", "bgl", "ssh")
DOMAIN_TO_ID: dict[str, int] = {d: i for i, d in enumerate(EVENT_DOMAINS)}

STAGE2_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "security_auth",
        re.compile(
            r"Failed password|Invalid user|authentication failure|Failed publickey|"
            r"Too many authentication failures|PAM|HTTP_401|HTTP_403|"
            r"unauthorized|forbidden|permission denied|auth_token",
            re.I,
        ),
    ),
    (
        "resource_exhaustion",
        re.compile(
            r"OutOfMemory|OOM|oom-killer|heap space|disk full|No space left|too many open files|"
            r"quota exceeded|MemoryError|insufficient|overcommit|memory limit|exhausted",
            re.I,
        ),
    ),
    (
        "storage_io",
        re.compile(
            r"IOException|I/O error|ERRNO_\d+|disk error|read-only file system|blockMap|"
            r"corrupt|CRC|writeBlock|readBlock|fsimage|disk|volume",
            re.I,
        ),
    ),
    (
        "network_connectivity",
        re.compile(
            r"Connection refused|Connection reset|timed out|timeout|unreachable|CioStream|"
            r"socket|DNS|Broken pipe|HTTP_50[234]|failed to read message|stream|rpc",
            re.I,
        ),
    ),
    (
        "service_crash",
        re.compile(
            r"TLB error|data storage interrupt|segfault|kernel panic|Traceback|fatal|"
            r"crash|killed|HTTP_500|terminated|aborted|shutdown|assert",
            re.I,
        ),
    ),
]

# P0 Stage 1 deterministic rule guards (run alongside sequence buffering)
_OOM_RULE_RE = re.compile(
    r"(OutOfMemoryError|Java heap space|oom-killer|out of memory|Killed process \d+)",
    re.I,
)
_SSH_FAIL_RULE_RE = re.compile(
    r"(Failed password|Invalid user|authentication failure|Failed publickey|Too many authentication failures)",
    re.I,
)
_SRC_IP_RE = re.compile(r"\b(?:from|rhost=)\s*(\d{1,3}(?:\.\d{1,3}){3})\b", re.I)
_HTTP_5XX_RE = re.compile(r'(?:status[:=]\s*|HTTP/\d\.\d"\s+|HTTP_)(5\d\d)\b', re.I)
_HTTP_200_RE = re.compile(r'(?:status[:=]\s*|HTTP/\d\.\d"\s+|HTTP_)200\b', re.I)

_EXC_RE = re.compile(r"Exception|IOException|Error|timeout|failed|corrupt|Redundant", re.I)

RECOMMENDATIONS: dict[str, str] = {
    "security_auth": "Inspect auth logs, check source IPs, and revoke suspicious sessions.",
    "resource_exhaustion": "Check memory/disk/quota usage and scale capacity or restart leaking workers.",
    "storage_io": "Inspect disk health, IOPS latency, mounts, and filesystem error counters.",
    "network_connectivity": "Verify upstream reachability, DNS, sockets, and firewall rules.",
    "service_crash": "Capture stack traces, check recent deploys, and verify restart stability.",
    "novel_unknown": "Review the raw log manually and label it to expand Stage 2 training data.",
}


class DomainCausalGRU(nn.Module):
    """Exact mirror of the v5.1 causal next-event GRU predictor."""

    def __init__(
        self,
        embed_dim: int = 384,
        num_domains: int = 3,
        domain_dim: int = 8,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.domain_emb = nn.Embedding(num_domains, domain_dim)
        self.gru = nn.GRU(embed_dim + 1 + domain_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x_emb: torch.Tensor, x_dt: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:
        b, t, _ = x_emb.shape
        d = self.domain_emb(domain_id).unsqueeze(1).expand(b, t, -1)
        out, _ = self.gru(torch.cat([x_emb, x_dt, d], dim=-1))
        return self.head(out[:, -1, :])


def _resolve_domain(service: str, source_dataset: str | None) -> str:
    if source_dataset:
        low = source_dataset.lower()
        if "bgl" in low:
            return "bgl"
        if "ssh" in low or "linux" in low:
            return "ssh"
        if "openstack" in low:
            return "openstack"
    s_low = (service or "").lower()
    if s_low.startswith("bgl."):
        return "bgl"
    if "ssh" in s_low:
        return "ssh"
    return "openstack"


def _parse_epoch(ts: str) -> float:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return time.time()


def _cdf_pct(ref_quantiles: list[float], raw: float, floor: float) -> float:
    if not ref_quantiles or raw < floor:
        return 0.0
    arr = np.asarray(ref_quantiles, dtype=np.float64)
    return float(np.searchsorted(arr, raw, side="right") / len(arr))


def match_stage2_rule(masked: str) -> str | None:
    for cat, rx in STAGE2_RULES:
        if rx.search(masked):
            return cat
    return None


class LogSentinelV51Engine:
    """CPU-first v5.1 inference engine supporting Path A, Path B, Stage 2, P0 rules, and cooldown."""

    def __init__(
        self,
        artifacts_dir: str | Path,
        *,
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_fallback_encoder: bool = False,
        seq_len: int = 16,
        cooldown_sec: float = 300.0,
        hdfs_block_threshold: float = 0.53960,
        tpl_dist_high_floor: float = 0.25,
        gru_err_floor: float = 0.08,
        ssh_window_sec: float = 60.0,
        ssh_high_count: int = 5,
        ssh_critical_count: int = 10,
        http_5xx_window_sec: float = 60.0,
        http_5xx_high_count: int = 3,
        http_5xx_critical_count: int = 10,
        cache_size: int = 4096,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.seq_len = seq_len
        self.cooldown_sec = cooldown_sec
        self.hdfs_block_threshold = hdfs_block_threshold
        self.tpl_dist_high_floor = tpl_dist_high_floor
        self.gru_err_floor = gru_err_floor
        self.ssh_window_sec = ssh_window_sec
        self.ssh_high_count = ssh_high_count
        self.ssh_critical_count = ssh_critical_count
        self.http_5xx_window_sec = http_5xx_window_sec
        self.http_5xx_high_count = http_5xx_high_count
        self.http_5xx_critical_count = http_5xx_critical_count
        self.use_fallback_encoder = use_fallback_encoder
        self.cache_size = cache_size

        # Load Path B GRU (strictly weights_only=True)
        self.gru = DomainCausalGRU()
        state = torch.load(self.artifacts_dir / "gru_next_event.pt", map_location="cpu", weights_only=True)
        self.gru.load_state_dict(state)
        self.gru.eval()

        # Load Path A HDFS block IsolationForest + vocab + centroid
        self.iforest_hdfs = joblib.load(self.artifacts_dir / "hdfs_block_iforest.joblib")
        self.hdfs_centroid = np.load(self.artifacts_dir / "hdfs_normal_centroid.npy").astype(np.float32)
        vocab_raw = json.loads((self.artifacts_dir / "hdfs_vocab.json").read_text(encoding="utf-8"))
        self.hdfs_vocab_tpls: list[str] = list(vocab_raw["templates"])
        self.hdfs_vocab_map: dict[str, int] = {t: i for i, t in enumerate(self.hdfs_vocab_tpls)}
        self.hdfs_len_mean: float = float(vocab_raw["tr_len_mean"])
        self.hdfs_len_std: float = float(vocab_raw["tr_len_std"])

        # Load Stage 2 classifier + empirical CDF calibrators
        self.stage2_clf = joblib.load(self.artifacts_dir / "stage2_logreg.joblib")
        self.calibrators: dict[str, dict[str, list[float]]] = json.loads(
            (self.artifacts_dir / "calibrators.json").read_text(encoding="utf-8")
        )

        # Lazy encoder + LRU cache
        self._embed_model_name = embed_model_name
        self._embedder = None
        self._emb_cache: OrderedDict[str, np.ndarray] = OrderedDict()

        # Stateful session windows, burst counters & cooldown tracking
        self._sessions: dict[str, deque[tuple[np.ndarray, float]]] = {}
        self._last_ts: dict[str, float] = {}
        self._cooldown: dict[tuple[str, str, str], tuple[float, int]] = {}
        self._ssh_hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._http_5xx_hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def _record_hit(
        self,
        buckets: dict[tuple[str, str], deque[float]],
        key: tuple[str, str],
        epoch: float,
        window_sec: float,
    ) -> int:
        dq = buckets[key]
        dq.append(epoch)
        cutoff = epoch - window_sec
        while dq and dq[0] < cutoff:
            dq.popleft()
        return len(dq)

    def _encode(self, masked: str) -> np.ndarray:
        key = template_hash(masked)
        cached = self._emb_cache.get(key)
        if cached is not None:
            self._emb_cache.move_to_end(key)
            return cached
        if self.use_fallback_encoder:
            seed = int(key[:16], 16)
            vec = np.random.default_rng(seed).standard_normal(384).astype(np.float32)
            vec /= (np.linalg.norm(vec) + 1e-8)
        else:
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(self._embed_model_name, device="cpu")
            vec = np.asarray(
                self._embedder.encode(masked, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )
        self._emb_cache[key] = vec
        while len(self._emb_cache) > self.cache_size:
            self._emb_cache.popitem(last=False)
        return vec


    def encode_batch(self, masked_texts: list[str]) -> list[np.ndarray]:
        """Warm the LRU embedding cache in one vectorized batch for cold templates."""
        missing_keys: dict[str, str] = {}
        for masked in masked_texts:
            key = template_hash(masked)
            if key not in self._emb_cache and key not in missing_keys:
                missing_keys[key] = masked

        if missing_keys:
            keys = list(missing_keys.keys())
            texts = [missing_keys[k] for k in keys]
            if self.use_fallback_encoder:
                vecs = []
                for k in keys:
                    seed = int(k[:16], 16)
                    v = np.random.default_rng(seed).standard_normal(384).astype(np.float32)
                    v /= (np.linalg.norm(v) + 1e-8)
                    vecs.append(v)
            else:
                if self._embedder is None:
                    from sentence_transformers import SentenceTransformer

                    self._embedder = SentenceTransformer(self._embed_model_name, device="cpu")
                mat = self._embedder.encode(
                    texts,
                    batch_size=64,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                vecs = [np.asarray(row, dtype=np.float32) for row in mat]

            for k, v in zip(keys, vecs):
                self._emb_cache[k] = v
                self._emb_cache.move_to_end(k)
            while len(self._emb_cache) > self.cache_size:
                self._emb_cache.popitem(last=False)

        return [self._encode(m) for m in masked_texts]

    def score_batch(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Batch-encode cold templates once, then score events sequentially."""
        if not events:
            return []
        masked_texts = [mask_log(str(ev.get("message") or "")) for ev in events]
        self.encode_batch(masked_texts)
        return [self.score_event(ev) for ev in events]

    def categorize(self, masked: str, emb: np.ndarray | None = None) -> dict[str, Any]:
        rm = match_stage2_rule(masked)
        if rm is not None:
            return {"category": rm, "source": "rule", "confidence": 0.99}
        vec = emb if emb is not None else self._encode(masked)
        probs = self.stage2_clf.predict_proba(vec[None, :])[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        cat = str(self.stage2_clf.classes_[idx])
        if conf < 0.55:
            return {"category": "novel_unknown", "source": "low_conf_fallback", "confidence": round(conf, 4)}
        return {"category": cat, "source": "logreg", "confidence": round(conf, 4)}

    def _apply_cooldown(
        self,
        cd_key: tuple[str, str, str],
        epoch: float,
    ) -> tuple[bool, int]:
        last_alert = self._cooldown.get(cd_key)
        if last_alert is not None and (epoch - last_alert[0]) < self.cooldown_sec:
            occurrence_count = last_alert[1] + 1
            self._cooldown[cd_key] = (last_alert[0], occurrence_count)
            return True, occurrence_count
        self._cooldown[cd_key] = (epoch, 1)
        return False, 1

    def _check_p0_rules(
        self,
        *,
        message: str,
        node_id: str,
        service: str,
        epoch: float,
    ) -> tuple[str | None, str | None, str | None, str | None, bool]:
        """Return (severity, category, trigger_tag, cooldown_tag, handled).

        - handled=True with severity=None suppresses noisy sub-threshold ML alerting.
        - handled=True with severity!=None emits a deterministic rule alert.
        - handled=False falls through to v5.1 ML scoring.
        """
        if _OOM_RULE_RE.search(message):
            return "Critical", "resource_exhaustion", "rule_oom", "rule_oom", True

        if _SSH_FAIL_RULE_RE.search(message):
            ip_match = _SRC_IP_RE.search(message)
            src_ip = ip_match.group(1) if ip_match else "unknown_ip"
            count = self._record_hit(self._ssh_hits, (node_id, src_ip), epoch, self.ssh_window_sec)
            if count < self.ssh_high_count:
                return None, None, None, None, True
            sev = "Critical" if count >= self.ssh_critical_count else "High"
            return sev, "security_auth", "rule_ssh_bruteforce", f"rule_ssh:{src_ip}", True

        http_5xx_match = _HTTP_5XX_RE.search(message)
        if http_5xx_match:
            code = http_5xx_match.group(1)
            count = self._record_hit(self._http_5xx_hits, (node_id, service), epoch, self.http_5xx_window_sec)
            if count < self.http_5xx_high_count:
                return None, None, None, None, False
            sev = "Critical" if count >= self.http_5xx_critical_count else "High"
            return sev, "service_crash", f"rule_http_{code}_burst", f"rule_http_{code}", True

        return None, None, None, None, False

    @torch.no_grad()
    def score_event(self, event: dict[str, Any]) -> dict[str, Any]:
        ts_str = str(event.get("timestamp") or datetime.now(timezone.utc).isoformat())
        epoch = _parse_epoch(ts_str)
        node_id = str(event.get("node_id") or "unknown-node")
        service = str(event.get("service") or "unknown-service")
        level = str(event.get("level") or "UNKNOWN").upper()
        message = str(event.get("message") or "")
        domain = _resolve_domain(service, event.get("source_dataset"))

        masked = mask_log(message)
        t_hash = template_hash(masked)
        emb = self._encode(masked)

        # Always keep sequence buffer warm for temporal context
        session_key = f"{domain}:{service}" if domain == "openstack" else f"{domain}:{node_id}:{service}"
        prev_ts = self._last_ts.get(session_key)
        delta_t_sec = max(0.0, epoch - prev_ts) if prev_ts is not None else 0.0
        self._last_ts[session_key] = epoch
        log_dt = float(np.log1p(delta_t_sec))

        hist = self._sessions.setdefault(session_key, deque(maxlen=self.seq_len))
        gru_err = 0.0
        if len(hist) >= 1:
            pad_len = self.seq_len - len(hist)
            x_e = np.zeros((1, self.seq_len, 384), dtype=np.float32)
            x_d = np.zeros((1, self.seq_len, 1), dtype=np.float32)
            for i, (h_vec, h_dt) in enumerate(hist):
                x_e[0, pad_len + i, :] = h_vec
                x_d[0, pad_len + i, 0] = h_dt
            dom_t = torch.tensor([DOMAIN_TO_ID[domain]], dtype=torch.long)
            pred = self.gru(torch.from_numpy(x_e), torch.from_numpy(x_d), dom_t)
            cos_sim = float(F.cosine_similarity(pred, torch.from_numpy(emb[None, :]), dim=-1).item())
            gru_err = float(np.clip(1.0 - cos_sim, 0.0, 2.0))
        hist.append((emb, log_dt))

        # Calibrate against validation normal CDF
        cal = self.calibrators.get(domain, {})
        c_gru = _cdf_pct(cal.get("gru_err_ref", []), gru_err, self.gru_err_floor)
        tpl_dist_proxy = float(np.clip(1.0 - float(np.dot(emb, self.hdfs_centroid)), 0.0, 2.0)) if domain == "hdfs_v1" else gru_err
        c_tpl = _cdf_pct(cal.get("tpl_dist_ref", []), tpl_dist_proxy, 0.05)
        comb_pct = max(c_gru, c_tpl)

        # P0 Stage 1 deterministic rule pre-checks
        rule_sev, rule_cat, rule_tag, rule_cd_tag, handled = self._check_p0_rules(
            message=message,
            node_id=node_id,
            service=service,
            epoch=epoch,
        )
        if handled:
            if rule_sev is None:
                return {
                    "timestamp": ts_str,
                    "node_id": node_id,
                    "service": service,
                    "trace_id": event.get("trace_id"),
                    "domain": domain,
                    "event_template": masked,
                    "raw_message": message,
                    "level": level,
                    "is_anomaly": False,
                    "suppressed_by_cooldown": False,
                    "occurrence_count": 1,
                    "severity": "Normal",
                    "category": "novel_unknown",
                    "category_source": "rule_suppressed",
                    "category_confidence": 0.0,
                    "delta_t_sec": round(delta_t_sec, 4),
                    "branch_scores": {
                        "gru_err": round(gru_err, 6),
                        "gru_pct": round(c_gru, 4),
                        "tpl_dist_proxy": round(tpl_dist_proxy, 6),
                        "tpl_pct": round(c_tpl, 4),
                        "combined_pct": round(comb_pct, 4),
                    },
                    "triggered_by": [],
                }
            suppressed, occurrence_count = self._apply_cooldown((node_id, service, rule_cd_tag or t_hash), epoch)
            return {
                "timestamp": ts_str,
                "node_id": node_id,
                "service": service,
                "trace_id": event.get("trace_id"),
                "domain": domain,
                "event_template": masked,
                "raw_message": message,
                "level": level,
                "is_anomaly": True,
                "suppressed_by_cooldown": suppressed,
                "occurrence_count": occurrence_count,
                "severity": rule_sev,
                "category": rule_cat or "novel_unknown",
                "category_source": "stage1_rule",
                "category_confidence": 0.99,
                "delta_t_sec": round(delta_t_sec, 4),
                "branch_scores": {
                    "gru_err": round(gru_err, 6),
                    "gru_pct": round(c_gru, 4),
                    "tpl_dist_proxy": round(tpl_dist_proxy, 6),
                    "tpl_pct": round(c_tpl, 4),
                    "combined_pct": 1.0,
                },
                "triggered_by": [rule_tag] if rule_tag else ["stage1_rule"],
            }

        n_fired = int(c_gru >= 0.99) + int(c_tpl >= 0.99)
        triggered_by: list[str] = []
        if c_gru >= 0.99:
            triggered_by.append("sequence_surprise")
        if c_tpl >= 0.99:
            triggered_by.append("template_novelty")

        # v5.1 severity guard: High/Critical require multi-branch corroboration + strong floor
        severity = "Normal"
        if comb_pct >= 0.99:
            severity = "Low"
        if comb_pct >= 0.995:
            severity = "Medium"
        if comb_pct >= 0.999 and n_fired >= 2 and tpl_dist_proxy >= self.tpl_dist_high_floor:
            severity = "High"
        if comb_pct >= 0.9999 and n_fired >= 2 and tpl_dist_proxy >= self.tpl_dist_high_floor:
            severity = "Critical"

        # Routine HTTP 200 lines must never page as High/Critical
        if _HTTP_200_RE.search(message) and severity in ("Medium", "High", "Critical"):
            severity = "Low"

        is_anomaly = severity != "Normal"
        suppressed = False
        occurrence_count = 1
        if is_anomaly:
            suppressed, occurrence_count = self._apply_cooldown((node_id, service, t_hash), epoch)

        cat_info = self.categorize(masked, emb) if is_anomaly else {"category": "novel_unknown", "source": "none", "confidence": 0.0}
        return {
            "timestamp": ts_str,
            "node_id": node_id,
            "service": service,
            "trace_id": event.get("trace_id"),
            "domain": domain,
            "event_template": masked,
            "raw_message": message,
            "level": level,
            "is_anomaly": is_anomaly,
            "suppressed_by_cooldown": suppressed,
            "occurrence_count": occurrence_count,
            "severity": severity,
            "category": cat_info["category"],
            "category_source": cat_info["source"],
            "category_confidence": cat_info["confidence"],
            "delta_t_sec": round(delta_t_sec, 4),
            "branch_scores": {
                "gru_err": round(gru_err, 6),
                "gru_pct": round(c_gru, 4),
                "tpl_dist_proxy": round(tpl_dist_proxy, 6),
                "tpl_pct": round(c_tpl, 4),
                "combined_pct": round(comb_pct, 4),
            },
            "triggered_by": triggered_by,
        }

    def score_hdfs_block(self, block_events: list[dict[str, Any]]) -> dict[str, Any]:
        """Path A: score an HDFS_v1 block (list of LogEvents sharing a blk_*) using IsolationForest."""
        vsize = len(self.hdfs_vocab_tpls)
        count_mat = np.zeros(vsize + 1, dtype=np.float32)
        epochs, errs, excs, cos_ds = [], [], [], []
        for ev in block_events:
            msg = str(ev.get("message") or "")
            masked = mask_log(msg)
            count_mat[self.hdfs_vocab_map.get(masked, vsize)] += 1.0
            epochs.append(_parse_epoch(str(ev.get("timestamp") or "")))
            errs.append(1.0 if str(ev.get("level") or "").upper() in {"WARN", "ERROR", "CRITICAL"} else 0.0)
            excs.append(1.0 if _EXC_RE.search(msg) else 0.0)
            cos_ds.append(1.0 - float(np.dot(self._encode(masked), self.hdfs_centroid)))
        epochs_arr = np.sort(np.asarray(epochs, dtype=np.float64)) if epochs else np.zeros(1)
        dts = np.log1p(np.diff(epochs_arr)) if len(epochs_arr) > 1 else np.zeros(1)
        n_ev = max(1, len(block_events))
        log_n = float(np.log1p(n_ev))
        len_z = abs(log_n - self.hdfs_len_mean) / max(0.1, self.hdfs_len_std)
        dur = float(np.log1p(max(0.0, float(epochs_arr[-1] - epochs_arr[0]))))
        exc_sum = float(sum(excs))
        scalars = np.array(
            [
                log_n,
                len_z,
                dur,
                float(dts.mean()),
                float(dts.max()),
                float(np.mean(errs)) if errs else 0.0,
                float(np.log1p(exc_sum)),
                1.0 if exc_sum > 0 else 0.0,
                float((count_mat > 0).sum()) / n_ev,
                float(np.mean(cos_ds)) if cos_ds else 0.0,
                float(np.max(cos_ds)) if cos_ds else 0.0,
            ],
            dtype=np.float32,
        )
        feat = np.concatenate([np.log1p(count_mat), scalars])[None, :]
        score = float(-self.iforest_hdfs.score_samples(feat)[0])
        is_anom = score >= self.hdfs_block_threshold
        return {
            "score": round(score, 6),
            "threshold": self.hdfs_block_threshold,
            "is_anomaly": is_anom,
            "event_count": len(block_events),
            "has_exception": exc_sum > 0,
        }

    @staticmethod
    def to_legacy_alert(v5_res: dict[str, Any]) -> dict[str, Any]:
        """Adapt rich v5.1 result cleanly into contracts/alert.schema.json (extra='forbid')."""
        bs = v5_res["branch_scores"]
        triggers = ", ".join(v5_res["triggered_by"]) or "percentile_threshold"
        rec = (
            f"{RECOMMENDATIONS.get(v5_res['category'], RECOMMENDATIONS['novel_unknown'])} "
            f"[v5.1 triggers={triggers}; gru_err={bs['gru_err']:.4f}; count={v5_res['occurrence_count']}]"
        )
        return {
            "timestamp": v5_res["timestamp"],
            "node_id": v5_res["node_id"],
            "service": v5_res["service"],
            "trace_id": v5_res["trace_id"],
            "event_template": v5_res["event_template"],
            "raw_message": v5_res["raw_message"],
            "severity": v5_res["severity"],
            "category": v5_res["category"],
            "category_confidence": float(v5_res["category_confidence"]),
            "point_error": float(bs["tpl_dist_proxy"]),
            "seq_error": float(bs["gru_err"]),
            "anomaly_score": float(bs["combined_pct"]),
            "delta_t_sec": float(v5_res["delta_t_sec"]),
            "xai": {
                "method": "heuristic",
                "top_tokens": [{"token": t, "weight": 1.0} for t in (v5_res["triggered_by"] or ["sequence_surprise"])],
                "recommendation": rec,
            },
            "analyst_verdict": None,
            "corrected_category": None,
        }
