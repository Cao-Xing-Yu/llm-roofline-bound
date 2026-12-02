"""Server metrics from SGLang's Prometheus endpoint, sampled during benchmarks.

Written against SGLang v0.5.23 (``python/sglang/srt/observability/
metrics_collector.py``); older releases lack some of these metrics, and what
is missing is reported, not guessed.

``scrape`` polls ``/metrics`` and appends one JSON line per sample:
``{"t": unix seconds, "v": {series: value}}``. Only the families below are
kept, and of per-rank series only rank 0, which every rank mirrors.

For each benchmark point, counters are differenced between the last sample at
or before the run's start and the first at or after its end, and gauges are
summarised over the samples in between. All of it is measured, about the
server, over the run's window; nothing here is a bound.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .spec.errors import SpecError

__all__ = ["Sample", "ServerStats", "load_samples", "parse_prometheus", "scrape",
           "server_stats"]

# Families kept by the scraper (Prometheus names without the "sglang:" prefix).
FAMILIES = (
    "num_running_reqs", "num_queue_reqs", "token_usage", "decode_sum_seq_lens",
    "max_total_num_tokens", "num_requests_total", "prompt_tokens_total",
    "generation_tokens_total", "cached_tokens_total", "num_retracted_requests_total",
    "cuda_graph_passes_total", "scheduler_stage_seconds_total",
    "queue_time_seconds_sum", "queue_time_seconds_count",
    "time_to_first_token_seconds_sum", "time_to_first_token_seconds_count",
)
_PREFIX = "sglang:"
_LINE = re.compile(r"^([A-Za-z_:][\w:]*)(\{(.*)\})?\s+(\S+)")
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str, families: Iterable[str] = FAMILIES) -> dict[str, float]:
    """``{"family{label=value,...}": value}`` for the wanted families, rank 0 only."""
    wanted = set(families)
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m or not m.group(1).startswith(_PREFIX):
            continue
        fam = m.group(1)[len(_PREFIX):]
        if fam not in wanted:
            continue
        labels = dict(_LABEL.findall(m.group(3) or ""))
        if any(labels.get(k, "0") != "0" for k in ("tp_rank", "pp_rank", "dp_rank")):
            continue
        try:
            value = float(m.group(4))
        except ValueError:
            continue
        keep = {k: v for k, v in labels.items()
                if k not in ("tp_rank", "pp_rank", "dp_rank", "moe_ep_rank", "pid",
                             "engine_type", "model_name")}
        key = fam + ("{" + ",".join(f"{k}={keep[k]}" for k in sorted(keep)) + "}"
                     if keep else "")
        out[key] = out.get(key, 0.0) + value
    return out


@dataclass(frozen=True)
class Sample:
    t: float
    v: dict[str, float]

    def total(self, family: str, **labels: str) -> float | None:
        """Sum of a family's series whose labels include ``labels``; None if absent."""
        found = False
        s = 0.0
        for key, value in self.v.items():
            fam, _, rest = key.partition("{")
            if fam != family:
                continue
            have = dict(p.split("=", 1) for p in rest.rstrip("}").split(",") if p)
            if all(have.get(k) == v for k, v in labels.items()):
                found = True
                s += value
        return s if found else None


def scrape(url: str, out: Path, interval: float = 1.0, duration: float | None = None,
           timeout: float = 5.0) -> int:
    """Poll ``url`` until ``duration`` elapses or Ctrl-C; returns samples written."""
    n = 0
    stop = None if duration is None else time.time() + duration
    with out.open("a", encoding="utf-8") as f:
        try:
            while stop is None or time.time() < stop:
                t0 = time.time()
                try:
                    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310
                        text = r.read().decode("utf-8", "replace")
                except OSError as e:
                    print(f"scrape: {url}: {e}", flush=True)
                else:
                    f.write(json.dumps({"t": t0, "v": parse_prometheus(text)}) + "\n")
                    f.flush()
                    n += 1
                time.sleep(max(interval - (time.time() - t0), 0.0))
        except KeyboardInterrupt:
            pass
    return n


def load_samples(path: str) -> list[Sample]:
    p = Path(path)
    if not p.is_file():
        raise SpecError(f"{path}: no such file")
    out = []
    for i, line in enumerate(p.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            out.append(Sample(float(d["t"]), {k: float(v) for k, v in d["v"].items()}))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            raise SpecError(f"{path}: line {i} is not a metrics sample") from None
    if not out:
        raise SpecError(f"{path}: no samples")
    return sorted(out, key=lambda s: s.t)


@dataclass
class ServerStats:
    """What the server reported over one benchmark run (all measured)."""

    window_s: float
    samples: int  # gauge samples inside the window
    requests: float | None = None
    decode_tokens: float | None = None
    decode_passes: float | None = None
    decode_passes_no_graph: float | None = None
    mean_decode_batch: float | None = None
    mean_decode_context: float | None = None
    mean_running: float | None = None
    peak_running: float | None = None
    peak_queue: float | None = None
    peak_kv_usage: float | None = None  # fraction of the KV pool
    prompt_tokens: float | None = None
    cached_tokens: float | None = None
    retracted: float | None = None
    mean_queue_s: float | None = None
    queue_share_of_ttft: float | None = None
    scheduler_shares: dict[str, float] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()}
        d["source"] = "SGLang /metrics, measured over the run's window"
        return d


def _delta(a: Sample, b: Sample, family: str, **labels: str) -> float | None:
    x, y = a.total(family, **labels), b.total(family, **labels)
    if x is None or y is None:
        return None
    return y - x


def server_stats(samples: list[Sample], start: float, end: float) -> ServerStats | None:
    """Stats over [start, end]; None when the samples do not cover the window."""
    before = [s for s in samples if s.t <= start]
    after = [s for s in samples if s.t >= end]
    if not before or not after:
        return None
    a, b = before[-1], after[0]
    inside = [s for s in samples if start < s.t < end]
    st = ServerStats(window_s=b.t - a.t, samples=len(inside))

    def counter(name: str, family: str, **labels: str) -> float | None:
        d = _delta(a, b, family, **labels)
        if d is None:
            st.missing.append(name)
        elif d < 0:
            st.problems.append(f"{name} went backwards: the server restarted during the run")
            return None
        return d

    st.requests = counter("requests", "num_requests_total")
    gen = counter("generation tokens", "generation_tokens_total")
    g_on = counter("CUDA graph passes", "cuda_graph_passes_total", mode="decode_cuda_graph")
    g_off = _delta(a, b, "cuda_graph_passes_total", mode="decode_none") or 0.0
    if gen is not None and st.requests is not None:
        st.decode_tokens = max(gen - st.requests, 0.0)  # each request's first token is prefill's
    if g_on is not None:
        st.decode_passes = g_on + g_off
        st.decode_passes_no_graph = g_off
        if st.decode_passes > 0 and st.decode_tokens is not None:
            st.mean_decode_batch = st.decode_tokens / st.decode_passes
    st.prompt_tokens = counter("prompt tokens", "prompt_tokens_total")
    st.cached_tokens = counter("cached prompt tokens", "cached_tokens_total")
    st.retracted = counter("retracted requests", "num_retracted_requests_total")
    q_sum = counter("queue time", "queue_time_seconds_sum")
    q_n = _delta(a, b, "queue_time_seconds_count")
    t_sum = _delta(a, b, "time_to_first_token_seconds_sum")
    if q_sum is not None and q_n:
        st.mean_queue_s = q_sum / q_n
    if q_sum is not None and t_sum:
        st.queue_share_of_ttft = min(q_sum / t_sum, 1.0)

    stages = {}
    for key in b.v:
        if key.startswith("scheduler_stage_seconds_total{"):
            cat = dict(p.split("=", 1) for p in key[key.index("{") + 1:-1].split(","))
            c = cat.get("category")
            if c:
                d = _delta(a, b, "scheduler_stage_seconds_total", category=c)
                if d is not None and d >= 0:
                    stages[c] = d
    if stages and sum(stages.values()) > 0:
        total = sum(stages.values())
        st.scheduler_shares = {k: v / total for k, v in sorted(stages.items(),
                                                              key=lambda kv: -kv[1])}
    elif not stages:
        st.missing.append("scheduler stages")

    def gauge(family: str) -> list[float]:
        vals = [s.total(family) for s in inside]
        return [v for v in vals if v is not None and math.isfinite(v)]

    running, queue = gauge("num_running_reqs"), gauge("num_queue_reqs")
    usage, seqlens = gauge("token_usage"), gauge("decode_sum_seq_lens")
    if running:
        st.mean_running = sum(running) / len(running)
        st.peak_running = max(running)
    if queue:
        st.peak_queue = max(queue)
    if usage:
        st.peak_kv_usage = max(usage)
    if seqlens and running and sum(running) > 0:
        st.mean_decode_context = sum(seqlens) / sum(running)
    if not inside:
        st.problems.append("no gauge samples inside the run: scrape more often")
    return st
