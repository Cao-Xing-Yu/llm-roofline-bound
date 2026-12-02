"""Benchmark results from load generators, read into one shape.

Supported: the JSON that ``vllm bench serve --save-result`` writes (one run per
file), and JSON Lines holding one such object per line. Run the benchmark with
``--save-detailed`` so that every request's prompt and output length, TTFT and
inter-token latencies are saved: bounds are then computed per request.
Without them, every request is assumed to have the run's mean lengths, and the
results that rest on that are labelled ASSUMED.

Prompt and output lengths are the client's token counts; a server that adds a
chat template or special tokens processes a few more.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

from .spec.errors import SpecError

__all__ = ["Request", "Run", "load_runs"]

# Fields every vLLM-format result carries.
_REQUIRED = ("duration", "completed", "total_input_tokens", "total_output_tokens")
_PER_REQUEST = ("input_lens", "output_lens", "ttfts", "itls")


@dataclass(frozen=True)
class Request:
    """One completed request, as the client saw it."""

    prompt: int  # tokens
    output: int  # tokens
    ttft_s: float
    decode_s: float  # last token minus first token, Σ inter-token latencies

    @property
    def tpot_s(self) -> float | None:
        return self.decode_s / (self.output - 1) if self.output > 1 else None


@dataclass(frozen=True)
class Run:
    """One benchmark point: a fixed load against one deployment."""

    source: str  # file (and line) it was read from
    tool: str
    duration_s: float
    completed: int
    failed: int
    max_concurrency: int | None  # requests the client keeps in flight; None = unlimited
    request_rate: float | None  # offered requests/s; None = all at once
    input_tokens: int  # over completed requests
    output_tokens: int
    requests: tuple[Request, ...] | None  # None unless the run saved per-request detail
    stats_ms: dict[str, float]  # e.g. "median_ttft_ms" -> value, as the tool reported
    start_unix: float | None = None  # the benchmark's window, client clock
    end_unix: float | None = None

    @property
    def per_request(self) -> bool:
        return self.requests is not None

    def stat(self, name: str) -> float | None:
        v = self.stats_ms.get(name)
        return v if v is not None and math.isfinite(v) else None

    def lengths(self) -> list[tuple[int, int]]:
        """(prompt, output) per completed request; the mean when there is no detail."""
        if self.requests is not None:
            return [(r.prompt, r.output) for r in self.requests]
        p = round(self.input_tokens / self.completed)
        o = round(self.output_tokens / self.completed)
        return [(p, o)] * self.completed

    def median_lengths(self) -> tuple[int, int]:
        ls = self.lengths()
        return (int(statistics.median_low(x for x, _ in ls)),
                int(statistics.median_low(y for _, y in ls)))


def _number(d: dict, key: str, where: str) -> float:
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SpecError(f"{where}: field {key!r} must be a number, got {v!r}")
    return float(v)


def _rate(v) -> float | None:
    if v is None or v == "inf" or (isinstance(v, float) and math.isinf(v)):
        return None
    try:
        r = float(v)
    except (TypeError, ValueError):
        return None
    return r if math.isfinite(r) and r > 0 else None


def _requests(d: dict, where: str) -> tuple[Request, ...] | None:
    if not all(isinstance(d.get(k), list) for k in _PER_REQUEST):
        return None
    lists = [d[k] for k in _PER_REQUEST]
    errors = d.get("errors") if isinstance(d.get("errors"), list) else [""] * len(lists[0])
    if len({len(x) for x in lists + [errors]}) != 1:
        raise SpecError(f"{where}: per-request lists differ in length")
    out = []
    for p, o, ttft, itls, err in zip(*lists, errors, strict=True):
        # Failed requests are kept with an error, zero output and zero TTFT.
        if err or not o or not ttft or ttft <= 0:
            continue
        out.append(Request(int(p), int(o), float(ttft), float(sum(itls or ()))))
    return tuple(out)


def _run(d: dict, where: str) -> Run:
    missing = [k for k in _REQUIRED if k not in d]
    if missing:
        raise SpecError(f"{where}: not a vllm bench serve result (missing "
                        + ", ".join(missing) + "); save it with --save-result")
    completed = int(_number(d, "completed", where))
    if completed < 1:
        raise SpecError(f"{where}: no request completed")
    duration = _number(d, "duration", where)
    if duration <= 0:
        raise SpecError(f"{where}: duration must be positive")
    reqs = _requests(d, where)
    if reqs is not None and len(reqs) != completed:
        raise SpecError(f"{where}: {len(reqs)} successful requests in the per-request lists "
                        f"but completed = {completed}")
    total = d.get("num_prompts")
    failed = d.get("failed")
    if not isinstance(failed, int):
        failed = max(int(total) - completed, 0) if isinstance(total, int) else 0
    mc = d.get("max_concurrency")
    stats = {k: float(v) for k, v in d.items()
             if k.endswith("_ms") and isinstance(v, (int, float)) and not isinstance(v, bool)}
    return Run(
        source=where, tool=f"vllm bench serve ({d.get('backend') or 'unknown backend'})",
        duration_s=duration, completed=completed, failed=failed,
        max_concurrency=int(mc) if isinstance(mc, (int, float)) and mc and mc > 0 else None,
        request_rate=_rate(d.get("request_rate")),
        input_tokens=int(_number(d, "total_input_tokens", where)),
        output_tokens=int(_number(d, "total_output_tokens", where)),
        requests=reqs, stats_ms=stats,
        start_unix=_float_or_none(d.get("benchmark_start_time_unix")),
        end_unix=_float_or_none(d.get("benchmark_end_time_unix")))


def _float_or_none(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _read(path: Path, name: str) -> list[Run]:
    text = path.read_text("utf-8")
    try:
        return [_run(json.loads(text), name)]
    except json.JSONDecodeError:
        pass
    runs = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise SpecError(f"{name}: line {i} is not JSON ({e})") from None
        runs.append(_run(obj, f"{name}:{i}"))
    if not runs:
        raise SpecError(f"{name}: empty")
    return runs


def _looks_like_result(path: Path) -> bool:
    """Cheap check while walking a directory: other JSON (server metrics ...) is skipped."""
    try:
        with path.open(encoding="utf-8") as f:
            head = f.read(1 << 16)
    except (OSError, UnicodeDecodeError):
        return False
    return all(f'"{k}"' in head for k in ("completed", "total_input_tokens"))


def load_runs(paths: list[str]) -> list[Run]:
    """Runs from files, and from every result file under a directory."""
    runs: list[Run] = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(f for f in p.rglob("*") if f.suffix in (".json", ".jsonl")
                           and f.is_file() and _looks_like_result(f))
            if not found:
                raise SpecError(f"{p}: no vllm bench serve result files found")
            for f in found:  # named from the directory given, not the full path
                runs += _read(f, (Path(p.name) / f.relative_to(p)).as_posix())
        elif p.is_file():
            runs += _read(p, str(p))
        else:
            raise SpecError(f"{p}: no such file or directory")
    return runs
