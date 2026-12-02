"""Benchmark results set against their bounds.

For each benchmark point the run's duration has lower bounds that hold
whatever the server did:

* **resources**: a replica's GPUs work in parallel, so the run lasted at least
  the sum over its completed requests of their minimum per-GPU work divided by
  the per-GPU rate, for compute, HBM and interconnect separately (the same
  per-request work as ``capacity``; decode weight reads are shared by at most
  as many sequences as KV memory, the engine and the client allow);
* **concurrency**: with at most ``C`` requests in flight, ``Σ latency ≤ C x
  duration``, and every request takes at least its own TTFT bound plus
  ``output - 1`` decode steps at batch 1 (a step serving more sequences is
  never faster), so ``duration ≥ Σ latency bound / C``.

The largest of these is the bound; the measured throughput divided by
``completed / bound`` is the fraction of the bound the run reached, and the
resource it names is what the bound says limits throughput at that load.

TTFT and TPOT are set against the single-request bounds at the median prompt.
Measured values are not bounds and carry no level: they are shown as measured,
with the field they came from.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .arch.model import ModelArch
from .bench import Run
from .bounds import PassBound, _decode_passes, pass_bound
from .capacity import RequestWork, request_work
from .memory import Deployment, Item, memory_report
from .metrics import Sample, ServerStats, server_stats
from .ops.graph import GraphBuilder, Pass
from .quantity import Quantity, qmax, qsum
from .spec.errors import SpecError
from .spec.hardware import HardwareSpec

__all__ = ["Row", "PointReport", "IngestReport", "ingest_report"]

# Measured below its bound by more than this: not rounding, a real contradiction.
_SLACK = 1e-9


@dataclass(frozen=True)
class Row:
    key: str  # "qps", "output_tps", "ttft", "tpot"
    label: str
    measured: float | None  # in the bound's unit
    field: str  # the result field it came from
    bound: Quantity
    note: str | None = None

    @property
    def efficiency(self) -> float | None:
        """Measured / bound for a rate, bound / measured for a time: in (0, 1]."""
        if not self.measured:
            return None
        e = (self.measured / self.bound.value if self.bound.direction == "upper"
             else self.bound.value / self.measured)
        return e if e <= 1 + _SLACK else None

    def to_dict(self) -> dict:
        eff = self.efficiency
        return {
            "label": self.label, "note": self.note,
            "measured": None if self.measured is None else
            {"value": self.measured, "unit": str(self.bound.unit), "field": self.field},
            "bound": self.bound.to_dict(),
            "efficiency": None if eff is None else
            {"value": eff, "definition": "measured / bound" if self.bound.direction == "upper"
             else "bound / measured"},
        }


@dataclass
class PointReport:
    run: Run
    prompt: int  # median, tokens
    output: int
    rows: list[Row]
    limits: list[Item]  # lower bounds on the run's duration
    limiter: str
    findings: list[str] = field(default_factory=list)
    server: ServerStats | None = None
    server_lines: list[str] = field(default_factory=list)
    batch_cap: Quantity | None = None
    batch_why: str = ""
    advice: list = field(default_factory=list)

    def get(self, key: str) -> Row:
        return next(r for r in self.rows if r.key == key)

    def to_dict(self) -> dict:
        r = self.run
        return {
            "source": r.source, "tool": r.tool, "max_concurrency": r.max_concurrency,
            "request_rate": r.request_rate, "completed": r.completed, "failed": r.failed,
            "per_request": r.per_request,
            "median_prompt": self.prompt, "median_output": self.output,
            "limiter": self.limiter,
            "rows": {row.key: row.to_dict() for row in self.rows},
            "duration_bounds": {it.key: it.to_dict() for it in self.limits},
            "findings": self.findings,
            "server": None if self.server is None else self.server.to_dict(),
            "advice": [a.to_dict() for a in self.advice],
        }


@dataclass
class IngestReport:
    model: str
    hardware: str
    inputs: dict
    points: list[PointReport]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"model": self.model, "hardware": self.hardware, "inputs": self.inputs,
                "points": [p.to_dict() for p in self.points], "notes": self.notes}


class _Bounds:
    """Per-length bounds for one deployment, computed once per distinct length."""

    def __init__(self, builder: GraphBuilder, hw: HardwareSpec, chunk: int | None):
        self.b, self.hw, self.chunk = builder, hw, chunk
        self._pre: dict[int, PassBound] = {}
        self._dec: dict[int, PassBound] = {}
        self._work: dict[tuple, RequestWork] = {}

    def prefill(self, prompt: int) -> Quantity:
        if prompt not in self._pre:
            c = self.chunk or prompt
            passes = [(Pass(1, min(c, prompt - s), s, 1 if s + c >= prompt else 0), "main")
                      for s in range(0, prompt, c)]
            self._pre[prompt] = pass_bound(self.b, self.hw, passes)
        return self._pre[prompt].time

    def decode_at(self, batch: int, context: int) -> Quantity:
        return pass_bound(self.b, self.hw, _decode_passes(batch, context, 0)).time

    def decode(self, context: int) -> Quantity:
        """One decode step at batch 1: no step that emits this sequence's token is faster."""
        if context not in self._dec:
            self._dec[context] = pass_bound(self.b, self.hw, _decode_passes(1, context, 0))
        return self._dec[context].time

    def latency(self, prompt: int, output: int) -> Quantity:
        return self.prefill(prompt) + self.decode(prompt) * max(output - 1, 0)

    def work(self, prompt: int, output: int, batch: Quantity) -> RequestWork:
        k = (prompt, output, batch.value)
        if k not in self._work:
            self._work[k] = request_work(self.b, self.hw, prompt, output, self.chunk, batch)
        return self._work[k]


def _batch_cap(model: ModelArch, hw: HardwareSpec, dep: Deployment, concurrency: int | None,
               shortest: int, reserve: Quantity | None, source: str = ""
               ) -> tuple[Quantity, str]:
    """Most sequences that can decode together in this run, and what sets it."""
    mem = memory_report(model, hw, replace(dep, mtp=False), context=shortest + 1,
                        reserve=reserve)
    try:
        kv = mem.get("max_concurrency_assumed" if reserve is not None else "max_concurrency")
    except KeyError:
        raise SpecError("the weights leave no KV room under this layout") from None
    caps = [(kv, "KV memory at the shortest prompt")]
    if dep.max_running is not None:
        caps.append((Quantity.exact(dep.max_running, "req"), "the engine's max running requests"))
    if concurrency is not None:
        caps.append((Quantity.exact(concurrency, "req"), "the client's concurrency"))
    q, why = min(caps, key=lambda c: c[0].value)
    if q.value < 1:
        raise SpecError(f"{source}: one request of {shortest:,} tokens does not fit in KV "
                        "memory under this layout")
    return q, why


def run_limits(run: Run, model: ModelArch, hw: HardwareSpec, dep: Deployment, bounds: _Bounds,
               reserve: Quantity | None, concurrency: int | None
               ) -> tuple[list[Item], Quantity, str]:
    """Lower bounds on the run's duration under ``dep`` at ``concurrency`` (untagged)."""
    lengths = run.lengths()
    batch, why = _batch_cap(model, hw, dep, concurrency, min(p for p, _ in lengths), reserve,
                            run.source)
    groups: dict[tuple[int, int], int] = {}
    for k in lengths:
        groups[k] = groups.get(k, 0) + 1
    works = [(bounds.work(p, o, batch), n) for (p, o), n in groups.items()]
    limits = [
        Item("compute", "compute", qsum((w.compute * n for w, n in works), "s")
             .as_bound("lower")),
        Item("hbm", "HBM", qsum((w.hbm * n for w, n in works), "s")),
        Item("interconnect", "interconnect", qsum((w.link * n for w, n in works), "s")
             .as_bound("lower")),
    ]
    if concurrency is not None:
        lat = qsum((bounds.latency(p, o) * n for (p, o), n in groups.items()), "s")
        limits.append(Item("concurrency", "concurrency",
                           lat / Quantity.exact(concurrency, "")))
    return limits, batch, why


def qps_bound(run: Run, model: ModelArch, hw: HardwareSpec, dep: Deployment, bounds: _Bounds,
              reserve: Quantity | None, concurrency: int | None) -> Quantity:
    """Upper bound on the run's requests/s had it been served under ``dep``."""
    limits, _, _ = run_limits(run, model, hw, dep, bounds, reserve, concurrency)
    q = Quantity.exact(run.completed, "req") / qmax(*(it.q for it in limits)).as_bound("lower")
    if not run.per_request:
        q = q.relying_on(Quantity.assumed(1, "", f"bench:{run.source}#mean lengths"))
    return q


def _s(q: Quantity) -> str:
    v = q.value
    return f"{v:,.0f}" if v >= 100 else f"{v:.3g}"


def analyze(run: Run, model: ModelArch, hw: HardwareSpec, dep: Deployment, bounds: _Bounds,
            reserve: Quantity | None = None, samples: list[Sample] | None = None
            ) -> PointReport:
    prompt, output = run.median_lengths()
    mean_only = None if run.per_request else Quantity.assumed(
        1, "", f"bench:{run.source}#mean lengths",)

    def tag(q: Quantity) -> Quantity:
        return q if mean_only is None else q.relying_on(mean_only)

    limits, batch, why = run_limits(run, model, hw, dep, bounds, reserve, run.max_concurrency)
    limits = [replace(it, q=tag(it.q)) for it in limits]
    duration = qmax(*(it.q for it in limits)).as_bound("lower")
    limiter = max(limits, key=lambda it: it.q.value).label

    parts = " / ".join(f"{it.label} {_s(it.q)}" for it in limits)
    qps_note = (f"duration ≥ max({parts} s); {limiter}-bound; decode weight reads shared by "
                f"≤ {int(batch.value)} sequences ({why})")
    rows = [
        Row("qps", "requests/s", run.completed / run.duration_s, "completed / duration",
            Quantity.exact(run.completed, "req") / duration, qps_note),
        Row("output_tps", "output tokens/s", run.output_tokens / run.duration_s,
            "total_output_tokens / duration",
            Quantity.exact(run.output_tokens, "token") / duration),
    ]
    ttft_ms, tpot_ms = run.stat("median_ttft_ms"), run.stat("median_tpot_ms")
    rows.append(Row("ttft", "TTFT, median", ttft_ms, "median_ttft_ms",
                    tag(bounds.prefill(prompt).to("ms", 1e3)),
                    f"bound for one {prompt:,}-token prompt on an idle replica"))
    if output > 1:
        rows.append(Row("tpot", "TPOT, median", tpot_ms, "median_tpot_ms",
                        tag(bounds.decode(prompt).to("ms", 1e3)),
                        f"bound for one decode step at batch 1, context {prompt:,}"))

    pr = PointReport(run, prompt, output, rows, limits, limiter, batch_cap=batch, batch_why=why)
    f = pr.findings
    if run.failed:
        f.append(f"{run.failed} requests failed; the bounds cover the {run.completed} that "
                 "completed")
    if not run.per_request:
        f.append(f"no per-request data (save with --save-detailed): every request is assumed "
                 f"to have the mean lengths, {prompt:,} in and {output:,} out")
    if run.request_rate is not None:
        f.append(f"offered load {run.request_rate:g} requests/s: below the bound, the client "
                 "rather than the server limits throughput")
    for row in rows:
        if row.measured is None:
            f.append(f"{row.label}: not in the result ({row.field})")
        elif row.efficiency is None:
            f.append(f"{row.label}: measured beats its bound {row.bound.format()}: prefix-cache "
                     "hits, speculative decoding, or a spec, layout or launch command that does "
                     "not describe the server")
    if run.requests is not None:
        n = len(run.requests)
        fast_ttft = sum(r.ttft_s < bounds.prefill(r.prompt).value * (1 - _SLACK)
                        for r in run.requests)
        fast_tpot = sum(r.tpot_s is not None
                        and r.tpot_s < bounds.decode(r.prompt).value * (1 - _SLACK)
                        for r in run.requests)
        if fast_ttft:
            f.append(f"{fast_ttft} of {n} requests had a TTFT below their own bound: "
                     "prefix-cache hits, or a spec, layout or launch command that does not "
                     "describe the server")
        if fast_tpot:
            f.append(f"{fast_tpot} of {n} requests had a TPOT below their own bound: "
                     "speculative decoding, or a spec, layout or launch command that does not "
                     "describe the server")
    if samples is not None:
        _server(pr, bounds, samples)
    return pr


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%" if x < 0.1 else f"{100 * x:.0f}%"


def _server(pr: PointReport, bounds: _Bounds, samples: list[Sample]) -> None:
    """Attach what the server measured over the run, and what follows from it."""
    run, f = pr.run, pr.findings
    if run.start_unix is None or run.end_unix is None:
        f.append("the result has no benchmark_start_time_unix / benchmark_end_time_unix: "
                 "server metrics not used for this run")
        return
    st = server_stats(samples, run.start_unix, run.end_unix)
    if st is None:
        f.append("the metrics samples do not cover this run's window: server metrics not "
                 "used for this run")
        return
    pr.server = st
    lines = pr.server_lines
    if st.mean_decode_batch is not None:
        line = (f"mean decode batch {st.mean_decode_batch:.1f} over "
                f"{int(st.decode_passes):,} decode steps")
        if st.mean_decode_context is not None:
            line += f"; mean decode context {st.mean_decode_context:,.0f} tokens"
        lines.append(line)
    gauges = []
    if st.mean_running is not None:
        gauges.append(f"running requests mean {st.mean_running:.1f}, peak "
                      f"{st.peak_running:.0f}")
    if st.peak_queue is not None:
        gauges.append(f"peak queue {st.peak_queue:.0f}")
    if st.peak_kv_usage is not None:
        gauges.append(f"peak KV usage {_pct(st.peak_kv_usage)}")
    if gauges:
        lines.append("; ".join(gauges))
    if st.mean_queue_s is not None:
        line = f"mean queue time {st.mean_queue_s * 1e3:.3g} ms"
        if st.queue_share_of_ttft is not None:
            line += f"; queueing is {_pct(st.queue_share_of_ttft)} of server-side TTFT"
        lines.append(line)
    if st.scheduler_shares:
        top = list(st.scheduler_shares.items())[:4]
        lines.append("scheduler loop time: " + ", ".join(f"{k} {_pct(v)}" for k, v in top))

    if st.requests is not None and st.requests > run.completed + run.failed:
        f.append(f"the server finished {st.requests:.0f} requests during the run, the "
                 f"benchmark {run.completed + run.failed}: other traffic shared the server, so "
                 "its metrics are not this run's alone")
    if st.decode_passes_no_graph:
        f.append(f"{st.decode_passes_no_graph:.0f} of {st.decode_passes:.0f} decode steps ran "
                 "without a CUDA graph: the batch exceeded the captured sizes "
                 "(--cuda-graph-max-bs)")
    if st.cached_tokens and st.prompt_tokens:
        f.append(f"{_pct(st.cached_tokens / st.prompt_tokens)} of prompt tokens came from the "
                 "prefix cache: the bounds assume none did")
    if st.retracted:
        f.append(f"{st.retracted:.0f} requests were retracted: KV memory ran out while "
                 "decoding")
    f.extend(st.problems)
    if st.missing:
        f.append("not in the metrics (SGLang v0.5.23 expected): " + ", ".join(st.missing))

    tpot = run.stat("median_tpot_ms")
    if st.mean_decode_batch is not None and st.mean_decode_batch >= 0.5 and pr.output > 1:
        b = max(round(st.mean_decode_batch), 1)
        ctx = round(st.mean_decode_context) if st.mean_decode_context else pr.prompt
        measured = Quantity.assumed(b, "seq", "metrics:mean decode batch")
        bound = bounds.decode_at(b, ctx).to("ms", 1e3).relying_on(measured)
        pr.rows.append(Row(
            "tpot_batch", "TPOT vs measured batch", tpot, "median_tpot_ms", bound,
            f"bound for one decode step at the server's mean batch {b}, context {ctx:,}; "
            "the batch varies, so a reference rather than a strict bound"))


def _order(p: PointReport):
    """Scenario (lengths to within a factor of about 1.4), then load."""
    r = p.run
    return (round(math.log2(p.prompt)), round(math.log2(max(p.output, 1))),
            r.max_concurrency or math.inf, r.request_rate or math.inf, r.source)


def ingest_report(runs: list[Run], model: ModelArch, hw: HardwareSpec, dep: Deployment, *,
                  chunk: int | None = None, reserve: Quantity | None = None,
                  samples: list[Sample] | None = None, launch: list[str] | None = None,
                  rebuild=None) -> IngestReport:
    if dep.mtp:
        raise SpecError("benchmarks of a server with MTP are not modelled yet: the bounds "
                        "assume one token per decode step")
    if dep.parallel.attn_dp > 1:
        raise SpecError("latency and throughput bounds under attention DP are not modelled yet")
    dep.validate(model)
    builder = GraphBuilder(model, dep.parallel, layout=dep.layout)
    bounds = _Bounds(builder, hw, chunk)
    points = sorted((analyze(r, model, hw, dep, bounds, reserve, samples) for r in runs),
                    key=_order)
    from .advise import advise
    for p in points:
        p.advice = advise(p, model, hw, dep, reserve, chunk, launch, rebuild)
        # Raising the load is moot where the same scenario was measured at a higher one.
        if any(q.run.max_concurrency and p.run.max_concurrency
               and q.run.max_concurrency > p.run.max_concurrency
               and _order(q)[:2] == _order(p)[:2] for q in points):
            p.advice = [a for a in p.advice if a.rule != "raise_load"]
    par = dep.parallel
    rep = IngestReport(model.name, hw.name, {
        "tp": par.tp, "ep": par.ep, "kv_layout": dep.layout.name,
        "max_running": dep.max_running, "chunk": chunk,
        "reserve_gb": None if reserve is None else round(reserve.value / 1e9, 3),
        "points": len(points)}, points)
    if hw.weakest_trust.name in ("THIRD_PARTY", "USER"):
        rep.notes.append(f"{hw.display}: some spec values are not vendor-published; bounds are "
                         f"conditional on them (rooflinebound hw {hw.name})")
    rep.notes.append("bounds assume datasheet peak rates, perfect overlap of compute, HBM and "
                     "interconnect, and count only compulsory HBM traffic (weights, KV); "
                     "each operator computes in its storage dtype (docs/assumptions.md)")
    rep.notes.append("prompt and output lengths are the client's token counts; measured times "
                     "include the client, network and HTTP overhead")
    if samples is not None:
        rep.notes.append("server metrics are SGLang's, measured over each run's window (client "
                         "clock: run the scraper on the benchmark host); with mixed prefill-decode "
                         "steps (--enable-mixed-chunk) the mean decode batch is overstated")
    return rep
