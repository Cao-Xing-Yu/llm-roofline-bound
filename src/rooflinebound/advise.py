"""Tuning advice: a measured signal, a concrete change, and the bounds before and after.

Every piece of advice names the evidence that triggered it, the change (a
launch flag, or the benchmark's own load), and what the tool computes the
change does to its bounds: the launch command is edited and parsed again, so
the "after" figures go through exactly the same model as the "before". Advice
is a heuristic: the rule that fires is a judgement, even when the predicted
figures are bounds. Nothing is advised without a prediction.

Rules so far:

1. **raise the load** -- throughput is bounded by the client's concurrency
   while KV memory and the engine would admit more;
2. **raise --max-running-requests** -- the engine's cap, not KV memory,
   limits the batch while the client keeps more requests in flight;
3. **more KV room** -- the server reports a nearly full KV pool or retracted
   requests: an fp8 KV cache, or a slightly larger --mem-fraction-static.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from .arch.model import ModelArch
from .memory import Deployment, memory_report
from .ops.graph import GraphBuilder
from .quantity import Quantity
from .spec.errors import SpecError
from .spec.hardware import HardwareSpec

__all__ = ["Advice", "Prediction", "advise", "flag_value", "set_flag"]

# Rebuild a deployment (and its runtime reserve) from an edited launch command.
Rebuild = Callable[[list[str]], tuple[Deployment, Quantity | None]]

KV_FULL = 0.95  # peak KV usage at or above which the pool counts as full
KV_ROOMY = 0.9  # below this, KV memory is not what limits the run
MEM_FRACTION_STEP = 0.02
MEM_FRACTION_MAX = 0.95


@dataclass(frozen=True)
class Prediction:
    label: str
    before: Quantity
    after: Quantity

    def to_dict(self) -> dict:
        return {"label": self.label, "before": self.before.to_dict(),
                "after": self.after.to_dict()}


@dataclass
class Advice:
    rule: str
    title: str
    change: str
    evidence: list[str] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    note: str | None = None

    def to_dict(self) -> dict:
        return {"rule": self.rule, "level": "HEURISTIC", "title": self.title,
                "change": self.change, "evidence": self.evidence,
                "predictions": [p.to_dict() for p in self.predictions], "note": self.note}


def flag_value(tokens: Sequence[str], flag: str) -> str | None:
    for i, tok in enumerate(tokens):
        if tok == flag:
            return tokens[i + 1] if i + 1 < len(tokens) else ""
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def set_flag(tokens: Sequence[str], flag: str, value: object) -> list[str]:
    """``tokens`` with ``flag`` set to ``value`` (replaced in place, or appended)."""
    out, i, found = [], 0, False
    while i < len(tokens):
        tok = tokens[i]
        if tok == flag:
            out += [flag, str(value)]
            i += 2
            found = True
            continue
        if tok.startswith(flag + "="):
            out.append(f"{flag}={value}")
            found = True
        else:
            out.append(tok)
        i += 1
    return out if found else out + [flag, str(value)]


def _kv_concurrency(model: ModelArch, hw: HardwareSpec, dep: Deployment,
                    reserve: Quantity | None, context: int) -> Quantity | None:
    mem = memory_report(model, hw, replace(dep, mtp=False), context=context, reserve=reserve)
    try:
        return mem.get("max_concurrency_assumed" if reserve is not None else "max_concurrency")
    except KeyError:
        return None


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def advise(pr, model: ModelArch, hw: HardwareSpec, dep: Deployment, reserve: Quantity | None,
           chunk: int | None, launch: list[str] | None = None,
           rebuild: Rebuild | None = None) -> list[Advice]:
    """Advice for one benchmark point (``pr``: an ingest PointReport)."""
    from .ingest import _Bounds, qps_bound

    run, st = pr.run, pr.server
    out: list[Advice] = []
    full = pr.prompt + pr.output  # a request's KV at the end of its decode
    here = _Bounds(GraphBuilder(model, dep.parallel, layout=dep.layout), hw, chunk)

    def qps(d: Deployment, r: Quantity | None, c: int | None,
            b: _Bounds | None = None) -> Quantity | None:
        if b is None:
            b = here if d.layout == dep.layout and d.parallel == dep.parallel else _Bounds(
                GraphBuilder(model, d.parallel, layout=d.layout), hw, chunk)
        try:
            return qps_bound(run, model, hw, d, b, r, c)
        except SpecError:
            return None

    kv_now = _kv_concurrency(model, hw, dep, reserve, full)
    kv_full_n = int(kv_now.value) if kv_now is not None else None

    # 1. The client's concurrency, not the server, bounds throughput.
    c = run.max_concurrency
    roomy = st is None or ((st.peak_queue or 0) == 0
                           and (st.peak_kv_usage is None or st.peak_kv_usage < KV_ROOMY))
    if (pr.limiter == "concurrency" and c is not None and roomy
            and pr.batch_why == "the client's concurrency"):
        caps = [x for x in (kv_full_n, dep.max_running) if x is not None]
        c2 = min([2 * c, *caps]) if caps else 2 * c
        if c2 > c:
            before, after = qps(dep, reserve, c), qps(dep, reserve, c2)
            if before is not None and after is not None:
                ev = [f"throughput is concurrency-bound at {c} requests in flight"]
                if kv_full_n is not None:
                    ev.append(f"KV memory admits {kv_full_n} requests of {full:,} tokens")
                if st is not None:
                    ev.append("no queueing and KV usage below "
                              f"{_pct(KV_ROOMY)} on the server")
                out.append(Advice(
                    "raise_load", "raise the load: the server has room for more requests",
                    f"benchmark concurrency {c} → {c2}", ev,
                    [Prediction("requests/s bound", before, after)],
                    "a higher bound is headroom, not a promise: measure it"))

    # 2. The engine's running-request cap, not KV memory, bounds the batch.
    m = dep.max_running
    if (m is not None and launch is not None and rebuild is not None and kv_full_n is not None
            and kv_full_n > m and (c is None or c > m)
            and (st is None or st.peak_running is None or st.peak_running >= m - 0.5)):
        m2 = kv_full_n if c is None else min(kv_full_n, c)
        try:
            dep2, res2 = rebuild(set_flag(launch, "--max-running-requests", m2))
        except SpecError:
            dep2 = None
        if dep2 is not None:
            before, after = qps(dep, reserve, c), qps(dep2, res2, c)
            if before is not None and after is not None:
                ev = [f"the engine runs at most {m} requests while the client keeps "
                      + ("an unlimited number" if c is None else str(c)) + " in flight",
                      f"KV memory admits {kv_full_n} requests of {full:,} tokens"]
                if st is not None and st.peak_running is not None:
                    ev.append(f"server: peak running {st.peak_running:.0f}, peak queue "
                              f"{st.peak_queue or 0:.0f}")
                out.append(Advice(
                    "raise_max_running", "let the engine run as many requests as KV memory holds",
                    f"--max-running-requests {m} → {m2}", ev,
                    [Prediction("requests/s bound", before, after)],
                    "watch for retracted requests after raising it"))

    # 3. The KV pool is full: make room.
    if (st is not None and launch is not None and rebuild is not None
            and ((st.peak_kv_usage or 0) >= KV_FULL or (st.retracted or 0) > 0)):
        ev = []
        if st.peak_kv_usage is not None:
            ev.append(f"server: peak KV usage {_pct(st.peak_kv_usage)}")
        if st.retracted:
            ev.append(f"server: {st.retracted:.0f} requests retracted")
        if st.peak_queue:
            ev.append(f"server: peak queue {st.peak_queue:.0f}")

        def option(rule: str, title: str, change: str, tokens: list[str],
                   note: str | None) -> None:
            try:
                dep2, res2 = rebuild(tokens)
            except SpecError:
                return
            k2 = _kv_concurrency(model, hw, dep2, res2, full)
            if kv_now is None or k2 is None or k2.value <= kv_now.value:
                return
            preds = [Prediction(f"requests of {full:,} tokens KV memory admits", kv_now, k2)]
            before, after = qps(dep, reserve, c), qps(dep2, res2, c)
            if before is not None and after is not None:
                preds.append(Prediction("requests/s bound", before, after))
            out.append(Advice(rule, title, change, list(ev), preds, note))

        kv = flag_value(launch, "--kv-cache-dtype")
        if kv in (None, "auto", "bf16", "bfloat16"):
            option("kv_fp8", "halve the KV cache: store it in fp8",
                   f"--kv-cache-dtype {kv or 'auto'} → fp8_e4m3",
                   set_flag(launch, "--kv-cache-dtype", "fp8_e4m3"),
                   "check accuracy on your evaluation set after the change")
        f = flag_value(launch, "--mem-fraction-static")
        if f is not None:
            try:
                f0 = float(f)
            except ValueError:
                f0 = math.nan
            f1 = round(min(f0 + MEM_FRACTION_STEP, MEM_FRACTION_MAX), 2)
            if math.isfinite(f0) and f1 > f0:
                option("mem_fraction", "give the KV pool more of the GPU memory",
                       f"--mem-fraction-static {f} → {f1:g}",
                       set_flag(launch, "--mem-fraction-static", f"{f1:g}"),
                       "the rest holds activations and CUDA graphs: raise it in small steps "
                       "and watch for out-of-memory errors")
    return out
