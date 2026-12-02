"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata

from . import __version__
from .bench import load_runs
from .bounds import BoundsReport, PassBound, bounds_report
from .calibrate import Point, deployment_key, efficiency, save
from .capacity import Targets
from .engines import LaunchConfig, parse_sglang
from .i18n import LANGS, t
from .ingest import IngestReport, ingest_report
from .memory import Deployment, MemoryReport, memory_report
from .metrics import load_samples, scrape
from .parallel import Parallel
from .quantity import Quantity, Trust
from .roofline import roofline_html
from .spec import SpecError, list_hardware, list_models, load_hardware, load_model

# Display units for hardware fields: (unit label, scale from base units).
_HW_DISPLAY = {
    "mem_capacity": ("GiB", 2**-30),
    "mem_bw": ("GB/s", 1e-9),
    "tflops_bf16": ("TFLOP/s", 1e-12),
    "tflops_fp8": ("TFLOP/s", 1e-12),
    "tflops_fp4": ("TFLOP/s", 1e-12),
    "link_bw": ("GB/s", 1e-9),
    "devices_per_node": ("device", 1),
}


def _cmd_hw(args: argparse.Namespace) -> int:
    if args.list:
        for name in list_hardware():
            print(name)
        return 0
    spec = load_hardware(args.name)
    if args.json:
        out = {
            "name": spec.name,
            "display": spec.display,
            "fields": {
                k: {**f.quantity.to_dict(), "note": f.note, "disputed": f.disputed}
                for k, f in spec.fields.items()
            },
        }
        json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return 0

    print(f"{spec.display}  ({spec.path})")
    for key, f in spec.fields.items():
        unit, scale = _HW_DISPLAY[key]
        shown = f.quantity.to(unit, scale)
        flag = "  DISPUTED" if f.disputed else ""
        print(f"  {key:<17} {shown.format():<32} {f.quantity.trust.name}{flag}")
    if spec.weakest_trust >= Trust.THIRD_PARTY:
        print("\nNote: some values are not vendor-published. Every bound computed on this "
              "spec is conditional on them.")
    for key in spec.disputed_fields:
        print(f"Disputed {key}: {spec.fields[key].note}")
    return 0


# Display units for report quantities, by base unit.
_DISPLAY = {"B": ("GB", 1e-9), "B/req": ("GB/req", 1e-9), "req/s": ("req/s", 1)}

_SECTIONS = {
    "model": "Model  (EXACT: arithmetic on the published config)",
    "per_gpu": "Per GPU  ({layout})",
    "bounds": "Bounds  (no assumptions)",
    "assumed": "Under your assumptions",
    "decode": "Decode at context {context}  (bounds; their assumptions are under Notes)",
    "mtp": "MTP decode  (tokens per step and TPOT rest on your acceptance rates)",
    "prefill": "Prefill  (bounds; their assumptions are under Notes)",
    "capacity": "Sustained capacity, SLA and fleet  (any schedule; assumptions under Notes)",
    "estimate": "Estimates  (ESTIMATE: bound divided by your measured efficiency)",
}


def _show(q: Quantity) -> str:
    unit, scale = _DISPLAY.get(str(q.unit), (None, 1))
    return (q.to(unit, scale) if unit else q).format()


def _width(s: str) -> int:
    """Terminal columns: CJK characters take two."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(width - _width(s), 0)


def _render(r: MemoryReport | BoundsReport, lang: str = "en") -> None:
    i = r.inputs
    layout = f"TP{i['tp']} PP{i.get('pp', 1)} EP{i['ep']}"
    if i.get("attn_dp"):
        layout += f" attnDP{i['attn_dp']}"
    fmt = {"layout": layout,
           "context": f"{i['context']:,}" if i.get("context") is not None else "-"}
    print(f"{r.model} {t('on', lang)} {r.hardware}")
    sep = "：" if lang == "zh" else ": "
    print(t("Inputs", lang) + sep + ", ".join(f"{k}={v}" for k, v in i.items() if v is not None))
    for sec, items in r.items.items():
        if not items:
            continue
        print(f"\n{t(_SECTIONS[sec], lang).format(**fmt)}")
        for it in items:
            line = f"  {_pad(t(it.label, lang), 48)} {_show(it.q)}"
            if it.size is not None:
                line = f"{_pad(line, 86)} {_show(it.size)}"
            print(line + (f"   -- {t(it.note, lang)}" if it.note and sec != "model" else ""))
    if r.missing:
        print(f"\n{t('Not computed', lang)}")
        for m in r.missing:
            print(f"  - {t(m, lang)}")
    if r.notes:
        print(f"\n{t('Notes', lang)}")
        for n in r.notes:
            print(f"  - {t(n, lang)}")


_LAUNCH_FIELDS = (("tp", "tp"), ("ep", "ep"), ("pp", "pp"), ("attn_dp", "attn_dp"),
                  ("page_size", "page_size"), ("chunk", "chunk"), ("mtp_draft", "draft"))


def _resolve(args: argparse.Namespace, model, hw) -> tuple[Deployment, dict, LaunchConfig | None]:
    """Deployment from CLI flags, or from a launch command given after ``--``.

    A flag given on both sides must agree: nothing is silently overridden.
    """
    launch = parse_sglang(args.launch, model, hw) if args.launch else None
    v = {"tp": args.tp, "ep": args.ep, "pp": getattr(args, "pp", None),
         "attn_dp": args.attn_dp,
         "page_size": args.page_size, "chunk": getattr(args, "chunk", None),
         "mtp_draft": getattr(args, "mtp_draft", None)}
    layout = max_running = reserve = None
    language_only = False
    dp_lm_head = args.dp_lm_head
    if launch is not None:
        for arg, attr in _LAUNCH_FIELDS:
            mine, theirs = v[arg], getattr(launch, attr)
            if mine is not None and theirs is not None and mine != theirs:
                flag = "--" + arg.replace("_", "-")
                raise SpecError(f"{flag} {mine} conflicts with the launch command ({theirs})")
            if mine is None:
                v[arg] = theirs
        if args.kv_dtype or args.index_kv_dtype:
            raise SpecError("--kv-dtype / --index-kv-dtype come from the launch command; "
                            "drop them")
        layout, max_running, reserve = launch.layout, launch.max_running, launch.reserve
        language_only = launch.language_only
        dp_lm_head = dp_lm_head or launch.dp_lm_head
    if args.reserve_gb is not None:
        if reserve is not None:
            raise SpecError("--reserve-gb conflicts with --mem-fraction-static in the launch "
                            "command")
        reserve = Quantity.assumed(args.reserve_gb * 1e9, "B", "user:--reserve-gb")
    draft = v["mtp_draft"] or 0
    mtp = draft > 0 or bool(getattr(args, "mtp", False))
    par = Parallel(v["tp"] or 1, v["pp"] or 1, v["ep"] or 1, v["attn_dp"] or 1, dp_lm_head)
    dep = Deployment(par, mtp,
                     args.kv_dtype or "bf16", args.index_kv_dtype or "bf16",
                     v["page_size"] or 1, kv_layout=layout, max_running=max_running,
                     language_only=language_only)
    if launch is not None and launch.context_length:
        for name in ("context", "prompt"):
            n = getattr(args, name, None)
            if n is not None and n > launch.context_length:
                raise SpecError(f"--{name} {n:,} exceeds the server's --context-length "
                                f"{launch.context_length:,}")
    return dep, {"reserve": reserve, "chunk": v["chunk"], "draft": draft}, launch


def _launch_notes(r: MemoryReport | BoundsReport | IngestReport,
                  launch: LaunchConfig | None) -> None:
    if launch is None:
        return
    r.inputs = {"engine": launch.engine, **r.inputs}
    r.notes += [f"launch: {n}" for n in launch.notes]
    if launch.ignored:
        r.notes.append("launch flags with no effect on these figures: "
                       + " ".join(launch.ignored))
    if launch.unrecognised:
        r.notes.append("launch flags not recognised (check they do not change memory or "
                       "speed): " + " ".join(launch.unrecognised))


def _emit(r, args) -> None:
    if args.json:
        json.dump(r.to_dict(), sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        _render(r, args.lang)


def _cmd_memory(args: argparse.Namespace) -> int:
    if args.list_models:
        for name in list_models():
            print(name)
        return 0
    model = load_model(args.model)
    hw = load_hardware(args.hw)
    dep, extra, launch = _resolve(args, model, hw)
    r = memory_report(model, hw, dep, context=args.context, reserve=extra["reserve"])
    _launch_notes(r, launch)
    _emit(r, args)
    return 0


def _render_ops(title: str, b: PassBound, hw) -> None:
    """Per-operator table: where the time goes, at peak rates."""
    peaks = {d: hw.peak_flops(d).value for d in {o.dtype for o in b.ops}}
    bw = hw["mem_bw"].value
    print(f"\nOperators: {title}  (MLA {b.mla_mode}; times per pass at peak, expected routing)")
    print(f"  {'operator':<34} {'n':>3} {'GFLOP':>10} {'MB':>10} {'FLOP/B':>8} "
          f"{'t_comp us':>10} {'t_hbm us':>10}  bound")
    serial = 0.0
    for o in b.ops:
        f, m = o.count * o.flops, o.count * o.hbm_bytes()
        tc, tm = f / peaks[o.dtype], m / bw
        serial += max(tc, tm)
        ai = f"{f / m:8.1f}" if m else f"{'-':>8}"
        print(f"  {o.name:<34} {o.count:>3} {f / 1e9:>10.3f} {m / 1e6:>10.2f} {ai} "
              f"{tc * 1e6:>10.1f} {tm * 1e6:>10.1f}  {'compute' if tc > tm else 'HBM'}")
    print(f"  Σ per-operator max: {serial * 1e3:.3f} ms -- tighter, but only if operators "
          "never overlap; not a bound")


def _cmd_bounds(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    hw = load_hardware(args.hw)
    dep, extra, launch = _resolve(args, model, hw)
    accept = None
    if args.mtp_accept:
        try:
            accept = [float(x) for x in args.mtp_accept.split(",")]
        except ValueError:
            raise SpecError("--mtp-accept takes comma-separated rates, e.g. 0.8,0.6") from None
    targets = Targets(args.output, args.sla_tpot_ms, args.sla_ttft_ms, args.target_qps,
                      args.price_gpu_hour)
    r = bounds_report(model, hw, dep, context=args.context, batch=args.batch,
                      prompt=args.prompt, chunk=extra["chunk"], draft=extra["draft"],
                      accept=accept, reserve=extra["reserve"], strict=args.strict,
                      targets=targets, estimate=args.estimate)
    _launch_notes(r, launch)
    _emit(r, args)
    if args.ops and not args.json:
        for title, b in r.tables.items():
            _render_ops(title, b, hw)
    if args.roofline_out:
        page = roofline_html(model.name, hw, r.tables, [t(n, args.lang) for n in r.notes],
                             args.lang)
        with open(args.roofline_out, "w", encoding="utf-8", newline="\n") as f:
            f.write(page)
        print(f"\nroofline chart: {args.roofline_out}", file=sys.stderr)
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    hw = load_hardware(args.hw)
    dep, extra, launch = _resolve(args, model, hw)
    if (args.measured_tpot_ms is None) == (args.measured_ttft_ms is None):
        raise SpecError("give one measurement: --measured-tpot-ms (with --batch and --context) "
                        "or --measured-ttft-ms (with --prompt)")
    key = deployment_key(model.name, hw.name, dep.layout.name, dep.parallel.tp, dep.parallel.ep)
    if args.measured_tpot_ms is not None:
        if args.batch is None or args.context is None:
            raise SpecError("--measured-tpot-ms needs the --batch and --context it was taken at")
        r = bounds_report(model, hw, dep, context=args.context, batch=args.batch, compare=False)
        bound = r.get("tpot_b1" if args.batch == 1 else "tpot_batch")
        measured = args.measured_tpot_ms
        point = Point("decode", 0.0, measured, bound.value, batch=args.batch,
                      context=args.context)
    else:
        if args.prompt is None:
            raise SpecError("--measured-ttft-ms needs the --prompt it was taken at")
        r = bounds_report(model, hw, dep, prompt=args.prompt, chunk=extra["chunk"],
                          compare=False)
        bound = r.get("ttft")
        measured = args.measured_ttft_ms
        point = Point("prefill", 0.0, measured, bound.value, prompt=args.prompt,
                      chunk=extra["chunk"])
    eff = efficiency(bound.value / 1e3, measured / 1e3)  # both in ms
    point = Point(**{**point.__dict__, "efficiency": eff})
    print(f"deployment: {key}")
    print(f"{point.kind} at {point.conditions}: measured {measured:g} ms, "
          f"bound {bound.format()}")
    print(f"efficiency = bound / measured = {eff:.3f}")
    if args.save:
        path = save(key, point)
        print(f"saved to {path} (local only; use bounds --estimate)")
    else:
        print("not saved; add --save to keep it for bounds --estimate")
    return 0


def _measured(v: float | None, unit: str) -> str:
    if v is None:
        return "-"
    return f"{v:,.0f} {unit}" if v >= 1000 else f"{v:.4g} {unit}"


def _eff(e: float | None) -> str:
    return "-" if e is None else f"{e:.2f}"


def _render_ingest(r: IngestReport, lang: str) -> None:
    i = r.inputs
    print(f"{r.model} {t('on', lang)} {r.hardware}")
    sep = "：" if lang == "zh" else ": "
    print(t("Inputs", lang) + sep + ", ".join(f"{k}={v}" for k, v in i.items() if v is not None))
    print("\n" + t("Benchmark points  (measured against bounds; efficiency = the fraction of "
                   "the bound the run reached)", lang))
    for n, p in enumerate(r.points, 1):
        run = p.run
        load = [f"concurrency {run.max_concurrency}" if run.max_concurrency
                else "concurrency unlimited"]
        if run.request_rate is not None:
            load.append(f"{run.request_rate:g} requests/s offered")
        load += [f"{run.completed:,} completed", f"median {p.prompt:,} in and {p.output:,} out"]
        print(f"\n[{n}] {run.source}")
        print("    " + t("; ".join(load), lang))
        for row in p.rows:
            meas = f"{t('measured', lang)} {_measured(row.measured, str(row.bound.unit))}"
            eff = f"{t('efficiency', lang)} {_eff(row.efficiency)}"
            print(f"    {_pad(t(row.label, lang), 23)} {_pad(meas, 26)} "
                  f"{_pad(_show(row.bound), 30)} {eff}")
            if row.note:
                print(f"      -- {t(row.note, lang)}")
        if p.server_lines:
            print("    " + t("server (SGLang /metrics, measured):", lang))
            for line in p.server_lines:
                print(f"      {t(line, lang)}")
        for f in p.findings:
            print(f"    ! {t(f, lang)}")
        for a in p.advice:
            print(f"    => {t('suggestion', lang)} [HEURISTIC]: {t(a.title, lang)}")
            print(f"       {t('change', lang)}{sep}{t(a.change, lang)}")
            print(f"       {t('because', lang)}{sep}" + "; ".join(t(e, lang) for e in a.evidence))
            for pr in a.predictions:
                print(f"       {t('predicted', lang)}{sep}{t(pr.label, lang)} "
                      f"{_show(pr.before)} → {_show(pr.after)}")
            if a.note:
                print(f"       {t('note', lang)}{sep}{t(a.note, lang)}")

    print("\n" + t("Summary  (efficiency per point)", lang))
    server = any(p.server is not None for p in r.points)
    head = ["#", "concurrency", "prompt/output", "requests/s", "TTFT", "TPOT", "limited by"]
    if server:
        head[6:6] = ["TPOT vs batch", "decode batch"]
    rows = []
    for n, p in enumerate(r.points, 1):
        effs = {row.key: _eff(row.efficiency) for row in p.rows}
        row = [str(n), str(p.run.max_concurrency or "-"), f"{p.prompt}/{p.output}",
               effs["qps"], effs["ttft"], effs.get("tpot", "-"), t(p.limiter, lang)]
        if server:
            mb = p.server.mean_decode_batch if p.server else None
            row[6:6] = [effs.get("tpot_batch", "-"), "-" if mb is None else f"{mb:.1f}"]
        rows.append(row)
    head = [t(h, lang) for h in head]
    widths = [max(_width(x) for x in col) for col in zip(head, *rows, strict=True)]
    for line in [head, *rows]:
        print("  " + "  ".join(_pad(x, w) for x, w in zip(line, widths, strict=True)))
    if r.notes:
        print(f"\n{t('Notes', lang)}")
        for note in r.notes:
            print(f"  - {t(note, lang)}")


def _save_ingest_calibrations(r: IngestReport, model, hw, dep, chunk: int | None) -> None:
    """Concurrency-1 points with per-request data become calibrations."""
    key = deployment_key(model.name, hw.name, dep.layout.name, dep.parallel.tp,
                         dep.parallel.ep)
    saved = 0
    for p in r.points:
        if p.run.max_concurrency != 1 or not p.run.per_request:
            continue
        for kind, row_key in (("prefill", "ttft"), ("decode", "tpot")):
            try:
                row = p.get(row_key)
            except StopIteration:
                continue
            if row.efficiency is None:
                continue
            point = (Point("decode", row.efficiency, row.measured, row.bound.value, batch=1,
                           context=p.prompt) if kind == "decode" else
                     Point("prefill", row.efficiency, row.measured, row.bound.value,
                           prompt=p.prompt, chunk=chunk))
            path = save(key, point)
            saved += 1
            print(f"saved {kind} efficiency {row.efficiency:.3f} at {point.conditions} "
                  f"({p.run.source})", file=sys.stderr)
    if saved:
        print(f"calibrations: {path} (local only; use bounds --estimate)", file=sys.stderr)
    else:
        print("no calibration saved: needs a concurrency-1 point saved with --save-detailed "
              "whose measurements do not beat their bounds", file=sys.stderr)


def _cmd_ingest(args: argparse.Namespace) -> int:
    model = load_model(args.model)
    hw = load_hardware(args.hw)
    dep, extra, launch = _resolve(args, model, hw)
    runs = load_runs(args.results)
    samples = load_samples(args.metrics) if args.metrics else None
    def rebuild(tokens: list[str]):
        ns = argparse.Namespace(**vars(args))
        ns.launch = tokens
        d, ex, _ = _resolve(ns, model, hw)
        return d, ex["reserve"]

    r = ingest_report(runs, model, hw, dep, chunk=extra["chunk"], reserve=extra["reserve"],
                      samples=samples, launch=args.launch or None,
                      rebuild=rebuild if args.launch else None)
    _launch_notes(r, launch)
    if args.json:
        json.dump(r.to_dict(), sys.stdout, ensure_ascii=False, indent=2)
        print()
    else:
        _render_ingest(r, args.lang)
    if args.save_calibration:
        _save_ingest_calibrations(r, model, hw, dep, extra["chunk"])
    return 0


def _cmd_scrape(args: argparse.Namespace) -> int:
    from pathlib import Path
    url = args.url.rstrip("/")
    if not url.endswith("/metrics"):
        url += "/metrics"
    print(f"scraping {url} every {args.interval:g} s into {args.out}; Ctrl-C to stop",
          file=sys.stderr)
    n = scrape(url, Path(args.out), args.interval, args.duration)
    print(f"{n} samples written to {args.out}", file=sys.stderr)
    return 0 if n else 1


def _deployment_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default=None, help="bundled name or path to a config.json")
    p.add_argument("--hw", default=None, help="bundled name or path to a .toml spec")
    p.add_argument("--tp", type=int, help="tensor parallel size (default 1)")
    p.add_argument("--ep", type=int, help="1, or equal to --tp (default 1)")
    p.add_argument("--attn-dp", type=int,
                   help="data-parallel attention groups inside the TP group (SGLang "
                        "--attn-dp-size; default 1); memory only")
    p.add_argument("--dp-lm-head", action="store_true",
                   help="with --attn-dp: lm_head split over attention TP (SGLang "
                        "--enable-dp-lm-head)")
    p.add_argument("--kv-dtype", choices=["bf16", "fp16", "fp8"],
                   help="uniform KV layout: every cached element at this width (default bf16)")
    p.add_argument("--index-kv-dtype", choices=["bf16", "fp16", "fp8"],
                   help="width of cached DSA indexer keys (default bf16)")
    p.add_argument("--page-size", type=int, help="KV allocation unit, tokens (default 1)")
    p.add_argument("--reserve-gb", type=float,
                   help="ASSUMED runtime memory per GPU besides weights and KV")
    p.add_argument("--json", action="store_true", help="machine-readable output (English)")
    p.add_argument("--lang", choices=LANGS, default="en", help="report language")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rooflinebound",
        description="Provable lower bounds and clearly-labelled estimates for LLM inference.",
        epilog="memory and bounds accept an SGLang launch command after a bare --, e.g. "
               "rooflinebound bounds --model glm-5.3 --hw h20-3e --context 32768 -- "
               "sglang serve --tp 8 --kv-cache-dtype fp8_e4m3 ...",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    hw = sub.add_parser("hw", help="show an accelerator spec and where each value comes from")
    hw.add_argument("name", nargs="?", help="bundled name or path to a .toml spec")
    hw.add_argument("--list", action="store_true", help="list bundled specs")
    hw.add_argument("--json", action="store_true")
    hw.set_defaults(func=_cmd_hw)

    mem = sub.add_parser("memory", help="weights, KV cache and what fits, per GPU")
    _deployment_args(mem)
    mem.add_argument("--list-models", action="store_true")
    mem.add_argument("--pp", type=int, help="pipeline parallel size (default 1)")
    mem.add_argument("--mtp", action="store_true", help="load and cache the MTP layers")
    mem.add_argument("--context", type=int, help="tokens one request keeps in KV")
    mem.set_defaults(func=_cmd_memory)

    bd = sub.add_parser("bounds", help="TTFT, TPOT and throughput bounds for one replica")
    _deployment_args(bd)
    bd.add_argument("--context", type=int, help="decode: tokens each sequence holds in KV")
    bd.add_argument("--batch", type=int, help="decode: sequences decoding together")
    bd.add_argument("--prompt", type=int, help="prefill: prompt tokens of one request")
    bd.add_argument("--chunk", type=int, help="prefill: chunk size (default: whole prompt)")
    bd.add_argument("--mtp-draft", type=int, help="MTP draft tokens per step")
    bd.add_argument("--mtp-accept", help="ASSUMED acceptance rate per draft token, e.g. 0.8,0.6")
    bd.add_argument("--output", type=int, help="output tokens per request (with --prompt): "
                    "sustained requests/s, fleet size, cost")
    bd.add_argument("--sla-tpot-ms", type=float, help="target time per output token")
    bd.add_argument("--sla-ttft-ms", type=float, help="target time to first token")
    bd.add_argument("--target-qps", type=float, help="requests/s the fleet must serve")
    bd.add_argument("--price-gpu-hour", type=float, help="USD per GPU-hour, for cost")
    bd.add_argument("--ops", action="store_true", help="print the per-operator tables")
    bd.add_argument("--roofline-out", metavar="PATH",
                    help="write a roofline chart of every pass as a self-contained HTML file")
    bd.add_argument("--strict", action="store_true",
                    help="every operator at the fastest tensor rate: bounds that hold whatever "
                         "precision an implementation computes in")
    bd.add_argument("--estimate", action="store_true",
                    help="add ESTIMATEs: bounds divided by the efficiency stored by calibrate")
    bd.set_defaults(func=_cmd_bounds)

    cal = sub.add_parser("calibrate", help="efficiency = bound / your measurement, saved "
                         "locally for bounds --estimate")
    _deployment_args(cal)
    cal.add_argument("--measured-tpot-ms", type=float, help="a measured time per output token")
    cal.add_argument("--batch", type=int, help="sequences decoding when TPOT was measured")
    cal.add_argument("--context", type=int, help="tokens each sequence held when measured")
    cal.add_argument("--measured-ttft-ms", type=float,
                     help="a measured time to first token, one request on an idle server")
    cal.add_argument("--prompt", type=int, help="prompt tokens of the TTFT measurement")
    cal.add_argument("--chunk", type=int, help="prefill chunk size of the server")
    cal.add_argument("--save", action="store_true", help="store the result locally")
    cal.set_defaults(func=_cmd_calibrate)

    ing = sub.add_parser("ingest", help="set benchmark results against their bounds: "
                         "efficiency per point and what limits it")
    _deployment_args(ing)
    ing.add_argument("results", nargs="+", metavar="RESULT",
                     help="vllm bench serve --save-result files (.json or .jsonl), or "
                          "directories to search for them")
    ing.add_argument("--chunk", type=int, help="prefill chunk size of the server")
    ing.add_argument("--save-calibration", action="store_true",
                     help="store the efficiencies of concurrency-1 points locally, for "
                          "bounds --estimate")
    ing.add_argument("--metrics", metavar="FILE",
                     help="SGLang /metrics samples written by rooflinebound scrape during the "
                          "benchmark: adds what the server measured")
    ing.set_defaults(func=_cmd_ingest)

    sc = sub.add_parser("scrape", help="sample an SGLang server's /metrics during a benchmark, "
                        "for ingest --metrics")
    sc.add_argument("url", help="server base URL or its /metrics URL, e.g. http://host:30000")
    sc.add_argument("--out", required=True, help="JSON Lines file to append samples to")
    sc.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    sc.add_argument("--duration", type=float, help="stop after this many seconds "
                    "(default: until Ctrl-C)")
    sc.set_defaults(func=_cmd_scrape)
    return p


def main(argv: list[str] | None = None) -> int:
    # Reports use ≤ ≥ ≈. A console renders them natively; piped output is UTF-8
    # rather than the platform's legacy code page.
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    launch: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, launch = argv[:i], argv[i + 1:]
    args = parser.parse_args(argv)
    args.launch = launch
    if launch and args.cmd not in ("memory", "bounds", "calibrate", "ingest"):
        parser.error(f"{args.cmd} does not take a launch command")
    if args.cmd == "hw" and not args.list and not args.name:
        parser.error("hw: give a spec name or --list")
    if args.cmd == "memory" and not args.list_models and not (args.model and args.hw):
        parser.error("memory: give --model and --hw")
    if args.cmd in ("bounds", "calibrate", "ingest") and not (args.model and args.hw):
        parser.error(f"{args.cmd}: give --model and --hw")
    try:
        return args.func(args)
    except SpecError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
