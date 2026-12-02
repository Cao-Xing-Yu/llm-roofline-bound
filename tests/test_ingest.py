"""Benchmark results against their bounds: parsing, the duration bound, findings, CLI."""

import json

import pytest
from test_memory import hw, toy

from rooflinebound import i18n
from rooflinebound.bench import load_runs
from rooflinebound.calibrate import _load
from rooflinebound.cli import main
from rooflinebound.ingest import _Bounds, ingest_report
from rooflinebound.memory import Deployment
from rooflinebound.ops.graph import GraphBuilder
from rooflinebound.quantity import Level
from rooflinebound.spec import SpecError

M, HW, DEP = toy(), hw(64 * 2**20), Deployment()


def result(prompts, outputs, *, duration=10.0, concurrency=1, rate="inf", ttft=0.05,
           itl=0.01, errors=None, detailed=True, ttft_ms=50.0, tpot_ms=10.0):
    """A vllm bench serve --save-result object (field names as vLLM writes them)."""
    errors = errors or [""] * len(prompts)
    ok = [i for i, e in enumerate(errors) if not e]
    d = {
        "date": "20260101-000000", "backend": "vllm", "model_id": "toy",
        "num_prompts": len(prompts), "request_rate": rate, "burstiness": 1.0,
        "max_concurrency": concurrency, "duration": duration, "completed": len(ok),
        "total_input_tokens": sum(prompts[i] for i in ok),
        "total_output_tokens": sum(outputs[i] for i in ok),
        "request_throughput": len(ok) / duration,
        "median_ttft_ms": ttft_ms, "mean_ttft_ms": ttft_ms, "median_tpot_ms": tpot_ms,
    }
    if detailed:
        d |= {
            "input_lens": list(prompts),
            "output_lens": [0 if errors[i] else o for i, o in enumerate(outputs)],
            "ttfts": [0.0 if errors[i] else ttft for i in range(len(prompts))],
            "itls": [[] if errors[i] else [itl] * (o - 1) for i, o in enumerate(outputs)],
            "errors": errors,
        }
    return d


def write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)


def report(tmp_path, *objs, dep=DEP, **kw):
    paths = [write(tmp_path, f"r{i}.json", o) for i, o in enumerate(objs)]
    return ingest_report(load_runs(paths), M, HW, dep, **kw)


# ----------------------------------------------------------------- parsing


def test_parse_detailed_drops_failed_requests(tmp_path):
    obj = result([64, 70, 80], [16, 16, 16], errors=["", "timeout", ""], concurrency=2)
    (run,) = load_runs([write(tmp_path, "a.json", obj)])
    assert run.completed == 2 and run.failed == 1 and run.per_request
    assert [r.prompt for r in run.requests] == [64, 80]
    assert run.requests[0].tpot_s == pytest.approx(0.01)
    assert run.max_concurrency == 2 and run.request_rate is None


def test_parse_aggregate_uses_mean_lengths(tmp_path):
    obj = result([60, 70], [10, 20], detailed=False, rate=2.5, concurrency=None)
    (run,) = load_runs([write(tmp_path, "a.json", obj)])
    assert not run.per_request and run.lengths() == [(65, 15), (65, 15)]
    assert run.request_rate == 2.5 and run.max_concurrency is None


def test_parse_jsonl_and_directories(tmp_path):
    lines = "\n".join(json.dumps(result([64], [8], concurrency=c)) for c in (1, 2)) + "\n"
    (tmp_path / "runs.jsonl").write_text(lines, encoding="utf-8")
    (tmp_path / "metrics.json").write_text('{"kv_usage": 0.5}', encoding="utf-8")
    runs = load_runs([str(tmp_path)])
    assert [r.max_concurrency for r in runs] == [1, 2]
    assert runs[0].source.endswith("runs.jsonl:1") and not runs[0].source.startswith("/")


def test_parse_rejects_what_it_cannot_read(tmp_path):
    with pytest.raises(SpecError, match="not a vllm bench serve result"):
        load_runs([write(tmp_path, "x.json", {"duration": 1})])
    with pytest.raises(SpecError, match="no such file"):
        load_runs([str(tmp_path / "missing.json")])
    with pytest.raises(SpecError, match="no vllm bench serve result"):
        (tmp_path / "d").mkdir()
        load_runs([str(tmp_path / "d")])
    bad = result([64, 64], [8, 8])
    bad["completed"] = 1
    with pytest.raises(SpecError, match="completed = 1"):
        load_runs([write(tmp_path, "y.json", bad)])


# ----------------------------------------------------------------- bounds


def test_duration_bound_is_max_of_resources_and_concurrency(tmp_path):
    prompts, outputs = [64, 64, 96, 96], [16, 16, 8, 8]
    r = report(tmp_path, result(prompts, outputs, concurrency=2))
    (p,) = r.points
    b = _Bounds(GraphBuilder(M, DEP.parallel, layout=DEP.layout), HW, None)
    lat = sum(b.prefill(x).value + (o - 1) * b.decode(x).value
              for x, o in zip(prompts, outputs, strict=True))
    limits = {it.key: it.q for it in p.limits}
    assert limits["concurrency"].value == pytest.approx(lat / 2)
    assert all(q.direction == "lower" for q in limits.values())
    longest = max(q.value for q in limits.values())
    qps = p.get("qps")
    assert qps.bound.direction == "upper" and qps.bound.level == Level.BOUND
    assert qps.bound.value == pytest.approx(4 / longest)
    assert qps.efficiency == pytest.approx((4 / 10.0) / qps.bound.value)
    assert p.get("output_tps").efficiency == pytest.approx(qps.efficiency)
    assert p.limiter in {it.label for it in p.limits}


def test_efficiency_of_latencies_and_measurements_that_beat_bounds(tmp_path):
    (p,) = report(tmp_path, result([64] * 4, [16] * 4, ttft_ms=1e-6, tpot_ms=1e3,
                                      ttft=1e-9)).points
    ttft, tpot = p.get("ttft"), p.get("tpot")
    assert ttft.efficiency is None and tpot.efficiency == pytest.approx(tpot.bound.value / 1e3)
    assert any(f.startswith("TTFT, median: measured beats its bound") for f in p.findings)
    assert any("4 of 4 requests had a TTFT below" in f for f in p.findings)


def test_too_fast_throughput_is_a_finding_not_an_efficiency(tmp_path):
    (p,) = report(tmp_path, result([64] * 4, [16] * 4, duration=1e-9)).points
    assert p.get("qps").efficiency is None
    assert any(f.startswith("requests/s: measured beats") for f in p.findings)


def test_mean_lengths_make_results_assumed(tmp_path):
    (p,) = report(tmp_path, result([60, 70], [10, 20], detailed=False)).points
    assert p.get("qps").bound.level == Level.ASSUMED
    assert p.get("qps").bound.direction == "upper"
    assert any(f.startswith("no per-request data") for f in p.findings)


def test_points_sorted_by_scenario_then_load(tmp_path):
    objs = [result([1000] * 2, [16] * 2, concurrency=2), result([64] * 2, [16] * 2,
            concurrency=4), result([1010] * 2, [16] * 2, concurrency=1),
            result([64] * 2, [16] * 2, concurrency=1)]
    r = report(tmp_path, *objs)
    assert [(p.prompt, p.run.max_concurrency) for p in r.points] == \
        [(64, 1), (64, 4), (1010, 1), (1000, 2)]


def test_mtp_and_attention_dp_refused(tmp_path):
    from rooflinebound.parallel import Parallel
    with pytest.raises(SpecError, match="MTP"):
        report(tmp_path, result([64], [8]), dep=Deployment(mtp=True))
    with pytest.raises(SpecError, match="attention DP"):
        report(tmp_path, result([64], [8]), dep=Deployment(Parallel(2, attn_dp=2)))


# ----------------------------------------------------------------- CLI


@pytest.fixture
def files(tmp_path):
    return [
        write(tmp_path, "c1.json", result([64] * 4, [16] * 4, ttft_ms=50, tpot_ms=10)),
        write(tmp_path, "c4.json", result([64] * 8, [16] * 8, concurrency=4,
                                          errors=[""] * 7 + ["timeout"])),
        write(tmp_path, "rate.json", result([60, 70], [10, 20], detailed=False, rate=2.0,
                                            concurrency=None)),
        write(tmp_path, "fast.json", result([64] * 2, [16] * 2, duration=1e-9, ttft_ms=1e-6,
                                            tpot_ms=1e-6, ttft=1e-9, itl=1e-12)),
    ]


def _toy_cli(tmp_path, monkeypatch):
    """The CLI loads bundled names; point it at the toy model and hardware."""
    import rooflinebound.cli as cli
    monkeypatch.setattr(cli, "load_model", lambda _: M)
    monkeypatch.setattr(cli, "load_hardware", lambda _: HW)
    calib = tmp_path / "calib.json"
    monkeypatch.setenv("ROOFLINEBOUND_CALIBRATIONS", str(calib))
    return calib


def test_cli_text_json_and_calibration(tmp_path, monkeypatch, capsys, files):
    calib = _toy_cli(tmp_path, monkeypatch)
    assert main(["ingest", "--model", "toy", "--hw", "toy", *files]) == 0
    out = capsys.readouterr().out
    assert "Summary  (efficiency per point)" in out and "≤ " in out and "[BOUND]" in out
    assert main(["ingest", "--json", "--model", "toy", "--hw", "toy", files[0]]) == 0
    data = json.loads(capsys.readouterr().out)
    row = data["points"][0]["rows"]["qps"]
    assert row["bound"]["level"] == "BOUND" and row["measured"]["field"]
    assert row["efficiency"]["definition"] == "measured / bound"
    assert main(["ingest", "--model", "toy", "--hw", "toy", "--save-calibration",
                 files[0]]) == 0
    saved = next(iter(_load(calib).values()))
    assert {p["kind"] for p in saved} == {"prefill", "decode"}
    assert all(0 < p["efficiency"] <= 1 for p in saved)


def test_cli_zh_translates_everything(tmp_path, monkeypatch, capsys, files):
    _toy_cli(tmp_path, monkeypatch)
    i18n.UNTRANSLATED.clear()
    assert main(["ingest", "--lang", "zh", "--model", "toy", "--hw", "toy", *files]) == 0
    out = capsys.readouterr().out
    assert not i18n.UNTRANSLATED, sorted(i18n.UNTRANSLATED)
    assert "汇总" in out and "受限于" in out


def test_cli_needs_model_and_results(capsys):
    with pytest.raises(SystemExit):
        main(["ingest", "--model", "glm-5.3", "--hw", "h20-3e"])
    assert main(["ingest", "--model", "glm-5.3", "--hw", "h20-3e", "--tp", "8",
                 "missing.json"]) == 2
    assert "no such file" in capsys.readouterr().err
