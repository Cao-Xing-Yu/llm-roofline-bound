"""SGLang /metrics: parsing, windowed stats, and what ingest makes of them."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from test_ingest import DEP, HW, M, result, write

from rooflinebound import i18n
from rooflinebound.bench import load_runs
from rooflinebound.cli import main
from rooflinebound.ingest import ingest_report
from rooflinebound.metrics import Sample, load_samples, parse_prometheus, server_stats
from rooflinebound.quantity import Level

L = 'engine_type="unified",model_name="m",moe_ep_rank="0",pp_rank="0"'


def exposition(*, reqs, gen, prompt, cached, passes, no_graph=0, retracted=0, queue_sum=0.0,
               queue_n=0, ttft_sum=1.0, running=0, queue=0, usage=0.0, seqlens=0,
               run_batch=1.0, idle=1.0):
    """A /metrics page in SGLang v0.5.23's names and label layout."""
    lines = ["# HELP sglang:num_running_reqs The number of running requests.",
             "# TYPE sglang:num_running_reqs gauge"]
    for rank in (0, 1):
        tp = f'{L},tp_rank="{rank}"'
        lines += [
            f'sglang:cuda_graph_passes_total{{{tp},mode="decode_cuda_graph"}} {passes}',
            f'sglang:cuda_graph_passes_total{{{tp},mode="decode_none"}} {no_graph}',
            f'sglang:cuda_graph_passes_total{{{tp},mode="prefill_none"}} 7',
            f'sglang:scheduler_stage_seconds_total{{category="run_batch",{tp},'
            f'forward_overlap="none"}} {run_batch}',
            f'sglang:scheduler_stage_seconds_total{{category="idle",{tp},'
            f'forward_overlap="none"}} {idle}',
        ]
    tp0 = f'{L},tp_rank="0"'
    lines += [
        f"sglang:num_running_reqs{{{tp0}}} {running}",
        f"sglang:num_queue_reqs{{{tp0}}} {queue}",
        f"sglang:token_usage{{{tp0}}} {usage}",
        f"sglang:decode_sum_seq_lens{{{tp0}}} {seqlens}",
        f"sglang:fwd_occupancy{{{tp0}}} NaN",
        f"sglang:num_retracted_requests_total{{{tp0}}} {retracted}",
        f"sglang:queue_time_seconds_sum{{{tp0}}} {queue_sum}",
        f"sglang:queue_time_seconds_count{{{tp0}}} {queue_n}",
        f'sglang:num_requests_total{{engine_type="unified",is_streaming="true",'
        f'model_name="m"}} {reqs}',
        'sglang:num_requests_total{engine_type="unified",is_streaming="false",'
        'model_name="m"} 0',
        f'sglang:generation_tokens_total{{engine_type="unified",is_streaming="true",'
        f'model_name="m"}} {gen}',
        f'sglang:prompt_tokens_total{{engine_type="unified",is_streaming="true",'
        f'model_name="m"}} {prompt}',
        f'sglang:cached_tokens_total{{cache_source="device",engine_type="unified",'
        f'model_name="m"}} {cached}',
        f'sglang:time_to_first_token_seconds_sum{{engine_type="unified",is_streaming="true",'
        f'model_name="m"}} {ttft_sum}',
        'sglang:http_requests_total{endpoint="/health",method="GET"} 5.0',
    ]
    return "\n".join(lines) + "\n"


BASE = dict(reqs=100, gen=10_000, prompt=50_000, cached=0, passes=1_000)


def series(start=1000.0, end=1010.0, **after):
    """Samples: one before the run, three during it, one after."""
    a = parse_prometheus(exposition(**BASE))
    b = parse_prometheus(exposition(**{**BASE, **after}))
    mid = [parse_prometheus(exposition(**BASE, running=r, queue=q, usage=u, seqlens=s))
           for r, q, u, s in ((2, 1, 0.2, 140), (4, 0, 0.5, 300), (4, 0, 0.4, 320))]
    ts = (start - 0.5, start + 2, start + 5, start + 8, end + 0.5)
    return [Sample(t, v) for t, v in zip(ts, [a, *mid, b], strict=True)]


# ----------------------------------------------------------------- parsing


def test_parse_keeps_rank_zero_and_drops_identity_labels():
    v = parse_prometheus(exposition(**BASE, no_graph=3))
    assert v["cuda_graph_passes_total{mode=decode_cuda_graph}"] == 1000  # rank 1 dropped
    assert v["cuda_graph_passes_total{mode=decode_none}"] == 3
    assert v["num_requests_total{is_streaming=true}"] == 100
    assert not any(k.startswith(("http_requests", "fwd_occupancy")) for k in v)
    s = Sample(0, v)
    assert s.total("num_requests_total") == 100
    assert s.total("cuda_graph_passes_total", mode="decode_none") == 3
    assert s.total("no_such_family") is None


# ----------------------------------------------------------------- stats


def test_server_stats_over_the_window():
    st = server_stats(series(reqs=104, gen=10_404, passes=1_100, no_graph=2, retracted=1,
                             queue_sum=0.2, queue_n=4, ttft_sum=3.0, cached=1_000,
                             prompt=58_000, run_batch=7.0, idle=3.0), 1000, 1010)
    assert st.requests == 4
    assert st.decode_tokens == 400  # 404 generated, 4 of them by prefill
    assert st.decode_passes == 102 and st.decode_passes_no_graph == 2
    assert st.mean_decode_batch == pytest.approx(400 / 102)
    assert st.mean_running == pytest.approx(10 / 3) and st.peak_running == 4
    assert st.peak_queue == 1 and st.peak_kv_usage == 0.5
    assert st.mean_decode_context == pytest.approx(760 / 10)
    assert st.mean_queue_s == pytest.approx(0.05)
    assert st.queue_share_of_ttft == pytest.approx(0.2 / 2.0)
    assert st.cached_tokens == 1_000 and st.prompt_tokens == 8_000 and st.retracted == 1
    assert st.scheduler_shares == pytest.approx({"run_batch": 0.75, "idle": 0.25})
    assert not st.missing and not st.problems


def test_server_stats_needs_cover_and_flags_restarts():
    assert server_stats(series(), 990, 1010) is None  # nothing before the start
    assert server_stats(series(), 1000, 1020) is None  # nothing after the end
    st = server_stats(series(reqs=50), 1000, 1010)
    assert st.requests is None and any("restarted" in p for p in st.problems)


def test_missing_families_are_named():
    s = series(reqs=104, gen=10_404, passes=1_100)
    for x in s:
        for k in [k for k in x.v if k.startswith(("scheduler_stage", "num_retracted"))]:
            del x.v[k]
    st = server_stats(s, 1000, 1010)
    assert "scheduler stages" in st.missing and "retracted requests" in st.missing


def test_load_samples(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"t": 2, "v": {"a": 1}}\n\n{"t": 1, "v": {"a": 0}}\n', encoding="utf-8")
    assert [s.t for s in load_samples(str(p))] == [1, 2]
    p.write_text("nope\n", encoding="utf-8")
    with pytest.raises(Exception, match="line 1"):
        load_samples(str(p))


# ----------------------------------------------------------------- ingest


def _run(tmp_path, **kw):
    obj = result([64] * 4, [16] * 4, concurrency=4, **kw)
    obj |= {"benchmark_start_time_unix": 1000.0, "benchmark_end_time_unix": 1010.0}
    return load_runs([write(tmp_path, "r.json", obj)])


def test_ingest_attaches_server_findings_and_batch_bound(tmp_path):
    samples = series(reqs=110, gen=10_406, passes=1_020, no_graph=3, retracted=2,
                     cached=1_000, prompt=50_256)
    (p,) = ingest_report(_run(tmp_path), M, HW, DEP, samples=samples).points
    assert p.server.mean_decode_batch == pytest.approx(396 / 23)
    row = p.get("tpot_batch")
    assert row.bound.level == Level.ASSUMED and row.bound.direction == "lower"
    f = " | ".join(p.findings)
    assert "other traffic shared the server" in f
    assert "3 of 23 decode steps ran without a CUDA graph" in f
    assert "of prompt tokens came from the prefix cache" in f
    assert "2 requests were retracted" in f
    assert any(line.startswith("mean decode batch 17.2") for line in p.server_lines)


def test_ingest_without_window_or_cover(tmp_path):
    runs = load_runs([write(tmp_path, "r.json", result([64] * 2, [16] * 2))])
    (p,) = ingest_report(runs, M, HW, DEP, samples=series()).points
    assert p.server is None and any("no benchmark_start_time_unix" in f for f in p.findings)
    (p,) = ingest_report(_run(tmp_path), M, HW, DEP, samples=series(start=2000, end=2010)
                         ).points
    assert any("do not cover" in f for f in p.findings)


# ----------------------------------------------------------------- CLI


def test_scrape_and_ingest_cli(tmp_path, monkeypatch, capsys):
    import rooflinebound.cli as cli
    monkeypatch.setattr(cli, "load_model", lambda _: M)
    monkeypatch.setattr(cli, "load_hardware", lambda _: HW)
    page = exposition(**BASE).encode()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200 if self.path == "/metrics" else 404)
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = tmp_path / "m.jsonl"
    try:
        assert main(["scrape", f"http://127.0.0.1:{srv.server_port}", "--out", str(out),
                     "--interval", "0.05", "--duration", "0.3"]) == 0
    finally:
        srv.shutdown()
    lines = out.read_text("utf-8").splitlines()
    assert len(lines) >= 2 and "num_running_reqs" in json.loads(lines[0])["v"]

    mfile = tmp_path / "w.jsonl"
    mfile.write_text("".join(json.dumps({"t": s.t, "v": s.v}) + "\n" for s in series(
        reqs=104, gen=10_404, passes=1_040, no_graph=1, cached=10, prompt=50_256,
        retracted=1, queue_sum=0.1, queue_n=4)), encoding="utf-8")
    rfile = tmp_path / "r.json"
    obj = result([64] * 4, [16] * 4, concurrency=4)
    obj |= {"benchmark_start_time_unix": 1000.0, "benchmark_end_time_unix": 1010.0}
    rfile.write_text(json.dumps(obj), encoding="utf-8")
    capsys.readouterr()
    i18n.UNTRANSLATED.clear()
    for lang in ("en", "zh"):
        assert main(["ingest", "--lang", lang, "--model", "toy", "--hw", "toy", "--metrics",
                     str(mfile), str(rfile), str(write(tmp_path, "x.json", result([64], [8])))
                     ]) == 0
    out = capsys.readouterr().out
    assert "server (SGLang /metrics, measured):" in out and "decode batch" in out
    assert "服务端" in out
    assert not i18n.UNTRANSLATED, sorted(i18n.UNTRANSLATED)
