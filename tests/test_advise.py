"""Tuning advice: when each rule fires, and that its predictions come from the edited launch."""

import json

from test_ingest import result, write
from test_metrics import series

from rooflinebound import i18n
from rooflinebound.advise import flag_value, set_flag
from rooflinebound.cli import main

# A bundled GQA pair: SGLang's plain MHA KV pool, no DSA constraints.
MODEL = ["--model", "qwen3-32b", "--hw", "h100-sxm"]
LAUNCH = ["sglang", "serve", "--tp", "2", "--mem-fraction-static", "0.85"]
P, OUT = [1024] * 4, [64] * 4


def run_json(capsys, *argv):
    capsys.readouterr()
    assert main(["ingest", "--json", *MODEL, *argv]) == 0
    return json.loads(capsys.readouterr().out)["points"]


def windowed(tmp_path, name, concurrency=4):
    obj = result(P, OUT, concurrency=concurrency)
    obj |= {"benchmark_start_time_unix": 1000.0, "benchmark_end_time_unix": 1010.0}
    return write(tmp_path, name, obj)


def test_flags():
    t = ["serve", "--tp", "8", "--kv-cache-dtype=auto"]
    assert flag_value(t, "--tp") == "8" and flag_value(t, "--kv-cache-dtype") == "auto"
    assert flag_value(t, "--page-size") is None
    assert set_flag(t, "--tp", 4) == ["serve", "--tp", "4", "--kv-cache-dtype=auto"]
    assert set_flag(t, "--kv-cache-dtype", "fp8_e4m3")[-1] == "--kv-cache-dtype=fp8_e4m3"
    assert set_flag(t, "--page-size", 64)[-2:] == ["--page-size", "64"]


def test_raise_load_only_where_no_higher_load_was_measured(tmp_path, capsys):
    c4 = write(tmp_path, "c4.json", result(P, OUT, concurrency=4))
    (p,) = run_json(capsys, c4)
    (a,) = [a for a in p["advice"] if a["rule"] == "raise_load"]
    assert a["change"] == "benchmark concurrency 4 → 8" and a["level"] == "HEURISTIC"
    pred = a["predictions"][0]
    assert pred["after"]["value"] > pred["before"]["value"]
    assert pred["before"]["direction"] == "upper"
    c8 = write(tmp_path, "c8.json", result(P * 2, OUT * 2, concurrency=8))
    low, high = run_json(capsys, c4, c8)
    assert not any(a["rule"] == "raise_load" for a in low["advice"])


def test_raise_max_running_from_the_edited_launch(tmp_path, capsys):
    c4 = write(tmp_path, "c4.json", result(P, OUT, concurrency=4))
    (p,) = run_json(capsys, c4, "--", *LAUNCH, "--max-running-requests", "2")
    (a,) = [a for a in p["advice"] if a["rule"] == "raise_max_running"]
    assert a["change"] == "--max-running-requests 2 → 4"  # the client keeps only 4 in flight
    pred = a["predictions"][0]
    assert pred["after"]["value"] > pred["before"]["value"]
    # Without a launch command there is nothing to edit, so no advice.
    (p,) = run_json(capsys, c4, "--tp", "2")
    assert not any(a["rule"] == "raise_max_running" for a in p["advice"])


def test_kv_full_offers_fp8_and_mem_fraction(tmp_path, capsys):
    samples = series(reqs=104, gen=10_404, passes=1_040, retracted=2)
    for s in samples[1:-1]:
        s.v["token_usage"] = 0.97
    m = tmp_path / "m.jsonl"
    m.write_text("".join(json.dumps({"t": s.t, "v": s.v}) + "\n" for s in samples),
                 encoding="utf-8")
    (p,) = run_json(capsys, "--metrics", str(m), windowed(tmp_path, "r.json"), "--", *LAUNCH)
    rules = {a["rule"]: a for a in p["advice"]}
    assert {"kv_fp8", "mem_fraction"} <= set(rules)
    assert rules["kv_fp8"]["change"] == "--kv-cache-dtype auto → fp8_e4m3"
    assert rules["mem_fraction"]["change"] == "--mem-fraction-static 0.85 → 0.87"
    for a in rules.values():
        if a["rule"] in ("kv_fp8", "mem_fraction"):
            kv = a["predictions"][0]
            assert kv["after"]["value"] > kv["before"]["value"]
            assert "server: peak KV usage 97%" in a["evidence"]
            assert "server: 2 requests retracted" in a["evidence"]
    # Already fp8 and no headroom flag: neither option is offered.
    (p,) = run_json(capsys, "--metrics", str(m), windowed(tmp_path, "r.json"), "--",
                    "sglang", "serve", "--tp", "2", "--kv-cache-dtype", "fp8_e4m3")
    assert not any(a["rule"] in ("kv_fp8", "mem_fraction") for a in p["advice"])


def test_text_and_chinese(tmp_path, capsys):
    samples = series(reqs=104, gen=10_404, passes=1_040, retracted=1)
    for s in samples[1:-1]:
        s.v["token_usage"] = 0.99
    m = tmp_path / "m.jsonl"
    m.write_text("".join(json.dumps({"t": s.t, "v": s.v}) + "\n" for s in samples),
                 encoding="utf-8")
    files = [windowed(tmp_path, "r.json"),
             write(tmp_path, "c4.json", result(P, OUT, concurrency=4))]
    i18n.UNTRANSLATED.clear()
    for lang in ("en", "zh"):
        assert main(["ingest", "--lang", lang, *MODEL, "--metrics",
                     str(m), *files, "--", *LAUNCH, "--max-running-requests", "2"]) == 0
    out = capsys.readouterr().out
    assert "=> suggestion [HEURISTIC]" in out and "predicted: " in out and " → " in out
    assert "=> 建议 [HEURISTIC]" in out
    assert not i18n.UNTRANSLATED, sorted(i18n.UNTRANSLATED)
