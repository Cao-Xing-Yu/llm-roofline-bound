"""Kimi-K3.1-Pro: Kimi-K3 with a DSA indexer on every MLA layer (Gated DSA), on B300.

Same standard as Kimi-K3: the inventory against the checkpoint headers, the KV
pool and state against SGLang's kimi-k3.1-day-0 branch and cookbook, FLOPs and
traffic against the closed forms.
"""

import json
import re
import shlex
from collections import defaultdict
from pathlib import Path

import pytest

from rooflinebound.bounds import bounds_report
from rooflinebound.engines import parse_sglang
from rooflinebound.memory import Deployment, memory_report
from rooflinebound.ops import GraphBuilder, Pass
from rooflinebound.parallel import Parallel
from rooflinebound.spec import load_hardware, load_model
from rooflinebound.spec.errors import SpecError

FIXTURE = Path(__file__).parent / "fixtures" / "kimi-k3.1-pro.safetensors-summary.json"
H, HEADS, D, PROJ, KDA_LAYERS, DSA_LAYERS = 7168, 96, 128, 12288, 69, 24
IX_HEADS, IX_DIM, TOPK = 32, 128, 2048
LAUNCH = ("sglang serve --model-path /models/kimi-k3.1-pro --tp 8 "
          "--mem-fraction-static 0.88 --chunked-prefill-size 16384 --max-running-requests 64")
# SGLang DSA pool, fp8 scaled (flashmla_kv): fp8 latent + fp32 scale per 128 + bf16 rope,
# and the fp8 index key + one fp32 scale.
SCALED = 512 + 4 * 4 + 64 * 2 + IX_DIM + 4
RAW = 512 + 64 + IX_DIM + 4


@pytest.fixture(scope="module")
def kimi():
    return load_model("kimi-k3.1-pro")


@pytest.fixture(scope="module")
def b300():
    return load_hardware("b300")


def fold(names):
    rx = re.compile(r"(.*?\b(?:layers|blocks))\.(\d+)\.(.*)")
    g = defaultdict(lambda: [0, set()])
    for name, dtype, shape in names:
        m = rx.match(name)
        key = (m.group(1) + ".{L}." + re.sub(r"experts\.\d+\.", "experts.{E}.", m.group(3))
               if m else name)
        e = g[(key, dtype, tuple(shape))]
        e[0] += 1
        if m:
            e[1].add(int(m.group(2)))
    return {k: (n, sorted(layers)) for k, (n, layers) in g.items()}


def test_inventory_matches_checkpoint(kimi):
    fx = json.loads(FIXTURE.read_text("utf-8"))
    expected = {(r["pattern"], r["dtype"], tuple(r["shape"])): (r["count"], r["layers"])
                for r in fx["tensors"]}
    assert fold((t.name, t.dtype, t.shape) for t in kimi.inventory) == expected
    assert sum(t.nbytes for t in kimi.inventory) == fx["total_size"] == 1_561_217_377_280
    assert len(kimi.inventory) == fx["n_tensors"] == 497_340


def test_indexer_on_every_mla_layer_only(kimi):
    dsa = [layer for layer in kimi.layers if layer.indexer is not None]
    assert len(dsa) == DSA_LAYERS
    assert all(type(layer.attn).__name__ == "MLA" and layer.attn_topk == TOPK for layer in dsa)
    assert all(layer.indexer is None and layer.attn_topk is None
               for layer in kimi.layers if type(layer.attn).__name__ == "KDA")
    ix = dsa[0].indexer
    assert (ix.heads, ix.head_dim, ix.topk) == (IX_HEADS, IX_DIM, TOPK)


def test_only_difference_from_k3_is_the_indexer(kimi):
    k3 = load_model("kimi-k3")
    extra = sum(t.nbytes for t in kimi.inventory if t.component == "indexer")
    assert sum(t.nbytes for t in kimi.inventory) - sum(t.nbytes for t in k3.inventory) == extra
    # per layer: wq_b, wk, weights_proj in bf16; k_norm weight and bias
    per_layer = 2 * (IX_HEADS * IX_DIM * 1536 + IX_DIM * H + IX_HEADS * H) + 2 * 2 * IX_DIM
    assert extra == DSA_LAYERS * per_layer


def test_sglang_forces_fp8_dsa_pool_with_state(kimi, b300):
    cfg = parse_sglang(shlex.split(LAUNCH), kimi, b300)
    assert cfg.page_size == 64 and "scaled" in cfg.layout.name
    dep = Deployment(Parallel(tp=8), kv_layout=cfg.layout, page_size=cfg.page_size)
    r = memory_report(kimi, b300, dep, context=32768)
    # SGLang cookbook: "MLA plus indexer KV is about 18.9 KB per token"
    assert r.get("kv_per_token").value == DSA_LAYERS * SCALED == 18_912
    per_layer = (HEADS // 8) * D * D * 4 + 3 * 3 * (PROJ // 8) * 2
    assert r.get("state_per_request").value == KDA_LAYERS * per_layer


def test_sglang_raw_backends_and_rejections(kimi, b300):
    for backend in ("trtllm", "prims_ts"):
        cfg = parse_sglang(shlex.split(LAUNCH + f" --dsa-decode-backend {backend}"), kimi, b300)
        dep = Deployment(Parallel(tp=8), kv_layout=cfg.layout, page_size=cfg.page_size)
        assert memory_report(kimi, b300, dep).get("kv_per_token").value == DSA_LAYERS * RAW
    for bad in ("--kv-cache-dtype bf16", "--dsa-decode-backend flashmla_sparse",
                "--dsa-prefill-backend flashmla_kv --dsa-decode-backend trtllm",
                "--page-size 32"):
        with pytest.raises(SpecError):
            parse_sglang(shlex.split(LAUNCH + " " + bad), kimi, b300)


def test_bf16_ssm_state_halves_recurrent_state(kimi, b300):
    cfg = parse_sglang(shlex.split(LAUNCH + " --mamba-ssm-dtype bfloat16"), kimi, b300)
    dep = Deployment(Parallel(tp=8), kv_layout=cfg.layout, page_size=cfg.page_size)
    per_layer = (HEADS // 8) * D * D * 2 + 3 * 3 * (PROJ // 8) * 2
    assert memory_report(kimi, b300, dep).get("state_per_request").value == \
        KDA_LAYERS * per_layer


def test_sparse_attention_caps_keys_at_topk(kimi):
    b = GraphBuilder(kimi, Parallel(tp=8))
    def score(start):
        return [o for o in b.build(Pass(1, 1, start, 1)) if "indexer.score" in o.name]
    short, long_ = score(10_000), score(100_000)
    assert sum(o.count for o in short) == DSA_LAYERS
    # the indexer scores every earlier key once there are more than top-k of them
    assert long_[0].flops == pytest.approx(short[0].flops * 100_001 / 10_001)
    assert score(TOPK - 1)[0].flops == 0


def test_decode_traffic_closed_form(kimi):
    from rooflinebound.capacity import decode_kv_bytes
    b = GraphBuilder(kimi, Parallel(tp=8))
    prompt, output = 3000, 5  # crosses top-k: sparse attention and indexer both counted
    steps = sum(o.count * (o.kv_read + o.kv_write)
                for i in range(output) for o in b.build(Pass(1, 1, prompt + i, 1)))
    assert decode_kv_bytes(b, prompt, output) == steps


def test_bounds_end_to_end(kimi, b300):
    cfg = parse_sglang(shlex.split(LAUNCH), kimi, b300)
    dep = Deployment(Parallel(tp=8), kv_layout=cfg.layout, page_size=cfg.page_size)
    r = bounds_report(kimi, b300, dep, context=65536, batch=16, prompt=65536, compare=False)
    assert r.get("tpot_b1").direction == "lower"
    assert r.get("ttft").direction == "lower"
