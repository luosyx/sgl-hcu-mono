# SPDX-License-Identifier: Apache-2.0
# Fixtures and FP64 reference adapted from sgl-amd-mono 48b650ef
# test/kernels/test_deepseek_v41_k2i.py (from sgl-project/sglang#43984).
"""K2i scorer, two-level candidate pipeline and graph replay on gfx938."""

import numpy as np
import pytest
import torch

from sgl_hcu_mono.common.device import is_gfx938
from sgl_hcu_mono.deepseek_v41.gfx938.indexer.runner import k2i_candidates, k2i_score
from sgl_hcu_mono.deepseek_v41.spec import K2I_LOGITS_REL

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx938(torch.device("cuda", 0)),
    reason="needs gfx938",
)
PER_REQ = 6
TOPK = 512
BLOCK_SIZE = 8
TOPK_BLOCKS = 2048
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 += [-v for v in E2M1]


def _cdiv(a, b):
    return -(-a // b)


def fp4_case(*, ctxs, seed, per_req=PER_REQ, pages_per_req=None, dev="cuda"):
    """Synthetic indexer inputs in SGLang's layouts: ``len(ctxs)`` requests of
    ``per_req`` rows, request r seeing ``ctxs[r]`` compressed rows on its last row
    (one fewer each row before); its pages scattered over the plane."""
    g = torch.Generator(device=dev).manual_seed(seed)
    rows = len(ctxs) * per_req
    ppr = pages_per_req or _cdiv(max(ctxs), 64)
    pages = len(ctxs) * ppr + 3
    u8 = dict(generator=g, device=dev, dtype=torch.uint8)
    payload = torch.randint(0, 256, (pages, 1, 4, 64, 16), **u8)
    kscale = torch.randint(123, 130, (pages, 1, 4, 64), **u8)
    perm = torch.randperm(pages, generator=g, device=dev).to(torch.int32)
    table = (
        perm[: len(ctxs) * ppr]
        .view(len(ctxs), ppr)
        .repeat_interleave(per_req, 0)
        .contiguous()
    )
    q = torch.randint(0, 256, (rows, 32, 64), **u8)
    qscale = torch.randint(123, 130, (rows, 1, 4, 16, 4), **u8)
    w = (torch.randn(rows, 32, generator=g, device=dev) * 0.05).to(torch.bfloat16)
    bounds = torch.tensor(
        [max(c - (per_req - 1 - i), 0) for c in ctxs for i in range(per_req)],
        dtype=torch.int32,
        device=dev,
    )
    return dict(q=q, qscale=qscale, w=w, payload=payload, kscale=kscale, table=table,
                bounds=bounds, per_req=per_req)  # fmt: skip


def _other_query(*, case, seed):
    """The same plane and table, another layer's query (a candidate consumer)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = case["q"].shape[0]
    q = torch.randint(
        0, 256, case["q"].shape, generator=g, device="cuda", dtype=torch.uint8
    )
    w = (torch.randn(rows, 32, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    return dict(case, q=q, w=w)


def _unpack(b):
    lut = torch.tensor(E2M1, dtype=torch.float64, device=b.device)
    return torch.stack([lut[(b & 15).long()], lut[(b >> 4).long()]], -1).flatten(-2)


def ref_logits(*, case, t, cols):
    """fp64 logits of row t at columns ``cols``: sum_h w_h relu(sum_c 2^qe 2^ke q.k)."""
    page = case["table"][t][cols // 64].long()
    slot = cols % 64
    k = _unpack(case["payload"][page, 0, :, slot, :])  # [n, 4, 32]
    ke = case["kscale"][
        page[:, None],
        0,
        torch.arange(4, device=cols.device)[None],
        ((slot % 16) * 4 + slot // 16)[:, None],
    ]
    ks = torch.exp2(ke.double() - 127)  # [n, 4]
    q = _unpack(case["q"][t].view(32, 4, 16))  # [32, 4, 32]
    h = torch.arange(32, device=cols.device)
    qs = torch.exp2(
        case["qscale"][t, 0][:, h % 16, h // 16].double().T - 127
    )  # [32, 4]
    s = torch.einsum("hcd,ncd->hnc", q, k) * qs[:, None, :] * ks[None]
    return (case["w"][t].double()[:, None] * s.sum(-1).clamp_min(0)).sum(0)


def _sorted_sets(x):
    """Each row's valid ids, ascending, -1 padded (SGLang's top-k leaves rows unordered)."""
    big = torch.iinfo(torch.int32).max
    s = torch.where(x >= 0, x, big).sort(dim=1).values
    return torch.where(s == big, -1, s)


def _jaccard(*, got, want):
    out = []
    for x, y in zip(got.tolist(), want.tolist()):
        x, y = {v for v in x if v >= 0}, {v for v in y if v >= 0}
        out.append(1.0 if not x and not y else len(x & y) / len(x | y))
    return out



def _pack(case):
    """Translate the tiled AMD fixture to LightOP's per-slot page layout."""
    device = case["q"].device
    heads = torch.arange(32, device=device)
    slots = torch.arange(64, device=device)
    q_scale = case["qscale"][:, 0, :, heads % 16, heads // 16]
    q_scale = q_scale.transpose(1, 2).contiguous().view(torch.int32).unsqueeze(1).squeeze(-1)
    payload = case["payload"][:, 0].transpose(1, 2)
    k_scale = case["kscale"][:, 0, :, (slots % 16) * 4 + slots // 16]
    k_scale = k_scale.transpose(1, 2)
    pages = payload.shape[0]
    cache = torch.cat((payload.reshape(pages, -1), k_scale.reshape(pages, -1)), 1)
    return (case["q"].unsqueeze(1), q_scale), cache.view(pages, 64, 1, 68)


def _score(case, blocks=None, lens=None, *, head_view=False):
    q, cache = _pack(case)
    if head_view:
        q = tuple(tensor.squeeze(1) for tensor in q)
    dense = blocks is None
    table = case["table"] if dense else blocks
    lens = case["bounds"] if dense else lens
    block_size = 64 if dense else BLOCK_SIZE
    from sglang.kernels.ops.attention.dsv4.lightop_indexer import (
        get_paged_mqa_logits_schedule,
    )

    pairing = case["per_req"] if dense else 1
    schedule = get_paged_mqa_logits_schedule(lens, pairing)
    output = k2i_score(
        q, cache, case["w"].float(), lens, table, schedule,
        table.shape[1] * block_size, block_size, pairing,
    )
    assert output is not None
    return output


def _reference(case):
    """Score the entire visible prefix in FP64, capped per chunk for memory."""
    width = case["table"].size(1) * 64
    logits = torch.full(
        (case["q"].size(0), width), -torch.inf,
        device=case["q"].device, dtype=torch.float32,
    )
    for row, length in enumerate(case["bounds"].tolist()):
        for start in range(0, length, 4096):
            stop = min(start + 4096, length)
            cols = torch.arange(start, stop, device=logits.device, dtype=torch.int32)
            logits[row, start:stop] = ref_logits(case=case, t=row, cols=cols)
    return logits


def _topk(logits, lens, table, block_size):
    from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import topk_transform_paged_hip

    shape = (logits.shape[0], TOPK)
    raw = torch.full(shape, -9, dtype=torch.int32, device=logits.device)
    page = torch.full_like(raw, -9)
    topk_transform_paged_hip(logits, lens, table, page, block_size, raw)
    return raw, page


def _select(case):
    logits = _score(case)
    raw, page = _topk(logits, case["bounds"], case["table"], 64)
    candidates = k2i_candidates(logits, case["bounds"], case["table"], TOPK_BLOCKS)
    return raw, page, candidates


def _reindex(case, candidates):
    logical, physical, lens = candidates
    logits = _score(case, physical, lens)
    raw, page = _topk(logits, lens, physical, BLOCK_SIZE)
    logical_block = logical.gather(1, raw.clamp_min(0).long() // BLOCK_SIZE)
    index = logical_block * BLOCK_SIZE + raw.remainder(BLOCK_SIZE)
    return torch.where(raw >= 0, index, -1), page


def _sglang_select(case, logits, candidates=None):
    from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
        select_candidate_blocks_hip,
        topk_within_candidate_blocks_hip,
    )

    if candidates is None:
        raw, page = _topk(logits, case["bounds"], case["table"], 64)
        blocks = select_candidate_blocks_hip(
            logits=logits, seq_lens=case["bounds"], topk_blocks=TOPK_BLOCKS,
            block_size=BLOCK_SIZE,
        )
        return raw, page, blocks
    raw = torch.full(
        (logits.shape[0], TOPK), -9, dtype=torch.int32, device=logits.device
    )
    page = torch.full_like(raw, -9)
    topk_within_candidate_blocks_hip(
        logits=logits, seq_lens=case["bounds"], candidates=candidates,
        page_table=case["table"], page_size=64, page_indices=page, raw_indices=raw,
    )
    return raw, page, candidates


@pytest.mark.parametrize(
    "ctxs", [[8192], [300, 8192], [131072], [524288]], ids=["8k", "mix", "128k", "512k"]
)
def test_logits(ctxs):
    case = fp4_case(ctxs=ctxs, seed=len(ctxs) + max(ctxs))
    got = _score(case)
    generator = torch.Generator(device=got.device).manual_seed(1)
    for row, length in enumerate(case["bounds"].tolist()):
        if length <= TOPK:
            continue
        cols = (
            torch.randperm(length, generator=generator, device=got.device)[:4096].int()
            if length > 8192
            else torch.arange(length, device=got.device, dtype=torch.int32)
        )
        actual = got[row, :length]
        assert torch.isfinite(actual).all()
        expected = ref_logits(case=case, t=row, cols=cols)
        error = ((actual[cols.long()].double() - expected).abs().max() / expected.abs().max())
        assert error.item() <= K2I_LOGITS_REL


@pytest.mark.parametrize("ctxs", [[20000, 9000], [131072]], ids=["20k9k", "128k"])
def test_reindex_selects_sglangs_rows_within_the_candidates(ctxs):
    case = fp4_case(ctxs=ctxs, seed=21 + max(ctxs))
    _, _, candidates = _select(case)
    consumer = _other_query(case=case, seed=6)
    got_raw, got_page = _reindex(consumer, candidates)

    _, _, ref_candidates = _sglang_select(case, _score(case))
    ref_candidates = ref_candidates._replace(ids=candidates[0])
    want_raw, want_page, _ = _sglang_select(consumer, _score(consumer), ref_candidates)
    assert torch.equal(_sorted_sets(got_raw), _sorted_sets(want_raw))
    assert torch.equal(_sorted_sets(got_page), _sorted_sets(want_page))


@pytest.mark.parametrize(
    "ctxs", [[8192, 20000], [131072], [300, 524288]], ids=["8k20k", "128k", "512k"]
)
def test_pipeline_against_sglang(ctxs):
    case = fp4_case(ctxs=ctxs, seed=11 + max(ctxs))
    raw, _, blocks = _select(case)
    want_raw, _, want_blocks = _sglang_select(case, _reference(case))
    consumer = _other_query(case=case, seed=5)
    raw2, _ = _reindex(consumer, blocks)
    want_raw2, _, _ = _sglang_select(consumer, _reference(consumer), want_blocks)
    for got, want in ((raw, want_raw), (blocks[0], want_blocks.ids), (raw2, want_raw2)):
        overlap = _jaccard(got=got, want=want)
        assert np.median(overlap) >= 1.0
        assert np.percentile(overlap, 1) >= 0.99


def test_graph_replay_selects_as_eager():
    pages = _cdiv(40000, 64)
    static = fp4_case(ctxs=[20000, 9000], seed=3, pages_per_req=pages)
    consumer = _other_query(case=static, seed=4)

    def step():
        raw, page, candidates = _select(static)
        return raw, page, candidates[0], *_reindex(consumer, candidates)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()

    for seed, ctxs in ((7, [24000, 31000]), (8, [600, 17000]), (9, [40000, 40000])):
        new = fp4_case(ctxs=ctxs, seed=seed, pages_per_req=pages)
        for name, tensor in new.items():
            if isinstance(tensor, torch.Tensor):
                static[name].copy_(tensor)
        other = _other_query(case=new, seed=seed + 100)
        consumer["q"].copy_(other["q"])
        consumer["w"].copy_(other["w"])
        graph.replay()
        for actual, expected in zip(captured, step()):
            assert torch.equal(_sorted_sets(actual), _sorted_sets(expected))


def test_paired_verify_schedule_matches_single_row_schedule():
    case = fp4_case(ctxs=[1400, 8192, 3100, 2700, 341, 512, 4006, 7409], seed=8)
    paired = _score(case, head_view=True)
    single = _score({**case, "per_req": 1})
    for row, length in enumerate(case["bounds"].tolist()):
        torch.testing.assert_close(
            paired[row, :length], single[row, :length], rtol=0, atol=0
        )
