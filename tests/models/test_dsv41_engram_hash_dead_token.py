# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Engram n-gram hash launch can derive its dead masks from a token id.

`NgramHashState.hash_with_dead_token` must return the hashes `forward` returns
for `dead_mask = input_ids == id` / `lookback_dead_mask = lookback == id`, and
the keep mask `input_ids != id`. Both are checked against each other and
against a NumPy model of the hash.

Runs on a GPU, or on CPU with the Triton interpreter (`TRITON_INTERPRET=1`).
"""

import os
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from vllm.models.deepseek_v41.common import engram as engram_ops
from vllm.models.deepseek_v41.common.engram import DEAD_ID, NgramHashState
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE_SENTINEL_BASE_ID,
    image_sentinel_mask,
)

_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
pytestmark = pytest.mark.skipif(
    not (_INTERPRET or torch.cuda.is_available()),
    reason="needs a GPU or TRITON_INTERPRET=1",
)
DEVICE = "cpu" if _INTERPRET else "cuda"

VOCAB = IMAGE_SENTINEL_BASE_ID + 16
COMPRESSED = 4096
PAD_TOKEN = 1
LAYERS, MAX_NGRAM, HEADS = 2, 3, 8


def _hash_state(seed: int = 0) -> NgramHashState:
    """A `NgramHashState` with random tables and no tokenizer."""
    gen = torch.Generator().manual_seed(seed)
    state = NgramHashState.__new__(NgramHashState)
    nn.Module.__init__(state)
    token_map = torch.randint(0, COMPRESSED, (VOCAB,), generator=gen).int()
    state.pad_id = int(token_map[PAD_TOKEN])
    state.lookback_depth = MAX_NGRAM - 1
    primes = torch.tensor(
        [
            [10007, 10009, 10037, 10039, 10061, 10067, 10069, 10079],
            [10091, 10093, 10099, 10103, 10111, 10133, 10139, 10141],
            [10151, 10159, 10163, 10169, 10177, 10181, 10193, 10211],
            [10223, 10243, 10247, 10253, 10259, 10267, 10271, 10273],
        ]
    ).view(LAYERS, MAX_NGRAM - 1, HEADS)
    offsets = torch.cumsum(primes.flatten(1), dim=1) - primes.flatten(1)
    state.register_buffer("token_map", token_map, persistent=False)
    state.register_buffer("primes", primes, persistent=False)
    state.register_buffer("offsets", offsets, persistent=False)
    state.register_buffer(
        "multipliers",
        engram_ops.compute_hash_multipliers((1, 14), MAX_NGRAM, COMPRESSED),
        persistent=False,
    )
    return state.to(DEVICE)


def _reference(state, input_ids, positions, query_start_loc, lookback, dead_token):
    """NumPy model of `_hash_ids_kernel` with token-derived dead masks."""
    ids = input_ids.cpu().numpy().astype(np.int64)
    pos = positions.cpu().numpy().astype(np.int64)
    qsl = query_start_loc.cpu().numpy().astype(np.int64)
    look = lookback.cpu().numpy().astype(np.int64)
    token_map = state.token_map.cpu().numpy().astype(np.int64)
    mult = state.multipliers.cpu().numpy().astype(np.int64)
    primes = state.primes.cpu().numpy().astype(np.int64).reshape(LAYERS, -1)
    offsets = state.offsets.cpu().numpy().astype(np.int64)
    num_tokens, num_rows, depth = len(ids), len(qsl) - 1, look.shape[1]
    out = np.zeros((num_tokens, LAYERS, (MAX_NGRAM - 1) * HEADS), dtype=np.int64)
    for t in range(num_tokens):
        req = min(int(np.searchsorted(qsl[1:], t, side="right")), num_rows - 1)
        chunk_start = pos[min(qsl[req], num_tokens - 1)]
        for layer in range(LAYERS):
            blocked, rolling = False, 0
            for shift in range(MAX_NGRAM):
                back = pos[t] - shift
                source = state.pad_id
                if back >= chunk_start:
                    token = ids[max(t - shift, 0)]
                    source = DEAD_ID if token == dead_token else token_map[token]
                else:
                    col = chunk_start - 1 - back
                    if 0 <= col < depth and look[req, col] >= 0:
                        token = look[req, col]
                        source = DEAD_ID if token == dead_token else token_map[token]
                blocked = blocked or back < 0 or source == DEAD_ID
                rolling ^= int(state.pad_id if blocked else source) * int(
                    mult[layer, shift]
                )
                if shift > 0:
                    cols = slice((shift - 1) * HEADS, shift * HEADS)
                    out[t, layer, cols] = (
                        rolling % primes[layer, cols] + offsets[layer, cols]
                    )
    return out, ids != dead_token


def _batch(seed, lens, starts, sentinel_rate, lookback_gaps, pad_rows=0):
    """Token rows of `len(lens)` requests, request r at positions
    `starts[r] ..`, plus `pad_rows` repeated boundaries as the runner pads."""
    gen = torch.Generator().manual_seed(seed)
    total = sum(lens)
    input_ids = torch.randint(0, IMAGE_SENTINEL_BASE_ID, (total,), generator=gen)
    input_ids[torch.rand(total, generator=gen) < sentinel_rate] = IMAGE_SENTINEL_BASE_ID
    bounds = [0]
    positions = []
    for length, start in zip(lens, starts):
        bounds.append(bounds[-1] + length)
        positions.append(torch.arange(start, start + length))
    bounds += [bounds[-1]] * pad_rows
    lookback = torch.randint(
        0, IMAGE_SENTINEL_BASE_ID, (len(bounds) - 1, MAX_NGRAM - 1), generator=gen
    )
    lookback[torch.rand(lookback.shape, generator=gen) < sentinel_rate] = (
        IMAGE_SENTINEL_BASE_ID
    )
    if lookback_gaps:
        # -1: the runner does not know that token (start of a request).
        lookback[torch.rand(lookback.shape, generator=gen) < 0.3] = -1
    for row, start in enumerate(starts):
        lookback[row, start:] = -1
    return (
        input_ids.to(DEVICE),
        torch.cat(positions).to(DEVICE),
        torch.tensor(bounds, dtype=torch.int32, device=DEVICE),
        lookback.to(DEVICE),
    )


CASES: dict[str, dict[str, Any]] = {
    # One request, one decode step of DSpark k=5 / k=6 at a long context.
    "decode_6_rows": dict(lens=[6], starts=[80904], sentinel_rate=0.0),
    "decode_7_rows": dict(lens=[7], starts=[80904], sentinel_rate=0.0),
    "decode_image_in_window": dict(lens=[7], starts=[300], sentinel_rate=0.4),
    # Requests joining: 7, 14 and 21 rows, and padded request rows.
    "two_requests": dict(lens=[7, 7], starts=[4096, 17], sentinel_rate=0.1),
    "three_requests_padded": dict(
        lens=[7, 7, 7], starts=[1, 900, 0], sentinel_rate=0.2, pad_rows=5
    ),
    # Prefill chunks: first chunk (no history), later chunk, mixed with decode.
    "prefill_first_chunk": dict(lens=[70], starts=[0], sentinel_rate=0.15),
    "prefill_later_chunk": dict(lens=[45], starts=[128], sentinel_rate=0.15),
    "prefill_plus_decode": dict(
        lens=[33, 6, 1], starts=[0, 5000, 1], sentinel_rate=0.1
    ),
    "all_image": dict(lens=[9], starts=[40], sentinel_rate=1.0),
    "single_token_at_zero": dict(lens=[1], starts=[0], sentinel_rate=0.0),
}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("lookback_gaps", [False, True], ids=["full", "gaps"])
def test_dead_token_hash_matches_mask_hash(name, lookback_gaps) -> None:
    state = _hash_state()
    case = CASES[name]
    input_ids, positions, query_start_loc, lookback = _batch(
        seed=len(name) + 7 * lookback_gaps, lookback_gaps=lookback_gaps, **case
    )
    image_mask = image_sentinel_mask(input_ids)
    by_mask = state(
        input_ids,
        positions,
        query_start_loc,
        image_mask,
        lookback,
        image_sentinel_mask(lookback),
    )
    by_token, keep = state.hash_with_dead_token(
        input_ids, positions, query_start_loc, lookback, IMAGE_SENTINEL_BASE_ID
    )

    assert by_token.dtype == by_mask.dtype == torch.int32
    assert by_token.shape == by_mask.shape
    assert torch.equal(by_token, by_mask)
    assert keep.dtype == torch.bool and keep.shape == input_ids.shape
    assert torch.equal(keep, ~image_mask)

    want, want_keep = _reference(
        state, input_ids, positions, query_start_loc, lookback, IMAGE_SENTINEL_BASE_ID
    )
    assert np.array_equal(by_token.cpu().numpy(), want)
    assert np.array_equal(keep.cpu().numpy(), want_keep)
    if case["sentinel_rate"] > 0:
        assert not bool(keep.all())


@pytest.mark.parametrize("dead_cols", [(0,), (1,), (0, 1)])
def test_dead_token_in_lookback_window_only(dead_cols) -> None:
    """Text-only rows whose lookback window holds the dead token: the launch
    must take the window's dead mask from the window ids, and that mask must
    change the hashes of the first rows of the chunk."""
    state = _hash_state(5)
    input_ids, positions, query_start_loc, lookback = _batch(
        seed=21, lens=[7, 6], starts=[4096, 300], sentinel_rate=0.0, lookback_gaps=False
    )
    assert not bool(image_sentinel_mask(lookback).any())
    plain, keep = state.hash_with_dead_token(
        input_ids, positions, query_start_loc, lookback, IMAGE_SENTINEL_BASE_ID
    )
    assert bool(keep.all())
    for row in range(lookback.shape[0]):
        dead_window = lookback.clone()
        dead_window[row, list(dead_cols)] = IMAGE_SENTINEL_BASE_ID
        by_token, keep = state.hash_with_dead_token(
            input_ids, positions, query_start_loc, dead_window, IMAGE_SENTINEL_BASE_ID
        )
        by_mask = state(
            input_ids,
            positions,
            query_start_loc,
            image_sentinel_mask(input_ids),
            dead_window,
            image_sentinel_mask(dead_window),
        )
        want, _ = _reference(
            state,
            input_ids,
            positions,
            query_start_loc,
            dead_window,
            IMAGE_SENTINEL_BASE_ID,
        )
        assert torch.equal(by_token, by_mask)
        assert np.array_equal(by_token.cpu().numpy(), want)
        # No row of the batch is dead, so the keep mask stays all-True.
        assert bool(keep.all())
        # Only this request's first rows see the window.
        first = int(query_start_loc[row])
        changed = (by_token != plain).flatten(1).any(dim=1)
        assert bool(changed[first]), "a dead window token must change the hashes"
        other = torch.ones_like(changed)
        other[first : first + MAX_NGRAM - 1] = False
        assert not bool(changed[other].any())


class _StopAtLayers(Exception):
    pass


def _model_forward_engram(monkeypatch, batch):
    """Run the head of the ROCm `DeepseekV4Model.forward` (embedding skipped,
    Engram hash, then stop at the layers) and return what it hands the layers:
    (hashes, keep mask, number of hash launches)."""
    from types import SimpleNamespace

    from vllm.models.deepseek_v41.amd import model as amd_model

    input_ids, positions, query_start_loc, lookback = batch
    state = _hash_state(1)
    monkeypatch.setattr(state, "ensure_cache", lambda: True)
    calls = {"hash": 0}
    hash_fn = NgramHashState.forward

    def counted_hash(self, *args, **kwargs):
        calls["hash"] += 1
        # The masks come from the ids inside the launch.
        assert args[3] is None and args[5] is None
        assert kwargs["dead_token_id"] == IMAGE_SENTINEL_BASE_ID
        return hash_fn(self, *args, **kwargs)

    monkeypatch.setattr(NgramHashState, "forward", counted_hash)
    monkeypatch.setattr(
        amd_model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
    )
    monkeypatch.setattr(amd_model, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(
        amd_model,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"swa": SimpleNamespace(query_start_loc=query_start_loc)}
        ),
    )
    monkeypatch.setattr(amd_model, "gather_engram_hashes", lambda h, **_: h)

    model = amd_model.DeepseekV4Model.__new__(amd_model.DeepseekV4Model)
    nn.Module.__init__(model)
    model.engram_hash = state
    model.engram_swa_prefix = "swa"
    model.engram_dp_shared_memory = True
    model.layers = nn.ModuleList()
    model.start_layer = model.end_layer = model.decoder_replay_start = 0
    model.use_sequence_parallel = False
    model.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=1, enable_expert_parallel=False
    )
    monkeypatch.setattr(model, "_link_mono", lambda: None)
    seen = {}

    def run_layers(*args, **_kwargs):
        seen["hashes"], seen["mask"] = args[8], args[9]
        raise _StopAtLayers

    monkeypatch.setattr(model, "_run_layers", run_layers)
    with pytest.raises(_StopAtLayers):
        model.forward(
            input_ids,
            positions,
            None,
            inputs_embeds=torch.zeros(input_ids.shape[0], 4, device=DEVICE),
            lookback_token_ids=lookback,
        )
    return seen["hashes"], seen["mask"], calls["hash"]


def test_model_forward_folds_image_masks(monkeypatch) -> None:
    """The call site in the ROCm model: the layers get the hashes and the keep
    mask that the mask launches plus the mask-argument hash give, from one
    hash launch."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        pytest.skip("ROCm model")
    batch = _batch(
        seed=31,
        lens=[40, 7, 7],
        starts=[0, 4096, 300],
        sentinel_rate=0.25,
        lookback_gaps=False,
    )
    input_ids, positions, query_start_loc, lookback = batch
    # Image tokens in the rows and in both decode windows.
    lookback[1, 0] = lookback[2, 1] = IMAGE_SENTINEL_BASE_ID
    image_mask = image_sentinel_mask(input_ids)
    assert bool(image_mask.any())
    old_hashes = _hash_state(1)(
        input_ids,
        positions,
        query_start_loc,
        image_mask,
        lookback,
        image_sentinel_mask(lookback),
    )

    hashes, keep, launches = _model_forward_engram(monkeypatch, batch)
    assert launches == 1

    assert hashes.dtype == torch.int32
    assert torch.equal(hashes, old_hashes)
    assert keep.dtype == torch.bool and keep.is_contiguous()
    assert torch.equal(keep, ~image_mask)
    want, want_keep = _reference(
        _hash_state(1),
        input_ids,
        positions,
        query_start_loc,
        lookback,
        IMAGE_SENTINEL_BASE_ID,
    )
    assert np.array_equal(hashes.cpu().numpy(), want)
    assert np.array_equal(keep.cpu().numpy(), want_keep)


def test_dead_token_hash_strided_and_int32_inputs() -> None:
    """Non-contiguous ids/positions and int32 ids take the same path."""
    state = _hash_state(3)
    input_ids, positions, query_start_loc, lookback = _batch(
        seed=11, lens=[20, 7], starts=[64, 9], sentinel_rate=0.2, lookback_gaps=True
    )
    want, keep_want = state.hash_with_dead_token(
        input_ids, positions, query_start_loc, lookback, IMAGE_SENTINEL_BASE_ID
    )
    wide_ids = torch.stack([input_ids, input_ids + 1], dim=1)[:, 0]
    wide_pos = torch.stack([positions, positions - 1], dim=1)[:, 0]
    assert not wide_ids.is_contiguous()
    got, keep = state.hash_with_dead_token(
        wide_ids, wide_pos, query_start_loc, lookback, IMAGE_SENTINEL_BASE_ID
    )
    assert torch.equal(got, want) and torch.equal(keep, keep_want)
    got, keep = state.hash_with_dead_token(
        input_ids.int(),
        positions,
        query_start_loc,
        lookback.int(),
        IMAGE_SENTINEL_BASE_ID,
    )
    assert torch.equal(got, want) and torch.equal(keep, keep_want)


def test_dead_token_hash_empty_and_argument_checks() -> None:
    state = _hash_state()
    input_ids, positions, query_start_loc, lookback = _batch(
        seed=2, lens=[6], starts=[10], sentinel_rate=0.0, lookback_gaps=False
    )
    hashes, keep = state.hash_with_dead_token(
        input_ids[:0], positions[:0], query_start_loc[:1], lookback[:0], 5
    )
    assert hashes.shape == (0, LAYERS, (MAX_NGRAM - 1) * HEADS)
    assert keep.shape == (0,)
    mask = image_sentinel_mask(input_ids)
    with pytest.raises(AssertionError):
        # Either masks or a token id, never both.
        state(input_ids, positions, query_start_loc, mask, lookback, None)
    with pytest.raises(AssertionError):
        state(
            input_ids,
            positions,
            query_start_loc,
            mask,
            lookback,
            image_sentinel_mask(lookback),
            dead_token_id=IMAGE_SENTINEL_BASE_ID,
            keep_mask=torch.empty_like(mask),
        )
