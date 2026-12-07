# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused launches for the glue around the mono decode layers in the target graph.

Each helper replaces a few small torch launches of `DeepseekV4Model.forward`
with one Triton launch and returns the same values bit for bit (copies, compares
and zero fills), except `mean_hc`, which sums the hc copies in the order of
torch's `mean(dim=1)` of a contiguous [tokens, hc, dim] tensor (sequential,
fp32, then * 1/hc, rounded once).

- `mean_hc`: the mean over hc of every aux hidden-state layer's reconstructed
  stream (one launch per layer).
- `embed_ids`: the vocab-shard embedding lookup (mask, index_select,
  masked_fill) before the TP all-reduce.

All of them run only with --monokernel on gfx950 (`step_glue_on()`); the
caller falls back to the torch ops otherwise.
"""

import functools
import os

import torch

from vllm.triton_utils import tl, triton

_MAX_FUSED_MEANS = 4


def step_glue_on() -> bool:
    """The step glue exists on gfx950 only: --monokernel on a CDNA4 GPU. Not
    cached here: `ops.record_monokernel` resets the --monokernel flag when a
    model is created."""
    from vllm.models.deepseek_v41.amd.ops import monokernel_cdna3_or_4
    from vllm.platforms.rocm import get_cdna_version

    return monokernel_cdna3_or_4() and get_cdna_version() == 4


@functools.cache
def item_enabled(item: str) -> bool:
    """False when VLLM_DSV41_MONO_GLUE_OFF (comma list of step_inputs, swa_meta,
    glue, head, head_gather, bookkeeping) names `item`; for per-item A/B runs."""
    off = os.environ.get("VLLM_DSV41_MONO_GLUE_OFF", "")
    return item not in {x.strip() for x in off.split(",")}


@triton.jit(do_not_specialize=["num_tokens"])
def _mean_hc_kernel(
    in0,
    in1,
    in2,
    in3,
    out0,
    out1,
    out2,
    out3,
    num_tokens,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    NUM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < DIM
    for j in tl.static_range(NUM):
        if j == 0:
            src, dst = in0, out0
        elif j == 1:
            src, dst = in1, out1
        elif j == 2:
            src, dst = in2, out2
        else:
            src, dst = in3, out3
        base = src + token * (HC * DIM) + offs
        acc = tl.load(base, mask=m, other=0.0).to(tl.float32)
        for h in tl.static_range(1, HC):
            acc += tl.load(base + h * DIM, mask=m, other=0.0).to(tl.float32)
        acc = acc * (1.0 / HC)
        tl.store(dst + token * DIM + offs, acc.to(dst.dtype.element_ty), mask=m)


def mean_hc(streams: list[torch.Tensor]) -> list[torch.Tensor]:
    """`[s.mean(dim=1) for s in streams]` for contiguous [T, hc, dim] streams,
    one launch per `_MAX_FUSED_MEANS` of them. An entry that is already a
    [T, dim] mean (the aux state an amd_kernels mHC seam emits, `akr_mhc`)
    is returned as it is, in its place."""
    outs = list(streams)
    todo = [i for i, s in enumerate(streams) if s.dim() == 3]
    for k in range(0, len(todo), _MAX_FUSED_MEANS):
        idx = todo[k : k + _MAX_FUSED_MEANS]
        chunk = [streams[i] for i in idx]
        tokens, hc, dim = chunk[0].shape
        if not all(s.shape == chunk[0].shape and s.is_contiguous() for s in chunk):
            for i, s in zip(idx, chunk):
                outs[i] = s.mean(dim=1)
            continue
        res = [s.new_empty(tokens, dim) for s in chunk]
        if tokens:
            pad_in = chunk + [chunk[0]] * (_MAX_FUSED_MEANS - len(chunk))
            pad_out = res + [res[0]] * (_MAX_FUSED_MEANS - len(chunk))
            block = min(triton.next_power_of_2(dim), 2048)
            _mean_hc_kernel[(tokens, triton.cdiv(dim, block))](
                *pad_in,
                *pad_out,
                tokens,
                DIM=dim,
                HC=hc,
                NUM=len(chunk),
                BLOCK=block,
                num_warps=4,
            )
        for i, r in zip(idx, res):
            outs[i] = r
    return outs


@triton.jit(do_not_specialize=["num_ids"])
def _embed_ids_kernel(
    ids_ptr,
    weight_ptr,
    out_ptr,
    num_ids,
    vocab_start,
    vocab_end,
    weight_stride,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < DIM
    tid = tl.load(ids_ptr + token).to(tl.int64)
    owned = (tid >= vocab_start) & (tid < vocab_end)
    row = tl.where(owned, tid - vocab_start, 0)
    vals = tl.load(weight_ptr + row * weight_stride + offs, mask=m & owned, other=0.0)
    tl.store(out_ptr + token.to(tl.int64) * DIM + offs, vals, mask=m)


def embed_ids(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
) -> torch.Tensor:
    """The rows of this TP rank's vocab shard `weight` ([vocab_end -
    vocab_start (+ padding), dim]) for `input_ids`, zero for ids it does not
    own: `VocabParallelEmbedding.forward` before the all-reduce, for a shard
    without added vocabulary."""
    assert input_ids.ndim == 1 and weight.stride(1) == 1
    n, dim = input_ids.numel(), weight.shape[1]
    out = torch.empty(n, dim, dtype=weight.dtype, device=weight.device)
    if n:
        block = min(triton.next_power_of_2(dim), 2048)
        _embed_ids_kernel[(n, triton.cdiv(dim, block))](
            input_ids,
            weight,
            out,
            n,
            vocab_start,
            vocab_end,
            weight.stride(0),
            DIM=dim,
            BLOCK=block,
            num_warps=4,
        )
    return out


def fused_embedding(layer, input_ids: torch.Tensor) -> torch.Tensor | None:
    """`layer(input_ids)` of a TP-sharded bf16 `VocabParallelEmbedding` with one
    gather launch before the all-reduce, or None where the torch ops stay
    (one rank, quantized or padded-with-added-vocab weights, no reduce)."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    idx = layer.shard_indices
    weight = layer.weight
    if (
        layer.tp_size == 1
        or not layer.reduce_results
        or layer.parallel_group is not None
        or not isinstance(layer.quant_method, UnquantizedEmbeddingMethod)
        or weight.dtype != torch.bfloat16
        or input_ids.ndim != 1
        or idx.added_vocab_end_index != idx.added_vocab_start_index
    ):
        return None
    out = embed_ids(
        input_ids.contiguous(),
        weight,
        idx.org_vocab_start_index,
        idx.org_vocab_end_index,
    )
    return tensor_model_parallel_all_reduce(out)
