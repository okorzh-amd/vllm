# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`VLLM_REPLICATE_EMBED` reaches the ROCm DeepSeek-V4.1 input embedding.

The embedding is built before the Engram layout and the decoder layers, so only
the head of `DeepseekV4Model.__init__` runs: the tests stop it right after the
embedding and check the table each TP rank would hold, that the DSpark drafter
ends up with the same module, and that the replicated lookup returns what the
vocab-sharded lookup plus all-reduce returns.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)

VOCAB, HIDDEN, TP = 1024, 256, 2


class _StopAfterEmbedding(Exception):
    pass


def _build_embedding(monkeypatch, tp_rank: int, tp_size: int = TP, vocab: int = VOCAB):
    from vllm.model_executor.layers import vocab_parallel_embedding
    from vllm.models.deepseek_v41.amd import model as amd_model

    monkeypatch.setattr(
        vocab_parallel_embedding,
        "get_tensor_model_parallel_world_size",
        lambda: tp_size,
    )
    monkeypatch.setattr(
        vocab_parallel_embedding, "get_tensor_model_parallel_rank", lambda: tp_rank
    )
    monkeypatch.setattr(
        amd_model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
    )
    monkeypatch.setattr(amd_model, "supports_mhc_overlap", lambda _: False)
    monkeypatch.setattr(amd_model, "_validate_pcp_config", lambda _: None)
    monkeypatch.setattr(amd_model, "_use_sequence_parallel", lambda _: False)
    # The aux streams are created before the embedding; no device is needed.
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)

    def stop(_config):
        raise _StopAfterEmbedding

    monkeypatch.setattr(amd_model.EngramLayout, "from_config", stop)

    hf_config = SimpleNamespace(
        vocab_size=vocab,
        hidden_size=HIDDEN,
        hc_eps=1e-6,
        hc_mult=4,
        rms_norm_eps=1e-6,
        index_topk=8,
        tie_word_embeddings=False,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        quant_config=None,
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
        kernel_config=SimpleNamespace(moe_backend="aiter"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
    )
    model = amd_model.DeepseekV4Model.__new__(amd_model.DeepseekV4Model)
    with pytest.raises(_StopAfterEmbedding):
        amd_model.DeepseekV4Model.__init__(
            model, vllm_config=vllm_config, prefix="model"
        )
    return model.embed_tokens


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("replicate", [False, True], ids=["sharded", "replicated"])
def test_embedding_follows_replicate_embed(
    replicate, tp_rank, monkeypatch, default_vllm_config
) -> None:
    monkeypatch.setenv("VLLM_REPLICATE_EMBED", "1" if replicate else "0")
    embed = _build_embedding(monkeypatch, tp_rank)

    assert embed.weight.shape[1] == HIDDEN
    if replicate:
        # The full table on every rank: a local gather, no all-reduce.
        assert embed.tp_size == 1
        assert embed.weight.shape[0] == VOCAB
        assert embed.shard_indices.org_vocab_start_index == 0
        assert embed.shard_indices.org_vocab_end_index == VOCAB
    else:
        # Each rank holds its share of the vocab.
        assert embed.tp_size == TP
        shard = VOCAB // TP
        assert embed.weight.shape[0] == shard
        assert embed.shard_indices.org_vocab_start_index == tp_rank * shard
        assert embed.shard_indices.org_vocab_end_index == (tp_rank + 1) * shard


@pytest.mark.parametrize("replicate", [False, True], ids=["sharded", "replicated"])
def test_replicated_embedding_is_logged(
    replicate, monkeypatch, default_vllm_config
) -> None:
    """One info line per worker proves engagement in a served run."""
    from vllm.models.deepseek_v41.amd import model as amd_model

    records: list[str] = []
    monkeypatch.setattr(
        amd_model.logger, "info", lambda msg, *args: records.append(msg % args)
    )
    monkeypatch.setenv("VLLM_REPLICATE_EMBED", "1" if replicate else "0")
    _build_embedding(monkeypatch, tp_rank=1)
    hits = [r for r in records if "input embedding is replicated" in r]
    assert len(hits) == (1 if replicate else 0)
    if replicate:
        assert f"{VOCAB} rows" in hits[0]


@pytest.mark.parametrize("replicate", [False, True], ids=["sharded", "replicated"])
def test_draft_shares_target_embedding(
    replicate, monkeypatch, default_vllm_config
) -> None:
    """The DSpark drafter builds a sharded placeholder table and declares
    `has_own_embed_tokens = False`; the speculator loader must replace it with
    the target's module, so the draft lookup is local when the target's is."""
    from vllm.model_executor.layers import vocab_parallel_embedding
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )
    from vllm.models.deepseek_v41.amd import dspark
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    monkeypatch.setenv("VLLM_REPLICATE_EMBED", "1" if replicate else "0")
    target_embed = _build_embedding(monkeypatch, tp_rank=1)
    assert dspark.DSparkDeepseekV4ForCausalLM.has_own_embed_tokens is False

    # What DSparkDeepseekV4Model.__init__ builds for itself on this rank.
    draft_inner = torch.nn.Module()
    draft_inner.embed_tokens = VocabParallelEmbedding(VOCAB, HIDDEN)
    assert draft_inner.embed_tokens.tp_size == TP
    draft = SimpleNamespace(has_own_embed_tokens=False, model=draft_inner)
    target_inner = SimpleNamespace(embed_tokens=target_embed)

    monkeypatch.setattr(eagle_utils, "in_single_pp_stage", lambda: True)
    eagle_utils.maybe_share_target_embed(draft, draft_inner, target_inner)

    assert draft_inner.embed_tokens is target_embed
    assert draft_inner.embed_tokens.tp_size == (1 if replicate else TP)
    ids = torch.tensor([0, 5, VOCAB - 1])
    if replicate:
        # A local gather: any collective here would raise.
        def no_collective(_x):
            raise AssertionError("replicated embedding must not all-reduce")

        monkeypatch.setattr(
            vocab_parallel_embedding, "tensor_model_parallel_all_reduce", no_collective
        )
        torch.nn.init.normal_(target_embed.weight)
        out = draft_inner.embed_tokens(ids)
        assert torch.equal(out, target_embed.weight[ids])


def _positive_zero(x: torch.Tensor) -> torch.Tensor:
    """Map -0.0 to +0.0 and leave every other bit pattern alone."""
    bits = x.contiguous().view(torch.int16).clone()
    bits[bits == -32768] = 0
    return bits


def _sharded_lookup(monkeypatch, table: torch.Tensor, ids: torch.Tensor, tp_size: int):
    """What `VocabParallelEmbedding` computes at `tp_size`: every rank's masked
    shard lookup, summed in rank order as the all-reduce does."""
    from vllm.model_executor.layers import vocab_parallel_embedding
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    mask_fn = vocab_parallel_embedding.get_masked_input_and_mask
    monkeypatch.setattr(
        vocab_parallel_embedding,
        "get_masked_input_and_mask",
        getattr(mask_fn, "_torchdynamo_orig_callable", mask_fn),
    )
    monkeypatch.setattr(
        vocab_parallel_embedding, "tensor_model_parallel_all_reduce", lambda x: x
    )
    monkeypatch.setattr(
        vocab_parallel_embedding,
        "get_tensor_model_parallel_world_size",
        lambda: tp_size,
    )
    total = None
    rows = 0
    for rank in range(tp_size):
        monkeypatch.setattr(
            vocab_parallel_embedding,
            "get_tensor_model_parallel_rank",
            lambda r=rank: r,
        )
        shard = VocabParallelEmbedding(
            table.shape[0], table.shape[1], params_dtype=table.dtype
        )
        assert shard.tp_size == tp_size and not shard.use_fused_embedding
        shard.weight_loader(shard.weight, table)
        rows += shard.shard_indices.num_org_elements
        part = shard(ids)
        total = part if total is None else total + part
    assert rows == table.shape[0]
    return total


def _replicated_lookup(monkeypatch, table: torch.Tensor, ids: torch.Tensor):
    from vllm.model_executor.layers import vocab_parallel_embedding
    from vllm.model_executor.layers.fused_embed_norm import make_input_embedding

    def no_collective(_x):
        raise AssertionError("replicated embedding must not all-reduce")

    monkeypatch.setenv("VLLM_REPLICATE_EMBED", "1")
    monkeypatch.setattr(
        vocab_parallel_embedding, "tensor_model_parallel_all_reduce", no_collective
    )
    embed = make_input_embedding(
        table.shape[0], table.shape[1], params_dtype=table.dtype
    )
    assert embed.tp_size == 1
    embed.weight_loader(embed.weight, table)
    return embed(ids)


@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize("vocab", [1024, 1000])
def test_replicated_lookup_matches_sharded_sum(
    tp_size, vocab, monkeypatch, default_vllm_config
) -> None:
    """Random bf16 table with signed zeros: replicated == sharded + all-reduce,
    bit for bit, except that the all-reduce turns -0.0 into +0.0."""
    gen = torch.Generator().manual_seed(tp_size * 100003 + vocab)
    table = torch.randn(vocab, 48, generator=gen).to(torch.bfloat16)
    table[torch.rand(vocab, 48, generator=gen) < 0.02] = -0.0
    table[torch.rand(vocab, 48, generator=gen) < 0.02] = 0.0
    neg_zero = table.view(torch.int16) == -32768
    assert neg_zero.any()
    # Every row once, then decode-like (6 / 7 rows) and repeated ids.
    ids = torch.cat(
        [
            torch.arange(vocab),
            torch.randint(0, vocab, (7,), generator=gen),
            torch.tensor([0, 0, vocab - 1, vocab - 1, vocab // tp_size]),
        ]
    )
    sharded = _sharded_lookup(monkeypatch, table, ids, tp_size)
    replicated = _replicated_lookup(monkeypatch, table, ids)

    assert replicated.dtype == sharded.dtype == torch.bfloat16
    assert torch.equal(replicated.view(torch.int16), table[ids].view(torch.int16))
    assert torch.equal(_positive_zero(replicated), _positive_zero(sharded))
    # The only bitwise difference is the sign of zero.
    differs = replicated.view(torch.int16) != sharded.view(torch.int16)
    assert torch.equal(differs, neg_zero[ids])
