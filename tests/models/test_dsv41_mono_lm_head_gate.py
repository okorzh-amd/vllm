# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which steps the DeepSeek-V4.1 fused LM head (`mono/lm_head/head.py`) serves,
by sampling parameters and speculative config. Host logic only: the gate reads
numpy arrays and no kernel runs, so these cases need no GPU."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm import SamplingParams
from vllm.models.deepseek_v41.amd.mono.lm_head import head as mono_head
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.sample.states import SamplingStates

VOCAB = 129280
NUM_REQS = 4
GREEDY = dict(temperature=0.0)
SAMPLED = dict(temperature=1.0, top_p=0.95, top_k=0)
NOT_SERVED = "temperature rows with a probabilistic draft"


def _sampler(*request_params: dict):
    """A sampler stand-in whose request i has `request_params[i]`, stored by
    vLLM's own `SamplingStates.add_request`; returns it and the params."""

    def column(dtype, fill=0):
        return SimpleNamespace(np=np.full(NUM_REQS, fill, dtype=dtype))

    states = SimpleNamespace(
        vocab_size=VOCAB,
        temperature=column(np.float32),
        top_p=column(np.float32, 1.0),
        top_k=column(np.int32, VOCAB),
        min_p=column(np.float32),
        seeds=column(np.int64),
        seeds_set=np.zeros(NUM_REQS, dtype=bool),
        num_logprobs=np.full(NUM_REQS, -1, dtype=np.int32),
    )
    params = [SamplingParams(max_tokens=16, **p) for p in request_params]
    for i, p in enumerate(params):
        SamplingStates.add_request(states, i, p)
    bias = object.__new__(LogitBiasState)
    bias.num_allowed_token_ids = column(np.int32)
    bias.num_logit_bias = column(np.int32)
    bias.restore_when_all_masked = column(np.int32)
    bias.num_stop_token_ids = column(np.int32)
    penalties = object.__new__(PenaltiesState)
    penalties.use_penalty = np.zeros(NUM_REQS, dtype=bool)
    bad_words = object.__new__(BadWordsState)
    bad_words.num_bad_words = column(np.int32)
    sampler = SimpleNamespace(
        sampling_states=states,
        logits_processors=[bias, penalties, bad_words],
        thinking_budget_state=SimpleNamespace(enabled=False),
        mono_req_ok=np.ones(NUM_REQS, dtype=bool),
        get_logprobs_dims=lambda idx: None,
    )
    for i, p in enumerate(params):
        sampler.mono_req_ok[i] = mono_head.unsupported_reason(sampler, i, p) is None
    return sampler, params


def _head(monkeypatch, sampler, draft, rejection):
    """The head of a TP2 engine. `draft` None: no speculation. `rejection`
    "synthetic" carries rates, as vLLM's RejectionSampler does."""
    monkeypatch.setattr(
        mono_head, "get_tp_group", lambda: SimpleNamespace(world_size=2)
    )
    lm_head = SimpleNamespace(
        shard_indices=SimpleNamespace(padded_org_vocab_start_index=0),
        num_embeddings_per_partition=VOCAB // 2,
        org_vocab_size=VOCAB,
    )
    spec = rejection_sampler = None
    if draft is not None:
        spec = SimpleNamespace(
            num_speculative_tokens=5,
            draft_sample_method=draft,
            rejection_sample_method=rejection,
        )
        rejection_sampler = SimpleNamespace(
            synthetic_conditional_rates=(
                torch.tensor([0.9, 0.8]) if rejection == "synthetic" else None
            )
        )
    return mono_head.MonoLmHead(
        SimpleNamespace(),
        SimpleNamespace(speculative_config=spec),
        SimpleNamespace(lm_head=lm_head),
        "cpu",
        sampler,
        rejection_sampler,
    )


def _batch(num_reqs: int, rows_per_req: int = 6):
    return SimpleNamespace(
        has_structured_output_reqs=False,
        num_reqs=num_reqs,
        has_prefill=False,
        logits_indices=torch.zeros(num_reqs * rows_per_req, dtype=torch.int64),
        dcp_local_seq_lens=None,
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
    )


@pytest.mark.parametrize(
    ("params", "reason"),
    [
        (GREEDY, None),
        (SAMPLED, None),  # top_k 0 is stored as the vocabulary size
        (dict(temperature=0.7, top_p=0.8), None),
        (dict(temperature=1.0, top_p=0.79), "top_p 0.79"),
        (dict(temperature=0.0, top_p=0.5), None),  # greedy: top_p is not read
        (dict(temperature=1.0, top_k=40), "top_k 40"),
        (dict(temperature=1.0, min_p=0.1), "min_p"),
        (dict(temperature=1.0, seed=7), "a per-request seed"),
        (dict(temperature=0.0, logprobs=1), "logprobs"),
    ],
)
def test_fused_lm_head_per_request_gate(params, reason):
    sampler, (request,) = _sampler(params)
    got = mono_head.unsupported_reason(sampler, 0, request)
    assert got == reason or (reason is not None and got.startswith(reason)), got


# (draft_sample_method, rejection_sample_method) -> temperature rows served.
# Greedy rows are served in every one of them.
_SPEC_CONFIGS = [
    (None, None, True),  # no speculation
    ("greedy", "standard", True),
    ("greedy", "block", False),
    ("probabilistic", "standard", False),
    ("probabilistic", "block", False),
    ("greedy", "synthetic", True),
    ("probabilistic", "synthetic", True),
]


@pytest.mark.parametrize(("draft", "rejection", "serves_sampled"), _SPEC_CONFIGS)
def test_fused_lm_head_serves_by_speculative_config(
    monkeypatch, draft, rejection, serves_sampled
):
    sampler, _ = _sampler(GREEDY, GREEDY)
    head = _head(monkeypatch, sampler, draft, rejection)
    assert head.sample_ok is serves_sampled
    head.begin(_batch(2), None, False)
    assert head.ineligible() is None
    assert head.eligible() == (True, False, False)

    sampler, _ = _sampler(SAMPLED, SAMPLED)
    head = _head(monkeypatch, sampler, draft, rejection)
    head.begin(_batch(2), None, False)
    if serves_sampled:
        assert head.ineligible() is None
        assert head.eligible() == (True, True, True)
    else:
        assert head.ineligible() == NOT_SERVED
        assert head.eligible() == (False, False, False)


def test_fused_lm_head_one_sampled_request_leaves_the_step_to_vllm(monkeypatch):
    """Probabilistic drafts with block rejection and real acceptance: a step is
    served only while every request of the batch is greedy, and a step that is
    not served returns before the local-shard GEMM."""
    sampler, _ = _sampler(GREEDY, GREEDY, SAMPLED)
    head = _head(monkeypatch, sampler, "probabilistic", "block")
    head.model.compute_logits_local = None  # not callable: must not be reached

    head.begin(_batch(2), None, False)  # the two greedy requests
    assert head.ineligible() is None

    head.begin(_batch(3), None, False)
    assert head.ineligible() == NOT_SERVED
    assert head.serve(torch.zeros(18, 8)) is False
    assert head.input_batch is None
    assert (head.num_served, head.num_fallback) == (0, 1)
    assert head.take(object()) is None
