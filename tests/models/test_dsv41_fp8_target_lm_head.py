# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`speculative_config.target_lm_head_quantization` of the DeepSeek-V4.1 ROCm
model: the target's logits run on the DSpark drafter's fp8 copy of the lm_head.

The gating, and that the target's logits are the drafter's fp8 path bit for bit
(one module). With a GPU the platform's fp8 kernel runs; without one it is
replaced by an emulation, so the logic is covered on CPU as well. How close
the fp8 copy is to the bf16 head is covered in
`tests/v1/worker/test_gpu_draft_lm_head.py`.
"""

import dataclasses
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

import vllm.config.speculative as speculative
from vllm.config import ParallelConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online import fp8
from vllm.model_executor.layers.quantization.online.lm_head import (
    quantized_lm_head_copy,
    refresh_quantized_lm_heads,
    restore_quantized_lm_heads,
    share_source_lm_heads,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.deepseek_v41.amd.model import DeepseekV41LLMForCausalLM
from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.utils import (
    share_quantized_lm_head_with_target,
)
from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.utils import share_target_lm_head

GPU = torch.cuda.is_available()
DEVICE = "cuda" if GPU else "cpu"
# Not a multiple of the vocab padding, so the head has padded rows.
VOCAB, HIDDEN = 4000, 512


class _Fp8EmulationKernel:
    """CPU stand-in for the per-token fp8 scaled-mm kernel: the dequantized
    weight, and the input quantized to fp8 with one scale per row."""

    def input_quant_key(self):
        return None

    def process_weights_after_loading(self, layer):
        pass

    def apply_weights(self, layer, x, bias=None):
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        xf = x.float()
        scale = xf.abs().amax(-1, keepdim=True).clamp_min(1e-12) / fp8_max
        xq = (xf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        # layer.weight is [K, N] fp8, weight_scale [N, 1].
        w = layer.weight.float().t() * layer.weight_scale.float()
        return ((xq.float() * scale) @ w.t()).to(x.dtype)


@pytest.fixture
def env(request, monkeypatch):
    """What LogitsProcessor and the online fp8 method read from their
    surroundings: the current config and one TP rank."""
    model_config = SimpleNamespace(dtype=torch.bfloat16, head_dtype=torch.bfloat16)
    current = SimpleNamespace(model_config=model_config)
    monkeypatch.setattr(fp8, "get_current_vllm_config", lambda: current)
    if GPU:
        request.getfixturevalue("default_vllm_config")
        request.getfixturevalue("dist_init")
        return
    import vllm.distributed.parallel_state as parallel_state
    import vllm.model_executor.layers.logits_processor as logits_processor

    tp = SimpleNamespace(rank_in_group=0, world_size=1, device_group=None)
    monkeypatch.setattr(parallel_state, "_TP", tp)
    monkeypatch.setattr(logits_processor, "get_current_vllm_config", lambda: current)
    monkeypatch.setattr(
        fp8, "init_fp8_linear_kernel", lambda **kwargs: _Fp8EmulationKernel()
    )


def _bf16_head(seed: int = 0, vocab: int = VOCAB) -> ParallelLMHead:
    head = ParallelLMHead(vocab, HIDDEN, disable_tp=True)
    gen = torch.Generator().manual_seed(seed)
    head.weight.data.copy_(torch.randn(head.weight.shape, generator=gen) * 0.02)
    head.weight.data[vocab:] = 0  # padded rows
    return head.to(DEVICE, torch.bfloat16)


def _target(head: nn.Module | None = None) -> DeepseekV41LLMForCausalLM:
    """The logits part of the model: the layers are not needed here."""
    target = object.__new__(DeepseekV41LLMForCausalLM)
    nn.Module.__init__(target)
    target.lm_head = _bf16_head() if head is None else head
    target.logits_processor = LogitsProcessor(VOCAB)
    return target


def _drafter(target: nn.Module) -> tuple[nn.Module, nn.Module]:
    """A drafter as `load_dspark_model` leaves it with
    `draft_lm_head_quantization="fp8"`: its lm_head is the target's fp8 copy."""
    drafter = nn.Module()
    drafter.has_own_lm_head = False
    head = share_target_lm_head(drafter, target.lm_head, "fp8")
    assert head is drafter.lm_head and head is not target.lm_head
    drafter.logits_processor = LogitsProcessor(VOCAB)
    return drafter, head


def _hidden(rows: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(rows)
    return torch.randn(rows, HIDDEN, generator=gen).to(DEVICE, torch.bfloat16)


def _spec(
    draft="fp8",
    target="fp8",
    arch="DSparkV41DraftModel",
    head_dtype=torch.bfloat16,
):
    return SimpleNamespace(
        dspark_draft_topk=None,
        quantization=None,
        draft_lm_head_quantization=draft,
        target_lm_head_quantization=target,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(vocab_size=VOCAB),
            architectures=[arch],
            dtype=torch.bfloat16,
            head_dtype=torch.bfloat16,
        ),
        target_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41"),
            dtype=torch.bfloat16,
            head_dtype=head_dtype,
        ),
        num_speculative_tokens=5,
    )


def test_option_is_opt_in_and_dspark_only():
    fields = {f.name: f for f in dataclasses.fields(speculative.SpeculativeConfig)}
    assert fields["target_lm_head_quantization"].default is None
    assert "target_lm_head_quantization" in speculative._METHOD_SPECIFIC_OPTIONS
    assert "target_lm_head_quantization" in DSparkSpeculatorConfig.supported_options
    # Other speculators reject it through the method-specific option check.
    assert "target_lm_head_quantization" not in EagleSpeculatorConfig.supported_options


def test_apply_options_gates():
    apply = DSparkSpeculatorConfig.apply_options
    apply(_spec())
    apply(_spec(target=None))
    apply(_spec(draft=None, target=None))
    apply(_spec(target=None, arch="DSparkDraftModel"))
    with pytest.raises(ValueError, match="needs the same draft_lm_head_quantization"):
        apply(_spec(draft=None))
    with pytest.raises(ValueError, match="needs the same draft_lm_head_quantization"):
        apply(_spec(draft="nvfp4"))
    with pytest.raises(ValueError, match="DeepSeek-V4.1 DSpark drafter"):
        apply(_spec(arch="DSparkDraftModel"))
    with pytest.raises(ValueError, match="head_dtype"):
        apply(_spec(head_dtype=torch.float32))


def test_loader_gates(env):
    target = _target()
    drafter, head = _drafter(target)
    # A target without the hook: every model but the DeepSeek-V4.1 ROCm one.
    with pytest.raises(ValueError, match="needs a target that can run"):
        share_quantized_lm_head_with_target(nn.Linear(2, 2), drafter, head, "fp8")
    # The drafter kept or built its own head (`share_target_lm_head` -> None).
    with pytest.raises(ValueError, match="needs a target that can run"):
        share_quantized_lm_head_with_target(target, drafter, None, "fp8")
    # A head that is not the one installed on the drafter.
    other = nn.Module()
    other.lm_head = target.lm_head
    with pytest.raises(ValueError, match="needs a target that can run"):
        share_quantized_lm_head_with_target(target, other, head, "fp8")
    assert target._quantized_lm_head is None

    share_quantized_lm_head_with_target(target, drafter, head, "fp8")
    assert target._quantized_lm_head == (head,)


@pytest.mark.parametrize("option", [None, "fp8"])
def test_load_dspark_model_hands_the_copy_to_the_target(env, option):
    """`load_dspark_model` gives the target the drafter's copy only with the
    option; `draft_lm_head_quantization` alone leaves the target alone."""
    target = _target()
    target.model = SimpleNamespace(embed_tokens=nn.Embedding(VOCAB, 8))
    drafter = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=nn.Embedding(VOCAB, 8)),
        has_own_embed_tokens=False,
        has_own_lm_head=False,
    )
    draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="deepseek_v41"),
        get_vocab_size=Mock(return_value=VOCAB),
    )
    spec = SimpleNamespace(
        draft_model_config=draft_model_config,
        draft_parallel_config=SimpleNamespace(tensor_parallel_size=1),
        moe_backend=None,
        attention_backend=None,
        kv_cache_dtype=None,
        draft_load_config=None,
        draft_lm_head_quantization="fp8",
        target_lm_head_quantization=option,
        draft_enable_eplb=True,
        resolved_draft_num_redundant_experts=None,
    )
    spec.apply_draft_eplb_overrides = partial(
        speculative.SpeculativeConfig.apply_draft_eplb_overrides, spec
    )
    spec.apply_draft_overrides = partial(
        speculative.SpeculativeConfig.apply_draft_overrides, spec
    )
    vllm_config = SimpleNamespace(
        speculative_config=spec,
        parallel_config=ParallelConfig(),
        attention_config=SimpleNamespace(backend=None),
        cache_config=SimpleNamespace(),
        load_config=SimpleNamespace(load_format="auto"),
        model_config=SimpleNamespace(get_vocab_size=Mock(return_value=VOCAB)),
    )

    def fake_replace(config, **changes):
        return SimpleNamespace(**{**vars(config), **changes})

    models = "vllm.model_executor.models"
    with (
        patch.object(dspark_utils, "replace", side_effect=fake_replace),
        patch("vllm.compilation.backends.set_model_tag", return_value=nullcontext()),
        patch("vllm.model_executor.model_loader.get_model", return_value=drafter),
        patch(f"{models}.qwen3_dflash.dflash_has_any_non_causal", return_value=False),
        patch(f"{models}.utils.get_draft_quant_config", return_value=None),
    ):
        loaded = dspark_utils.load_dspark_model(target, vllm_config)

    assert loaded is drafter and loaded.lm_head is not target.lm_head
    if option is None:
        assert target._quantized_lm_head is None
    else:
        assert target._quantized_lm_head == (loaded.lm_head,)


def test_model_gates(env):
    target = _target()
    _, head = _drafter(target)
    with pytest.raises(ValueError, match="quantized copy of this rank"):
        target.use_quantized_lm_head(target.lm_head, "fp8")  # the bf16 head
    small = _target(_bf16_head(vocab=2000))
    with pytest.raises(ValueError, match="quantized copy of this rank"):
        small.use_quantized_lm_head(head, "fp8")  # another vocabulary
    missing = _target(nn.Identity())  # PPMissingLayer on a non-last PP rank
    with pytest.raises(ValueError, match="quantized copy of this rank"):
        missing.use_quantized_lm_head(head, "fp8")
    for model in (target, small, missing):
        assert model._quantized_lm_head is None


def test_default_keeps_the_bf16_head(env):
    target = _target()
    _drafter(target)  # draft_lm_head_quantization alone leaves the target alone
    for rows in (1, 6, 12):
        hidden = _hidden(rows)
        ref = target.logits_processor(target.lm_head, hidden)
        assert torch.equal(target.compute_logits(hidden), ref)
        ref = target.logits_processor(target.lm_head, hidden, skip_gather=True)
        assert torch.equal(target.compute_logits_local(hidden), ref)


def test_target_logits_are_the_drafter_fp8_path(env):
    target = _target()
    drafter, head = _drafter(target)
    bf16_weight = target.lm_head.weight.detach().clone()
    keys = set(target.state_dict())
    target.use_quantized_lm_head(head, "fp8")

    # One copy, owned by the drafter: not a submodule of the target, and the
    # bf16 head stays as it was loaded (a reload re-derives the copy from it).
    assert target._quantized_lm_head[0] is drafter.lm_head
    assert isinstance(head.quant_method, fp8.Fp8PtpcOnlineLinearMethod)
    assert all(module is not head for module in target.modules())
    assert set(target.state_dict()) == keys
    assert torch.equal(target.lm_head.weight, bf16_weight)

    for rows in (1, 6, 7, 12, 18, 64):
        hidden = _hidden(rows)
        draft_path = drafter.logits_processor(drafter.lm_head, hidden)
        logits = target.compute_logits(hidden)
        assert logits.shape == (rows, VOCAB) and logits.dtype == torch.bfloat16
        assert torch.equal(logits, draft_path), rows
        local = target.compute_logits_local(hidden)
        assert torch.equal(local[:, :VOCAB], draft_path), rows
        # Not the bf16 head's logits, but close to them.
        ref = target.logits_processor(target.lm_head, hidden).float()
        assert not torch.equal(logits.float(), ref)
        assert (logits.float() - ref).norm() / ref.norm() < 0.05, rows


def test_refresh_follows_the_target(env):
    target = _target()
    drafter, head = _drafter(target)
    target.use_quantized_lm_head(head, "fp8")
    hidden = _hidden(12)
    before = target.compute_logits(hidden).clone()

    target.lm_head.weight.data.copy_(_bf16_head(seed=7).weight)
    refresh_quantized_lm_heads(drafter)  # as after a target weight update

    assert target._quantized_lm_head[0] is head is drafter.lm_head
    after = target.compute_logits(hidden)
    assert not torch.equal(after, before)
    fresh = quantized_lm_head_copy(target.lm_head, "fp8")
    assert torch.equal(after, target.logits_processor(fresh, hidden))


def test_draft_weight_update_keeps_the_target_on_the_copy(env):
    """A draft weight update swaps the drafter's copy for the source head and
    restores it afterwards: the target keeps computing on the copy."""
    target = _target()
    drafter, head = _drafter(target)
    target.use_quantized_lm_head(head, "fp8")
    hidden = _hidden(6)
    ref = target.compute_logits(hidden).clone()

    share_source_lm_heads(drafter)
    assert drafter.lm_head is target.lm_head
    assert torch.equal(target.compute_logits(hidden), ref)
    restore_quantized_lm_heads(drafter)
    assert drafter.lm_head is head is target._quantized_lm_head[0]
    assert torch.equal(target.compute_logits(hidden), ref)
