import logging
from copy import deepcopy
from dataclasses import replace
from test.nn.attention.attention_test import BF16_ATOL, BF16_RTOL
from typing import Optional, cast

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard, init_device_mesh

from olmo_core.config import DType
from olmo_core.distributed.checkpoint import (
    load_model_and_optim_state,
    save_model_and_optim_state,
)
from olmo_core.distributed.parallel import (
    DataParallelConfig,
    DataParallelType,
    build_world_mesh,
)
from olmo_core.distributed.utils import get_full_tensor, get_world_size
from olmo_core.nn.attention import (
    AttentionBackendName,
    AttentionConfig,
    GatedDeltaNetConfig,
    RingAttentionLoadBalancerType,
    SlidingWindowAttentionConfig,
)
from olmo_core.nn.attention.ring import (
    RingContextParallelStyle,
    UlyssesContextParallelStyle,
)
from olmo_core.nn.feed_forward import ActivationFunction, FeedForwardConfig
from olmo_core.nn.layer_norm import LayerNorm, LayerNormConfig, LayerNormType
from olmo_core.nn.lm_head import LMHeadConfig
from olmo_core.nn.moe import MoEConfig, MoERouterConfig, MoEType
from olmo_core.nn.rope import RoPEConfig
from olmo_core.nn.transformer import (
    MoEHybridTransformerBlockBase,
    MoEReorderedNormTransformerBlock,
    MoETransformer,
    MoETransformerBlock,
    TransformerBlockConfig,
    TransformerBlockType,
    TransformerConfig,
    TransformerType,
)
from olmo_core.testing import (
    BACKENDS,
    FLASH_2_MARKS,
    FLASH_3_MARKS,
    GPU_MARKS,
    TE_MARKS,
    requires_flash_attn_2,
    requires_multi_gpu,
    run_distributed_test,
)
from olmo_core.testing.utils import FLA_MARKS, has_fla
from olmo_core.utils import get_default_device, seed_all

log = logging.getLogger(__name__)


class _PregatingTestExperts(nn.Module):
    def forward(
        self,
        x: torch.Tensor,
        expert_weights: torch.Tensor,
        expert_indices: torch.Tensor,
        batch_size_per_expert: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        del batch_size_per_expert, kwargs
        weighted_expert_id = (expert_weights * (expert_indices.to(expert_weights.dtype) + 1)).sum(
            dim=-1, keepdim=True
        )
        return x * weighted_expert_id.to(x.dtype)


def _get_small_pregating_config() -> TransformerConfig:
    return TransformerConfig.smallmoe(
        vocab_size=128,
        d_model=32,
        n_layers=3,
        n_heads=4,
        num_experts=4,
        top_k=2,
        attn_backend=AttentionBackendName.torch,
    )


@pytest.mark.parametrize(
    "init_device, device",
    [
        pytest.param("cpu", "cuda", id="cpu->cuda", marks=GPU_MARKS),
        pytest.param("cpu", "cpu", id="cpu->cpu"),
    ],
)
def test_small_llama2_builder_config(init_device, device):
    config = TransformerConfig.llama2_271M(vocab_size=50257)
    log.info(config)
    model = config.build(init_device=init_device)
    model.init_weights(device=torch.device(device))

    # Make sure num params estimate is correct.
    num_actual_params = 0
    for _, p in model.named_parameters():
        num_actual_params += p.numel()
    assert config.num_params == num_actual_params
    assert model.num_params == num_actual_params

    for module in model.modules():
        # Make sure there are no biases anywhere and layer norm weights are all 1.
        if isinstance(module, (nn.Linear, LayerNorm)):
            assert module.bias is None
        if isinstance(module, LayerNorm):
            assert module.weight is not None
            assert (module.weight == 1).all()

    # Make sure block_idx is set correctly.
    assert model.blocks["0"].block_idx == 0
    assert model.blocks[str(len(model.blocks) - 1)].block_idx == len(model.blocks) - 1


def test_moe_pregating_is_opt_in_and_checkpoint_compatible():
    standard_config = _get_small_pregating_config()
    assert isinstance(standard_config.block, TransformerBlockConfig)
    assert standard_config.block.feed_forward_moe is not None
    assert standard_config.block.feed_forward_moe.router.pregating is False

    pregated_config = deepcopy(standard_config)
    assert isinstance(pregated_config.block, TransformerBlockConfig)
    assert pregated_config.block.feed_forward_moe is not None
    pregated_config.block.feed_forward_moe.router.pregating = True

    standard_model = standard_config.build(init_device="cpu")
    pregated_model = pregated_config.build(init_device="cpu")
    assert isinstance(standard_model, MoETransformer)
    assert isinstance(pregated_model, MoETransformer)
    assert standard_model.pregating_enabled is False
    assert pregated_model.pregating_enabled is True
    assert standard_model.num_params == pregated_model.num_params
    assert standard_model.state_dict().keys() == pregated_model.state_dict().keys()

    # Pregating changes when routers execute, not where their parameters are registered.
    # This keeps ordinary checkpoints strictly loadable in both directions.
    pregated_model.load_state_dict(standard_model.state_dict(), strict=True)
    standard_model.load_state_dict(pregated_model.state_dict(), strict=True)


def test_moe_pregating_routes_one_layer_ahead_with_gradients_and_aux_losses():
    config = _get_small_pregating_config()
    assert isinstance(config.block, TransformerBlockConfig)
    assert config.block.feed_forward_moe is not None
    config.block.feed_forward_moe.router.pregating = True

    model = config.build(init_device="cpu")
    assert isinstance(model, MoETransformer)
    model.init_weights(device=torch.device("cpu"), max_seq_len=16, max_local_microbatch_size=16)

    router_inputs: dict[str, list[torch.Tensor]] = {str(i): [] for i in range(3)}
    handles = []
    for block_key, block in model.blocks.items():
        block = cast(MoEReorderedNormTransformerBlock, block)
        block.feed_forward_moe.experts = _PregatingTestExperts()

        def capture_router_input(module, args, kwargs, *, key=block_key):
            del module, kwargs
            router_inputs[key].append(args[0].detach().clone())

        handles.append(
            block.router.register_forward_pre_hook(capture_router_input, with_kwargs=True)
        )

    input_ids = torch.randint(0, config.vocab_size, (2, 4))
    output = model(input_ids, labels=input_ids, loss_div_factor=1.0)
    assert output.loss is not None
    output.loss.backward()

    for handle in handles:
        handle.remove()

    # Every router runs exactly once. Routers 0 and 1 both run in the first layer
    # on the same hidden state; router 2 runs in the second layer for the final layer.
    assert all(len(inputs) == 1 for inputs in router_inputs.values())
    torch.testing.assert_close(router_inputs["0"][0], router_inputs["1"][0])
    assert not torch.equal(router_inputs["1"][0], router_inputs["2"][0])

    for block in model.blocks.values():
        block = cast(MoEReorderedNormTransformerBlock, block)
        assert block.router.weight.grad is not None
        assert torch.count_nonzero(block.router.weight.grad) > 0

    metrics = model.compute_auxiliary_metrics()
    for block_idx in range(3):
        assert torch.isfinite(metrics[f"block {block_idx:02d}/load balancing loss"][0])
        assert torch.isfinite(metrics[f"block {block_idx:02d}/router Z loss"][0])


@pytest.mark.parametrize(
    "block_type",
    [
        TransformerBlockType.moe,
        TransformerBlockType.moe_reordered_norm,
        TransformerBlockType.moe_hybrid,
        TransformerBlockType.moe_hybrid_reordered_norm,
    ],
)
def test_moe_pregating_supported_by_all_moe_block_types(block_type: TransformerBlockType):
    if block_type in {
        TransformerBlockType.moe_hybrid,
        TransformerBlockType.moe_hybrid_reordered_norm,
    }:
        config = TransformerConfig.small_hybrid_moe(
            vocab_size=128, d_model=32, n_layers=3, n_heads=4
        )
    else:
        config = _get_small_pregating_config()

    assert isinstance(config.block, TransformerBlockConfig)
    assert config.block.feed_forward_moe is not None
    config.block.name = block_type
    config.block.feed_forward_moe.router.pregating = True

    model = config.build(init_device="cpu")
    for block in model.blocks.values():
        block = cast(MoETransformerBlock, block)
        block.feed_forward_moe.experts = _PregatingTestExperts()

    input_ids = torch.randint(0, config.vocab_size, (2, 4))
    output = model(input_ids, labels=input_ids, loss_div_factor=1.0)
    assert output.loss is not None
    output.loss.backward()
    assert all(
        cast(MoETransformerBlock, block).router.weight.grad is not None
        for block in model.blocks.values()
    )


def check_ngpt_matrices(model: nn.Module, d_model: int):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            assert module.bias is None

            w = module.weight
            if isinstance(w, DTensor):
                w = w.full_tensor()

            if w.shape[1] == d_model and "attention.w_out" not in name:
                pass
            elif w.shape[0] == d_model:
                w = w.transpose(0, 1)
            else:
                continue

            log.info(f"Checking norm for '{name}'")
            norm = torch.linalg.vector_norm(w, dim=1)
            torch.testing.assert_close(norm, torch.ones_like(norm))


@pytest.mark.parametrize(
    "init_device, device",
    [
        pytest.param("cpu", "cuda", id="cpu->cuda", marks=GPU_MARKS),
        pytest.param("cpu", "cpu", id="cpu->cpu"),
    ],
)
def test_small_ngpt_builder_config(init_device, device):
    config = TransformerConfig.ngpt_271M(vocab_size=50257)
    model = config.build(init_device=init_device)
    model.init_weights(device=torch.device(device))

    # Make sure num params estimate is correct.
    num_actual_params = 0
    for _, p in model.named_parameters():
        num_actual_params += p.numel()
    assert config.num_params == num_actual_params
    assert model.num_params == num_actual_params

    # Make sure block_idx is set correctly.
    assert model.blocks["0"].block_idx == 0
    assert model.blocks[str(len(model.blocks) - 1)].block_idx == len(model.blocks) - 1

    # Make sure all weights are normalized in the embedding dimension.
    check_ngpt_matrices(model, config.d_model)


def run_ngpt_with_fsdp2():
    config = TransformerConfig.ngpt_271M(vocab_size=50257)
    model = config.build(
        init_device="meta",
    )
    model.apply_fsdp()
    model.init_weights(max_seq_len=1024, device=get_default_device())
    optim = torch.optim.Adam(model.parameters())

    # Take an optimizer step.
    model(input_ids=torch.randint(0, 50257, (2, 128))).sum().backward()
    optim.step()

    # Re-normalize weights.
    model.normalize_matrices()  # type: ignore

    # Check that the re-normalization was successful.
    check_ngpt_matrices(model, config.d_model)


@requires_multi_gpu
def test_ngpt_with_fsdp2():
    run_distributed_test(run_ngpt_with_fsdp2, backend="nccl", start_method="spawn")


def get_transformer_config(
    architecture: str,
    dtype: torch.dtype = torch.float32,
    attn_backend: Optional[AttentionBackendName] = None,
    swa: Optional[SlidingWindowAttentionConfig] = None,
) -> TransformerConfig:
    config: TransformerConfig
    if architecture == "olmo2":
        config = TransformerConfig.olmo2_190M(
            vocab_size=16_000,
            n_layers=2,
            fused_ops=False,
            attn_backend=attn_backend,
            dtype=DType.from_pt(dtype),
            sliding_window=swa,
        )
    elif architecture == "llama":
        config = TransformerConfig.llama2_271M(
            vocab_size=16_000,
            n_layers=2,
            fused_ops=False,
            attn_backend=attn_backend,
            dtype=DType.from_pt(dtype),
            sliding_window=swa,
        )
    elif architecture == "gdn":
        assert has_fla, "GDN requires FLa"
        assert attn_backend is None, "GDN does not support attention backends"
        layer_norm = LayerNormConfig(name=LayerNormType.rms, bias=False)
        config = TransformerConfig(
            d_model=256,
            vocab_size=16_000,
            n_layers=2,
            block=TransformerBlockConfig(
                name=TransformerBlockType.reordered_norm,
                sequence_mixer=GatedDeltaNetConfig(n_heads=8),
                layer_norm=layer_norm,
                feed_forward=FeedForwardConfig(hidden_size=512, bias=False),
            ),
            lm_head=LMHeadConfig(layer_norm=layer_norm, bias=False),
        )
    else:
        raise NotImplementedError(architecture)

    return config


def get_transformer_inputs() -> torch.Tensor:
    return torch.arange(0, 128).unsqueeze(0)


def run_tensor_parallel_transformer(checkpoint_dir, outputs_path, architecture: str):
    device = get_default_device()
    config = get_transformer_config(architecture)
    input_ids = get_transformer_inputs().to(device)

    mesh = init_device_mesh(
        device.type,
        (get_world_size(),),
        mesh_dim_names=("tp",),
    )

    model = config.build()
    model.apply_tp(mesh["tp"])
    model.init_weights(device=device, max_seq_len=512)
    load_model_and_optim_state(checkpoint_dir, model)

    logits = model(input_ids=input_ids)

    loss = logits.sum()
    loss.backward()

    og_logits = torch.load(outputs_path, map_location=device)
    torch.testing.assert_close(og_logits, get_full_tensor(logits))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("architecture", ["olmo2", "llama"])
def test_tensor_parallel_transformer(backend: str, architecture: str, tmp_path):
    device = torch.device("cuda") if "nccl" in backend else torch.device("cpu")
    config = get_transformer_config(architecture)
    model = config.build()
    model.init_weights(device=device, max_seq_len=512)
    input_ids = get_transformer_inputs().to(device)
    logits = model(input_ids=input_ids)

    outputs_path = tmp_path / "logits.pt"
    torch.save(logits, outputs_path)

    checkpoint_dir = tmp_path / "checkpoint"
    save_model_and_optim_state(checkpoint_dir, model)

    run_distributed_test(
        run_tensor_parallel_transformer,
        backend=backend,
        start_method="spawn",
        func_args=(
            checkpoint_dir,
            outputs_path,
            architecture,
        ),
    )


def run_context_parallel_transformer_ring(checkpoint_dir, outputs_path, architecture: str):
    device = get_default_device()
    config = get_transformer_config(
        architecture, dtype=torch.bfloat16, attn_backend=AttentionBackendName.flash_2
    )

    mesh = init_device_mesh(
        device.type,
        (get_world_size(),),
        mesh_dim_names=("cp",),
    )

    model = config.build()
    ring_style = RingContextParallelStyle(load_balancer=RingAttentionLoadBalancerType.zig_zag)
    model.apply_cp(mesh["cp"], ring=ring_style)
    model.init_weights(device=device, max_seq_len=512)
    load_model_and_optim_state(checkpoint_dir, model)

    input_ids = get_transformer_inputs().to(device)
    local_logits = model(input_ids=input_ids)
    logits = DTensor.from_local(local_logits, mesh, (Shard(1),))

    og_logits = torch.load(outputs_path, map_location=device)
    torch.testing.assert_close(og_logits, get_full_tensor(logits), rtol=BF16_RTOL, atol=BF16_ATOL)


@requires_multi_gpu
@requires_flash_attn_2
@pytest.mark.parametrize("architecture", ["olmo2"])
@pytest.mark.skip("known precision issues with ring-flash-attn")
def test_context_parallel_transformer_ring(architecture: str, tmp_path):
    seed_all(0)
    device = torch.device("cuda")
    config = get_transformer_config(
        architecture, dtype=torch.bfloat16, attn_backend=AttentionBackendName.flash_2
    )

    model = config.build()
    model.init_weights(device=device, max_seq_len=512)
    input_ids = get_transformer_inputs().to(device)
    logits = model(input_ids=input_ids)

    outputs_path = tmp_path / "logits.pt"
    torch.save(logits, outputs_path)

    checkpoint_dir = tmp_path / "checkpoint"
    save_model_and_optim_state(checkpoint_dir, model)

    run_distributed_test(
        run_context_parallel_transformer_ring,
        backend="nccl",
        start_method="spawn",
        func_args=(
            checkpoint_dir,
            outputs_path,
            architecture,
        ),
    )


def run_context_parallel_transformer_ulysses(
    checkpoint_dir, outputs_path, architecture: str, backend_name: Optional[AttentionBackendName]
):
    device = get_default_device()
    config = get_transformer_config(architecture, dtype=torch.bfloat16, attn_backend=backend_name)

    mesh = init_device_mesh(
        device.type,
        (get_world_size(),),
        mesh_dim_names=("cp",),
    )

    model = config.build()
    model.apply_cp(mesh["cp"], uly=UlyssesContextParallelStyle())
    model.init_weights(device=device, max_seq_len=512)
    load_model_and_optim_state(checkpoint_dir, model)

    input_ids = get_transformer_inputs().to(device)
    local_logits = model(input_ids=input_ids)
    logits = DTensor.from_local(local_logits, mesh, (Shard(1),))

    og_logits = torch.load(outputs_path, map_location=device)
    tol_scale = 2.0  # requires slightly more tolerance than default
    torch.testing.assert_close(
        og_logits, get_full_tensor(logits), rtol=BF16_RTOL * tol_scale, atol=BF16_ATOL * tol_scale
    )


@requires_multi_gpu
@pytest.mark.parametrize(
    "architecture, backend_name",
    [
        pytest.param("olmo2", AttentionBackendName.flash_2, id="olmo2-fa2", marks=FLASH_2_MARKS),
        pytest.param("olmo2", AttentionBackendName.flash_3, id="olmo2-fa3", marks=FLASH_3_MARKS),
        pytest.param("olmo2", AttentionBackendName.te, id="olmo2-te-attn", marks=TE_MARKS),
        pytest.param("gdn", None, id="gdn", marks=FLA_MARKS),
    ],
)
def test_context_parallel_transformer_ulysses(
    architecture: str, backend_name: Optional[AttentionBackendName], tmp_path
):
    seed_all(0)
    device = torch.device("cuda")
    config = get_transformer_config(architecture, dtype=torch.bfloat16, attn_backend=backend_name)

    model = config.build()
    model.init_weights(device=device, max_seq_len=512)
    input_ids = get_transformer_inputs().to(device)
    logits = model(input_ids=input_ids)

    outputs_path = tmp_path / "logits.pt"
    torch.save(logits, outputs_path)

    checkpoint_dir = tmp_path / "checkpoint"
    save_model_and_optim_state(checkpoint_dir, model)

    run_distributed_test(
        run_context_parallel_transformer_ulysses,
        backend="nccl",
        start_method="spawn",
        func_args=(
            checkpoint_dir,
            outputs_path,
            architecture,
            backend_name,
        ),
    )


def run_init_with_hsdp(architecture: str):
    assert dist.get_world_size() == 4
    mesh = build_world_mesh(
        dp=DataParallelConfig(name=DataParallelType.hsdp, shard_degree=2, num_replicas=2)
    )
    config = get_transformer_config(architecture)
    model = config.build(init_device="meta")
    model.apply_fsdp(mesh)
    model.init_weights(max_seq_len=512, device=get_default_device())

    # Check that params across all replica groups are exactly the same.
    for name, param in model.named_parameters():
        full_param = get_full_tensor(param).detach()
        full_param_avg = full_param / 4
        dist.all_reduce(full_param_avg)
        torch.testing.assert_close(
            full_param_avg,
            full_param,
            msg=f"parameter '{name}' is inconsistent across the process group",
        )


@requires_multi_gpu
@pytest.mark.parametrize("architecture", ["olmo2", pytest.param("gdn", marks=FLA_MARKS)])
def test_init_with_hsdp(architecture: str):
    if torch.cuda.device_count() < 4:
        pytest.skip("Requires 4 GPUs")

    run_distributed_test(
        run_init_with_hsdp,
        backend="nccl",
        start_method="spawn",
        world_size=4,
        func_args=(architecture,),
    )


def run_moe_hybrid_combined_forward(
    dropless: bool, shared_experts: bool, reordered_norm: bool, tp: bool
):
    layer_norm = LayerNormConfig(name=LayerNormType.rms, bias=False)
    config = TransformerConfig(
        name=TransformerType.moe,
        d_model=512,
        vocab_size=16_000,
        n_layers=2,
        block=TransformerBlockConfig(
            name=(
                TransformerBlockType.moe_hybrid_reordered_norm
                if reordered_norm
                else TransformerBlockType.moe_hybrid
            ),
            attention=AttentionConfig(n_heads=8, rope=RoPEConfig(), qk_norm=layer_norm),
            layer_norm=layer_norm,
            feed_forward=FeedForwardConfig(hidden_size=1024, bias=False),
            feed_forward_moe=MoEConfig(
                name=MoEType.dropless if dropless else MoEType.default,
                num_experts=4,
                hidden_size=256,
                shared_mlp=(
                    FeedForwardConfig(hidden_size=512, bias=False) if shared_experts else None
                ),
                router=MoERouterConfig(uniform_expert_assignment=True),
            ),
        ),
        lm_head=LMHeadConfig(layer_norm=layer_norm, bias=False),
    )

    device = get_default_device()
    model = config.build(init_device=device.type)
    assert isinstance(model, MoETransformer)
    mesh = init_device_mesh(
        device.type,
        (get_world_size(),),
        mesh_dim_names=("tp" if tp else "ep",),
    )

    if tp:
        model.apply_tp(mesh["tp"])
    else:
        model.apply_ep(mesh["ep"])

    input_ids = get_transformer_inputs().to(device)
    model.init_weights(device=device, max_seq_len=512, max_local_microbatch_size=input_ids.numel())

    for block in model.blocks.values():
        cast(MoEHybridTransformerBlockBase, block).use_combined_forward = False
    output1 = model(input_ids)

    for block in model.blocks.values():
        cast(MoEHybridTransformerBlockBase, block).use_combined_forward = True
    output2 = model(input_ids)

    torch.testing.assert_close(output1, output2)


@requires_multi_gpu
@pytest.mark.parametrize(
    "dropless", [pytest.param(True, id="dropless"), pytest.param(False, id="default-router")]
)
@pytest.mark.parametrize(
    "shared_experts", [pytest.param(True, id="shared-experts"), pytest.param(False, id="no-shared")]
)
@pytest.mark.parametrize(
    "reordered_norm",
    [pytest.param(True, id="reordered-norm"), pytest.param(False, id="default-block")],
)
@pytest.mark.parametrize("tp", [pytest.param(True, id="TP"), pytest.param(False, id="EP")])
def test_moe_hybrid_combined_forward(
    dropless: bool, shared_experts: bool, reordered_norm: bool, tp: bool
):
    run_distributed_test(
        run_moe_hybrid_combined_forward,
        backend="nccl",
        start_method="spawn",
        func_args=(
            dropless,
            shared_experts,
            reordered_norm,
            tp,
        ),
    )


def test_build_with_block_overrides():
    d_model = 512
    config = TransformerConfig.llama_like_moe(
        vocab_size=16_000,
        d_model=d_model,
        n_layers=8,
        n_heads=8,
        num_experts=32,
        top_k=4,
        expert_hidden_size=int(0.5 * d_model),
        capacity_factor=1.2,
        lb_loss_weight=0.01,
        z_loss_weight=0.001,
        reordered_norm=True,
        hybrid=True,
        qk_norm=True,
        rope_theta=10_000,
        layer_norm_eps=1e-6,
        feed_forward=FeedForwardConfig(hidden_size=d_model * 2, bias=False),
    )
    assert not isinstance(config.block, dict)
    assert config.block.feed_forward_moe is not None
    moe_config = replace(config.block.feed_forward_moe, shared_mlp=config.block.feed_forward)
    config.block_overrides = {
        0: replace(
            config.block,
            name=TransformerBlockType(str(config.block.name).replace("_hybrid_", "_")),
            feed_forward=None,
            feed_forward_moe=moe_config,
        )
    }

    model = config.build(init_device="cpu")
    assert isinstance(model.blocks["0"], MoEReorderedNormTransformerBlock)
    assert isinstance(model.blocks["1"], MoEHybridTransformerBlockBase)

    assert config.num_params == model.num_params


def test_transformer_num_flops_per_token():
    seed_all(0)

    d_model = 128
    seq_len = 256
    n_heads = 8
    n_kv_heads = 4
    vocab_size = 1024

    def _flops_per_token(*, n_layers: int, swa_pattern: list[int]) -> int:
        config = TransformerConfig.llama_like(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            sliding_window=SlidingWindowAttentionConfig(pattern=swa_pattern),
        )
        model = config.build(init_device="cpu")
        return model.num_flops_per_token(seq_len)

    base = _flops_per_token(n_layers=4, swa_pattern=[16, 16, 16, 16])
    assert base > 0

    # adding layers should strictly increase FLOPs/token.
    more_blocks = _flops_per_token(n_layers=8, swa_pattern=[16, 16, 16, 16])
    assert more_blocks > base

    # Relative checks: increasing sliding window size should increase FLOPs/token.
    bigger_window = _flops_per_token(n_layers=4, swa_pattern=[128, 128, 128, 128])
    assert bigger_window > base


@pytest.mark.parametrize(
    "config_builder,expected_d_model",
    [
        pytest.param(TransformerConfig.gemma3_1B, 2304, id="gemma3_1B"),
        pytest.param(TransformerConfig.gemma3_4B, 2560, id="gemma3_4B"),
        pytest.param(TransformerConfig.gemma3_12B, 3840, id="gemma3_12B"),
        pytest.param(TransformerConfig.gemma3_27B, 5376, id="gemma3_27B"),
    ],
)
def test_gemma3_builder_configs(config_builder, expected_d_model):
    config = config_builder(n_layers=6)
    assert config.d_model == expected_d_model
    assert config.n_layers == 6

    block_configs = config.resolved_block_configs
    local_block = block_configs[0]
    assert local_block.feed_forward is not None
    assert local_block.feed_forward.activation == ActivationFunction.gelu_tanh

    sequence_mixer = local_block.sequence_mixer
    assert isinstance(sequence_mixer, AttentionConfig)
    assert sequence_mixer.qk_norm is not None
    assert sequence_mixer.rope is not None
    assert sequence_mixer.rope.theta == 10_000

    # Use meta device to avoid allocating large amounts of memory for big models.
    model = config.build(init_device="meta")

    num_actual_params = sum(p.numel() for p in model.parameters())
    assert config.num_params == num_actual_params
    assert model.num_params == num_actual_params


def test_gemma3_hybrid_local_global_attention():
    config = TransformerConfig.gemma3_1B(n_layers=12)

    local_count = 0
    global_count = 0
    for block_config in config.resolved_block_configs:
        attention = block_config.sequence_mixer
        assert isinstance(attention, AttentionConfig)
        assert attention.rope is not None
        if attention.sliding_window is None:
            assert attention.rope.theta == 1_000_000
            global_count += 1
        else:
            assert attention.rope.theta == 10_000
            local_count += 1

    assert global_count == 2
    assert local_count == 10

    distinct_blocks = {id(b) for b in config.resolved_block_configs}
    assert len(distinct_blocks) == 2


@pytest.mark.parametrize(
    "config_builder,expected_d_model",
    [
        pytest.param(TransformerConfig.qwen3_0_6B, 1024, id="qwen3_0_6B"),
        pytest.param(TransformerConfig.qwen3_1_7B, 2048, id="qwen3_1_7B"),
        pytest.param(TransformerConfig.qwen3_4B, 2560, id="qwen3_4B"),
        pytest.param(TransformerConfig.qwen3_8B, 4096, id="qwen3_8B"),
        pytest.param(TransformerConfig.qwen3_14B, 5120, id="qwen3_14B"),
        pytest.param(TransformerConfig.qwen3_32B, 5120, id="qwen3_32B"),
    ],
)
def test_qwen3_builder_configs(config_builder, expected_d_model):
    config = config_builder(vocab_size=151936, n_layers=2)
    assert config.d_model == expected_d_model
    assert config.n_layers == 2
    attention = config.block.sequence_mixer
    assert isinstance(attention, AttentionConfig)
    assert attention.n_kv_heads == 8
    assert attention.rope is not None
    assert attention.rope.theta == 1_000_000

    # Use meta device to avoid allocating large amounts of memory for big models.
    model = config.build(init_device="meta")

    num_actual_params = sum(p.numel() for p in model.parameters())
    assert config.num_params == num_actual_params
    assert model.num_params == num_actual_params
