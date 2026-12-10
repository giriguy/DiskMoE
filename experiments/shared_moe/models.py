"""Model config builders for shared MoE experiments, keyed by CLI name."""

from functools import partial

OLMOE_EOS_ID = 50279
OLMOE_PAD_ID = 1


def very_small_moe(*, expert_size=36, top_k=4, num_experts=320, shared_size=1296, pregating=False):
    from olmo_core.data import TokenizerConfig
    from olmo_core.nn.transformer import TransformerConfig

    config = TransformerConfig.smallmoe(
        vocab_size=TokenizerConfig.gpt_neox_olmo_dolma_v1_5().padded_vocab_size(),
        d_model=384,
        n_layers=4,
        num_experts=num_experts,
        top_k=top_k,
    )
    moe = config.block.feed_forward_moe
    moe.hidden_size = expert_size
    moe.router.pregating = pregating
    moe.shared_mlp.hidden_size = shared_size
    moe.shared_mlp.bias = False
    return config


very_small_moe_100m = very_small_moe


def very_small_dense(moe_builder=very_small_moe_100m, *, match_router=False):
    from olmo_core.nn.transformer.config import TransformerBlockType, TransformerType

    config = moe_builder()
    block = config.block
    moe = block.feed_forward_moe
    block.feed_forward = moe.shared_mlp
    block.feed_forward.hidden_size += moe.router.top_k * moe.hidden_size
    if match_router:
        # Each additional SwiGLU hidden unit adds three d_model-length vectors.
        router_params = moe.router.num_params(config.d_model, moe.num_experts)
        block.feed_forward.hidden_size += round(router_params / (3 * config.d_model))
    block.feed_forward_moe = None
    block.name = TransformerBlockType.reordered_norm
    config.name = TransformerType.default
    return config


MOE_BUILDERS = {
    "very_small_moe_100m": very_small_moe_100m,
    "very_small_moe_100m_w72_k2": partial(
        very_small_moe_100m, expert_size=72, top_k=2, num_experts=161
    ),
    "very_small_moe_100m_w18_k8": partial(
        very_small_moe_100m, expert_size=18, top_k=8, num_experts=634
    ),
    "very_small_moe_100m_w9_k16": partial(
        very_small_moe_100m, expert_size=9, top_k=16, num_experts=1246
    ),
    "very_small_moe_200m": partial(very_small_moe, num_experts=922),
    "very_small_moe_500m": partial(very_small_moe, num_experts=2730),
    "very_small_moe_1b": partial(very_small_moe, num_experts=5744),
    "very_small_moe_2b": partial(very_small_moe, num_experts=11776),
}

MODEL_BUILDERS = {
    **MOE_BUILDERS,
    "very_small_dense": very_small_dense,
    **{
        name.replace("_moe_", "_dense_for_"): partial(
            very_small_dense, builder, match_router=True
        )
        for name, builder in MOE_BUILDERS.items()
    },
    **{
        f"{name}_pregated": partial(builder, pregating=True)
        for name, builder in MOE_BUILDERS.items()
    },
}
