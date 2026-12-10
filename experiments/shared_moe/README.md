# SmallMoE expert-bank sweep

Run from the repository root in an EMO CUDA training environment with the repo's
PyTorch and MoE dependencies installed. Set `PYTHONPATH` so both OLMo Core and
its examples are importable:

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

The checkout imports `dataclass_extensions`; if your environment was created
from the base package dependencies alone, install `dataclass-extensions` as well.

The runner uses the [MoE example's ExperimentConfig](../../src/examples/moe/train.py)
and follows the [dense example](../../src/examples/llm/train.py) to build the model
on meta, initialize the training module, attach the fixed-length data loader,
save configs with checkpoints, and optionally evaluate held-out loss.

### Models

The baseline `very_small_moe_100m` has four layers, model width 384, and 12 attention heads.
Each layer has one width-1,296 shared SwiGLU and 320 width-36 routed SwiGLUs.
Top-4 routing gives a 90/10 split of active FFN parameters between shared and
routed experts. The model has 100,546,944 total and 48,126,336 active parameters.

The dense comparison model `very_small_dense` combines the active expert widths
into one width-1,440 SwiGLU per layer and has 47,634,816 parameters.

Append `_pregated` to any registered MoE name to enable one-layer-ahead routing.
This covers 100M, 200M, 500M, 1B, and 2B, including the three 100M width/top-k
variants. Each uses the same architecture and parameter counts as its
corresponding baseline. On multi-GPU runs each GPU keeps a full copy of each
pregated linear router. Router gradients are averaged across GPUs during backward.
Routed experts keep their usual expert-parallel placement.

Add a zero-argument config builder to
`MODEL_BUILDERS` in `models.py` for each new model. Select a registered model with
`--model`. The sweep launcher runs all registered models by default and accepts a
subset with `--models`.

### Running on Modal

Standard and pregated MoE runs request one H100 for 100M and 200M, two H100s for
500M, four for 1B, and eight for 2B.

From the repository root, start a detached run against the prepared `emo-data`
volume:

```sh
modal run --detach experiments/shared_moe/modal_train.py --model very_small_moe_100m_pregated
```

Once the remote training function starts, it keeps running if your computer
disconnects. Reopen the run in the Modal dashboard to view its logs.

Pass `--compile` to compile the transformer blocks and LM head on the worker.
PyTorch compiles them on first use, so allow for startup time before comparing
throughput. To compare routing modes, use the same GPU count, microbatch size,
and compile setting for both model names.

```sh
modal run --detach experiments/shared_moe/modal_train.py \
  --model very_small_moe_500m_pregated --moe-search --compile --micro-tokens 4096
```

### Training data

Supply **headerless uint16 token shards** encoded with
`allenai/gpt-neox-olmo-dolma-v1_5`.
Use ID 50,279 for end-of-document and ID 1 for padding.
GPT-2, 8K, or Dolma2 shards require re-encoding from text. NumPy files written with
`numpy.save` have headers; use the repo's raw shard format instead.
