"""Single-node torchrun entry point shared by the sweep and dense benchmark."""

import argparse
import json
import math
import os
import time
from pathlib import Path

from models import MODEL_BUILDERS, OLMOE_EOS_ID, OLMOE_PAD_ID


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=MODEL_BUILDERS)
    p.add_argument("--data", nargs="+", required=True, help="Headerless uint16 token shards")
    p.add_argument(
        "--validation-data", nargs="+", help="Optional held-out shards from the same tokenizer"
    )
    p.add_argument("--eos-id", type=int, default=OLMOE_EOS_ID, choices=[OLMOE_EOS_ID])
    p.add_argument("--pad-id", type=int, default=OLMOE_PAD_ID, choices=[OLMOE_PAD_ID])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume-from", type=Path, help="Require a full training checkpoint in this run directory")
    p.add_argument("--tokens", type=int, default=6_500_000_000)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--micro-tokens", type=int, default=4096)
    p.add_argument("--global-tokens", type=int, default=65536)
    p.add_argument("--lb-weight", type=float)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--score-file", type=Path, help="Write minimum held-out CE for LR search")
    p.add_argument("--wandb-project")
    p.add_argument("--wandb-group")
    p.add_argument("--run-name")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--compile", action="store_true", help="Compile transformer blocks and the LM head on CUDA"
    )
    p.add_argument("--profile-steps", type=int, default=0, help="Trace this many steps after the throughput benchmark")
    p.add_argument("--bench-steps", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=10)
    args = p.parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.resume_from:
        from olmo_core.train.checkpoint import Checkpointer

        candidates = [
            (step, Path(path)) for step, path in Checkpointer.find_checkpoints(args.resume_from)
            if (Path(path) / Checkpointer.METADATA_FNAME).is_file()
            and (Path(path) / "model_and_optim" / ".metadata").is_file()
            and (Path(path) / "train" / "rank0.pt").is_file()
        ]
        if not candidates:
            p.error(f"No full training checkpoint under {args.resume_from}")
        _, args.resume_from = max(candidates)
        ranks = {path.name for path in (args.resume_from / "train").glob("rank*.pt")}
        if ranks != {f"rank{rank}.pt" for rank in range(world)}:
            p.error(f"Checkpoint rank files differ from the requested {world}-GPU topology")
        saved_config = args.resume_from / "config.json"
        if saved_config.is_file():
            saved = json.loads(saved_config.read_text())
            args.global_tokens = saved["data_loader"]["global_batch_size"]
            args.micro_tokens = saved["train_module"]["rank_microbatch_size"]
            args.seq_len = saved["train_module"]["max_sequence_length"]
            args.compile = saved["train_module"]["compile_model"]
    if min(args.tokens, args.seq_len, args.micro_tokens, args.global_tokens) < 1:
        p.error("Token counts must be positive")
    if args.micro_tokens % args.seq_len or args.global_tokens % (world * args.micro_tokens):
        p.error("Use whole sequences per microbatch and whole distributed microbatches per step")
    if args.bench_steps < 0 or args.warmup_steps < 1:
        p.error("Benchmark needs positive warmup and measurement steps")
    if args.profile_steps < 0 or (args.profile_steps and not args.bench_steps):
        p.error("--profile-steps requires a positive benchmark window")
    return args


def train(args):
    import torch
    import torch.distributed as dist
    from examples.moe.train import ExperimentConfig
    from olmo_core.config import DType
    from olmo_core.data import (
        NumpyDataLoaderConfig,
        NumpyFSLDatasetConfig,
        NumpyPaddedFSLDatasetConfig,
        TokenizerConfig,
    )
    from olmo_core.distributed.parallel import DataParallelType
    from olmo_core.optim import AdamWConfig, CosWithWarmup
    from olmo_core.train import Duration, LoadStrategy, TrainerConfig
    from olmo_core.train.callbacks import Callback, ConfigSaverCallback, LMEvaluatorCallbackConfig
    from olmo_core.train.callbacks import GPUMemoryMonitorCallback, WandBCallback
    from olmo_core.train.train_module import (
        TransformerDataParallelConfig,
        TransformerExpertParallelConfig,
        TransformerTrainModuleConfig,
    )

    world = dist.get_world_size()
    cfg = MODEL_BUILDERS[args.model]()
    moe = cfg.block.feed_forward_moe
    if args.lb_weight is not None:
        if moe is None:
            raise ValueError("Load balancing requires a routed MoE")
        moe.lb_loss_weight = args.lb_weight
    ep = moe is not None and world > 1
    if ep and moe.num_experts % world:
        raise ValueError("Expert bank must divide evenly across the EP group")
    if dist.get_rank() == 0:
        print(
            f"{args.model}: {cfg.num_active_params:,} active / {cfg.num_params:,} total", flush=True
        )
    module_cfg = TransformerTrainModuleConfig(
        rank_microbatch_size=args.micro_tokens,
        max_sequence_length=args.seq_len,
        optim=AdamWConfig(lr=args.lr, fused=True),
        scheduler=CosWithWarmup(warmup_fraction=0.02),
        max_grad_norm=1.0,
        compile_model=args.compile,
        autocast_precision=DType.bfloat16,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.hsdp if ep else DataParallelType.fsdp,
            shard_degree=world if ep else None,
            param_dtype=DType.bfloat16,
            reduce_dtype=DType.float32,
        ),
        ep_config=TransformerExpertParallelConfig(degree=world) if ep else None,
    )
    run_dir = args.output / "olmoe-50m-active" / args.model
    tokenizer = TokenizerConfig.gpt_neox_olmo_dolma_v1_5()
    dataset_cfg = NumpyFSLDatasetConfig(
        tokenizer=tokenizer,
        paths=args.data,
        sequence_length=args.seq_len,
        work_dir=str(run_dir / "data-cache"),
    )

    class Throughput(Callback):
        def post_step(self):
            if self.step not in (args.warmup_steps, args.warmup_steps + args.bench_steps):
                return
            torch.cuda.synchronize()
            dist.barrier()
            if self.step == args.warmup_steps:
                self.start = time.perf_counter()
                return
            seconds = torch.tensor(
                time.perf_counter() - self.start, device="cuda", dtype=torch.float64
            )
            dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
            if dist.get_rank() == 0:
                elapsed = seconds.item()
                rate = args.bench_steps * args.global_tokens / elapsed
                print(
                    json.dumps(
                        dict(
                            model=args.model,
                            gpu=torch.cuda.get_device_name(),
                            gpus=world,
                            seconds=elapsed,
                            measured_steps=args.bench_steps,
                            warmup_steps=args.warmup_steps,
                            global_tokens=args.global_tokens,
                            micro_tokens=args.micro_tokens,
                            seq_len=args.seq_len,
                            compiled=args.compile,
                            tokens_per_sec=rate,
                            tokens_per_sec_per_gpu=rate / world,
                        )
                    ),
                    flush=True,
                )

    trainer_cfg = TrainerConfig(
        save_folder=str(run_dir),
        no_checkpoints=bool(args.bench_steps),
        load_strategy=LoadStrategy.never if args.bench_steps else LoadStrategy.if_available,
        max_duration=Duration.steps(
            args.warmup_steps + args.bench_steps + (args.profile_steps + 2 if args.profile_steps else 0)
        )
        if args.bench_steps
        else Duration.tokens(args.tokens),
    )
    if args.score_file:
        class ValidationScore(Callback):
            best = math.inf

            def log_metrics(self, step, metrics):
                key = "eval/lm/heldout/CE loss"
                if key not in metrics or dist.get_rank() != 0:
                    return
                loss = float(metrics[key])
                if math.isfinite(loss) and loss < self.best:
                    self.best = loss
                    args.score_file.write_text(json.dumps({"loss": loss, "step": step}))
                elif not args.score_file.exists():
                    args.score_file.write_text(json.dumps({"loss": None, "step": None}))

        trainer_cfg.add_callback("validation_score", ValidationScore())
    if args.wandb_project:
        trainer_cfg.add_callback("gpu_memory", GPUMemoryMonitorCallback())
        trainer_cfg.add_callback("wandb", WandBCallback(
            project=args.wandb_project, group=args.wandb_group, name=args.run_name or args.model
        ))
    if args.bench_steps:
        trainer_cfg.add_callback("throughput", Throughput())
        if args.profile_steps:
            from olmo_core.train.callbacks.profiler import ProfilerCallback

            # One profiler warmup step and one final step to flush the trace.
            trainer_cfg.add_callback("training_profile", ProfilerCallback(
                wait=args.warmup_steps + args.bench_steps, warmup=1,
                active=args.profile_steps, ranks="all", with_stack=False,
            ))
    else:
        trainer_cfg.add_callback("config_saver", ConfigSaverCallback())
        if args.validation_data:
            trainer_cfg.add_callback(
                "lm_evaluator",
                LMEvaluatorCallbackConfig(
                    eval_dataset=NumpyPaddedFSLDatasetConfig(
                        paths=args.validation_data,
                        metadata=[{"label": "heldout"}] * len(args.validation_data),
                        tokenizer=tokenizer,
                        sequence_length=args.seq_len,
                        work_dir=str(run_dir / "eval-cache"),
                    ),
                    eval_interval=None if args.score_file else 250,
                    fixed_steps=[
                        math.ceil(quarter * args.tokens / (4 * args.global_tokens))
                        for quarter in range(1, 5)
                    ] if args.score_file else None,
                    eval_duration=Duration.steps(50),
                ),
            )

    config = ExperimentConfig(
        model=cfg,
        dataset=dataset_cfg,
        train_module=module_cfg,
        trainer=trainer_cfg,
        data_loader=NumpyDataLoaderConfig(global_batch_size=args.global_tokens, seed=args.seed),
        init_seed=args.seed,
    )
    model = config.model.build(init_device="meta")
    module = config.train_module.build(model)
    dataset = config.dataset.build()
    loader = config.data_loader.build(dataset, dp_process_group=module.dp_process_group)
    if len(dataset) * args.seq_len < args.global_tokens:
        raise ValueError("Dataset must contain at least one full global batch")
    trainer = config.trainer.build(module, loader)
    if not args.bench_steps:
        trainer.callbacks["config_saver"].config = config.as_config_dict()
    if args.resume_from:
        trainer.load_checkpoint(str(args.resume_from), load_trainer_state=True, load_optim_state=True)
        step = int(args.resume_from.name[4:])
        if trainer.global_step != step:
            raise RuntimeError(f"Checkpoint step {step} disagrees with trainer step {trainer.global_step}")
        if dist.get_rank() == 0:
            print(f"Restored step {step} from {args.resume_from}. Continuing in {run_dir}", flush=True)
    trainer.fit()


if __name__ == "__main__":
    args = parse_args()
    from olmo_core.train import prepare_training_environment, teardown_training_environment

    from torch.distributed.elastic.multiprocessing.errors import record

    prepare_training_environment(seed=args.seed)
    try:
        record(train)(args)
    finally:
        teardown_training_environment()
