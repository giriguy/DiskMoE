"""Profile a fresh, bounded training run using the sweep's Modal image and GPU layout."""

import subprocess
from pathlib import Path
from uuid import uuid4

import modal

from modal_train import SEQUENCE_LENGTH, TOKENS_PER_GPU, data, image, model_gpu_count, runs, trainer_command

app = modal.App("emo-training-profile")


@app.function(
    image=image, gpu="H100", timeout=3600, volumes={"/data": data, "/runs": runs},
    env={"PYTHONPATH": "/repo/src:/repo/experiment"},
)
def profile_run(model: str, micro_tokens: int, warmup_steps: int, bench_steps: int,
                profile_steps: int, compile: bool, lr: float, lb_weight: float):
    shards = sorted(str(p) for p in Path("/data/olmoe-6p5b-v1/train").glob("*.bin"))
    if not shards:
        raise FileNotFoundError("No training shards in emo-data")
    output = Path("/runs/profiles") / f"{model}-{uuid4().hex[:12]}"
    command = trainer_command(model, shards, micro_tokens) + [
        "--output", str(output), "--warmup-steps", str(warmup_steps),
        "--bench-steps", str(bench_steps), "--profile-steps", str(profile_steps),
        "--lr", str(lr),
    ]
    if "moe" in model:
        command.extend(["--lb-weight", str(lb_weight)])
    if compile:
        command.append("--compile")
    subprocess.run(command, check=True)
    traces = output / "olmoe-50m-active" / model / "profiler"
    for rank in range(model_gpu_count(model)):
        if not any(traces.glob(f"rank-{rank}-*.chrome_trace.json.gz")):
            raise RuntimeError(f"Missing trace for rank {rank} in {traces}")
    runs.commit()
    return str(traces.relative_to("/runs"))


@app.local_entrypoint()
def main(model: str = "very_small_moe_500m_pregated", micro_tokens: int = TOKENS_PER_GPU,
         warmup_steps: int = 10, bench_steps: int = 10, profile_steps: int = 3,
         compile: bool = False, lr: float = 3e-4, lb_weight: float = 0.1):
    if min(warmup_steps, bench_steps, profile_steps, micro_tokens) < 1:
        raise ValueError("Step counts and microbatch size must be positive")
    if micro_tokens % SEQUENCE_LENGTH or TOKENS_PER_GPU % micro_tokens:
        raise ValueError("Microbatch must contain whole sequences and divide the per-GPU batch")
    gpus = model_gpu_count(model)
    worker = profile_run.with_options(gpu=f"H100:{gpus}") if gpus > 1 else profile_run
    path = worker.remote(model, micro_tokens, warmup_steps, bench_steps, profile_steps,
                         compile, lr, lb_weight)
    print(f"Download traces with: modal volume get emo-training {path}")
