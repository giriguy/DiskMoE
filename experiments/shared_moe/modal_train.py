"""Single-node H100 training and sequential learning-rate sweeps."""

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

import modal

SEQUENCE_LENGTH = 4096
TOKENS_PER_GPU = 32 * SEQUENCE_LENGTH
GPUS_BY_MODEL = {
    "very_small_moe_500m": 2,
    "very_small_moe_1b": 4,
    "very_small_moe_2b": 8,
}


def model_gpu_count(model: str) -> int:
    return GPUS_BY_MODEL.get(model.removesuffix("_pregated"), 1)


app = modal.App("emo-small-training")
data = modal.Volume.from_name("emo-data")
runs = modal.Volume.from_name("emo-training", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11")
if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    image = (
        image
        .apt_install("git", "build-essential")
        .add_local_file(ROOT / "pyproject.toml", "/repo/pyproject.toml", copy=True)
        .add_local_file(ROOT / "README.md", "/repo/README.md", copy=True)
        .add_local_dir(ROOT / "src", "/repo/src", copy=True, ignore=["**/__pycache__/**"])
        .run_commands('pip install "/repo[wandb]" dataclass-extensions')
        .env({
            "PYTHONPATH": "/repo/src",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        })
        .add_local_dir(ROOT / "experiments/shared_moe", "/repo/experiment", ignore=["**/__pycache__/**"])
    )


@app.function(image=image, gpu="H100", timeout=86400, volumes={"/data": data, "/runs": runs},
              secrets=[modal.Secret.from_name("wandb")])
def train(model: str, lr: float, tokens: int, group: str, dense_search: bool = False, max_trials: int = 10, micro_tokens: int = TOKENS_PER_GPU, moe_search: bool = False, compile: bool = False,
          wandb_project: str = "emo-small", group_per_run: bool = False, resume_run: str = ""):
    if dense_search and moe_search:
        raise ValueError("Select one search mode")
    if resume_run and not re.fullmatch(r"[0-9a-f]{12}-[a-zA-Z0-9_.+-]+", resume_run):
        raise ValueError("--resume-run requires the exact original trial name")
    if dense_search or moe_search:
        if dense_search and not model.startswith("very_small_dense"):
            model = "very_small_dense"
        elif moe_search and model.startswith("very_small_dense"):
            raise ValueError("Use --dense-search for the dense model")
        scores = {}
        rates = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
        if max_trials < 1:
            raise ValueError("max_trials must be positive")
        trial_rates = rates[:max_trials]
        if resume_run:
            suffix = "-lb0.1" if moe_search else ""
            trial_rates = [rate for rate in trial_rates if
                           resume_run.split("-", 1)[1] == f"{model}-lr{rate:g}{suffix}"]
            if not trial_rates:
                raise ValueError("Resume run does not match the selected model and sweep rates")
        for rate in trial_rates:
            scores[rate] = run_trial(
                model, rate, 650_000_000, group, micro_tokens,
                score=True, lb_weight=0.1 if moe_search else None, compile_model=compile,
                wandb_project=wandb_project, group_per_run=group_per_run, resume_run=resume_run,
            )
        if resume_run:
            return
        best = min(scores, key=scores.get)
        print(f"Best LR={best:g}, held-out CE={scores[best]:g}", flush=True)
    else:
        run_trial(model, lr, tokens, group, micro_tokens, compile_model=compile,
                  wandb_project=wandb_project, group_per_run=group_per_run, resume_run=resume_run)


def trainer_command(model, shards, micro_tokens):
    gpus = model_gpu_count(model)
    return [
        "torchrun", "--standalone", f"--nproc-per-node={gpus}", "/repo/experiment/train.py",
        "--model", model, "--data", *shards, "--global-tokens", str(gpus * TOKENS_PER_GPU),
        "--seq-len", str(SEQUENCE_LENGTH), "--micro-tokens", str(micro_tokens),
    ]


def run_trial(model: str, lr: float, tokens: int, group: str, micro_tokens: int, score: bool = False, lb_weight=None, compile_model: bool = False,
              wandb_project: str = "emo-small", group_per_run: bool = False, resume_run: str = ""):
    root = Path("/data/olmoe-6p5b-v1")
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError("Prepare the emo-data corpus before training")
    paths = {split: sorted(map(str, (root / split).glob("*.bin"))) for split in ("train", "validation")}
    name = f"{group}-{model}-lr{lr:g}"
    if lb_weight is not None:
        name += f"-lb{lb_weight:g}"
    with tempfile.TemporaryDirectory() as tmp:
        score_path = Path(tmp) / "heldout-ce.json"
        command = trainer_command(model, paths["train"], micro_tokens) + [
            "--lr", str(lr), "--tokens", str(tokens), "--validation-data", *paths["validation"],
            "--output", f"/runs/{name}", "--wandb-project", wandb_project,
            "--wandb-group", name if group_per_run else group, "--run-name", name,
        ]
        if resume_run:
            if resume_run.split("-", 1)[1] != name.split("-", 1)[1]:
                raise ValueError("Checkpoint run and requested model/LR do not match")
            source = Path("/runs") / resume_run / "olmoe-50m-active" / model
            command.extend(["--resume-from", str(source)])
        if compile_model:
            command.append("--compile")
        if lb_weight is not None:
            command.extend(["--lb-weight", str(lb_weight)])
        if score:
            command.extend(["--score-file", str(score_path)])
        try:
            subprocess.run(command, check=True)
            if score:
                if not score_path.is_file():
                    if resume_run:
                        print("Resumed trainer finished without a new held-out score", flush=True)
                        return None
                    raise RuntimeError("Training finished without any held-out evaluation")
                result = json.loads(score_path.read_text())
                print(f"{name}: lowest held-out CE={result['loss']} at step {result['step']}", flush=True)
                return result["loss"] if result["loss"] is not None else math.inf
        finally:
            runs.commit()


@app.local_entrypoint()
def main(model: str = "very_small_moe_100m", lr: float = 4e-4, tokens: int = 6_500_000_000,
         dense_search: bool = False, max_trials: int = 10, micro_tokens: int = TOKENS_PER_GPU, moe_search: bool = False, compile: bool = False,
          wandb_project: str = "emo-small", group_per_run: bool = False, resume_run: str = ""):
    gpus = 1 if dense_search else model_gpu_count(model)
    worker = train.with_options(gpu=f"H100:{gpus}") if gpus > 1 else train
    worker.remote(model, lr, tokens, uuid4().hex[:12], dense_search, max_trials, micro_tokens, moe_search, compile=compile,
                  wandb_project=wandb_project, group_per_run=group_per_run, resume_run=resume_run)
