"""Measure end-to-end dense BF16 training throughput on a single H100 node."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from train_all import launch_command
from models import MODEL_BUILDERS, OLMOE_EOS_ID, OLMOE_PAD_ID


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=MODEL_BUILDERS)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--micro-tokens", type=int, default=65536)
    p.add_argument("--global-tokens", type=int, default=65536)
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--data", nargs="+", help="Optional real uint16 shards instead of synthetic data"
    )
    p.add_argument("--pad-id", type=int, choices=[OLMOE_PAD_ID], default=OLMOE_PAD_ID)
    p.add_argument("--eos-id", type=int, choices=[OLMOE_EOS_ID], default=OLMOE_EOS_ID)
    args = p.parse_args()
    if (
        min(
            args.gpus,
            args.steps,
            args.warmup_steps,
            args.seq_len,
            args.micro_tokens,
            args.global_tokens,
        )
        < 1
    ):
        p.error("GPU count, batch sizes and timing windows must be positive")
    with tempfile.TemporaryDirectory(prefix="emo-dense-bench-") as tmp:
        paths = args.data
        if not paths:
            import numpy as np

            shard = Path(tmp) / "synthetic.uint16"
            rng = np.random.default_rng(42)
            rng.integers(
                OLMOE_PAD_ID + 1, OLMOE_EOS_ID, size=8 * args.global_tokens, dtype=np.uint16
            ).tofile(shard)
            paths = [str(shard)]
        options = [
            "--output",
            tmp,
            "--data",
            *paths,
            "--eos-id",
            str(args.eos_id),
            "--pad-id",
            str(args.pad_id),
            "--bench-steps",
            str(args.steps),
            "--warmup-steps",
            str(args.warmup_steps),
            "--seq-len",
            str(args.seq_len),
            "--micro-tokens",
            str(args.micro_tokens),
            "--global-tokens",
            str(args.global_tokens),
        ]
        if args.compile:
            options.append("--compile")
        subprocess.run(launch_command(args.gpus, args.model, options), check=True)
