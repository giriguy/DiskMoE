"""Launch registered models sequentially on one node."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from models import MODEL_BUILDERS


def launch_command(gpus, model, args):
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={gpus}",
        str(Path(__file__).with_name("train.py").resolve()),
        "--model",
        model,
        *args,
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--gpus", type=int, default=1, help="GPU count per model")
    p.add_argument(
        "--models", nargs="+", choices=MODEL_BUILDERS, default=list(MODEL_BUILDERS)
    )
    p.add_argument("--dry-run", action="store_true", help="Print launch commands only")
    args, training_args = p.parse_known_args()
    if not args.models:
        p.error("No model configs registered in models.py")
    if args.gpus < 1:
        p.error("GPU count must be positive")
    for name in args.models:
        cmd = launch_command(args.gpus, name, training_args)
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)
