"""Train the small local PyTorch tagger on window JSONL (smoke/verification path)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heraldpica_lm.tiny import train_tiny


def _rows(path: str) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        summary = train_tiny(
            _rows(args.train),
            _rows(args.valid),
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            device=args.device,
            max_steps=args.max_steps,
        )
    except (ValueError, OSError, ModuleNotFoundError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 3
    print(
        json.dumps(
            {
                "training_rows": summary["training_rows"],
                "valid_rows": summary["valid_rows"],
                "epochs_completed": summary["epochs_completed"],
                "steps_done": summary["steps_done"],
                "best_valid_accuracy": summary["best_valid_accuracy"],
                "checkpoint_sha256": summary["checkpoint_sha256"],
                "output": args.output,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
