"""Infer punctuation or segmentation labels with a verified local task head."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heraldpica_lm.converter import labels_to_punctuation, labels_to_segmentation
from heraldpica_lm.inference import (
    ModelVerificationError,
    TokenClassifierPredictor,
    verify_model_dir,
)
from heraldpica_lm.labels import LabelError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("punctuation", "segmentation"), required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--verification", required=True)
    parser.add_argument("--input", required=True, help="JSONL rows with id and text")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-chars", type=int, default=510)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        rows = [
            json.loads(line)
            for line in Path(args.input).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.limit > 0:
            rows = rows[: args.limit]
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise LabelError(f"input row {index} needs a string text field")
        predictor = TokenClassifierPredictor(
            args.model_dir,
            args.verification,
            task=args.task,
            device=args.device,
            max_chars=args.max_chars,
        )
        output_rows = []
        for index, row in enumerate(rows):
            text = row["text"]
            labels = predictor.predict_labels(text)
            if args.task == "punctuation":
                roundtrip = labels_to_punctuation(text, labels)
            else:
                roundtrip = labels_to_segmentation(text, labels)
            output_rows.append(
                {
                    "id": str(row.get("id", f"row-{index:04d}")),
                    "text": text,
                    "labels": labels,
                    "output": roundtrip,
                }
            )
    except (ModelVerificationError, LabelError, ValueError, OSError, RuntimeError, ImportError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 3
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in output_rows),
        encoding="utf-8",
        newline="\n",
    )
    metadata = {
        "interface": "lm.token.predictions",
        "interface_version": 1,
        "task": args.task,
        "model": predictor.receipt,
        "labels": predictor.labels,
        "max_chars": args.max_chars,
        "records": len(output_rows),
        "scope": "real local pretrained task-head inference; not a new cross-protocol benchmark",
        "environment_workarounds": {"torchaudio_stubbed_after_native_load_failure": predictor.torchaudio_stubbed},
    }
    output.with_suffix(".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                "records": len(output_rows),
                "task": args.task,
                "logical_id": predictor.receipt.get("logical_id"),
                "output": str(output),
                "meta": str(output.with_suffix(".meta.json")),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
