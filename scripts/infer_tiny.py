"""Infer token labels with the verified tiny local tagger checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heraldpica_lm.converter import labels_to_punctuation
from heraldpica_lm.tiny import TinyModelError, load_tiny_checkpoint, predict_tiny


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--verification", required=True)
    parser.add_argument("--input", required=True, help="JSONL rows with id and text")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        rows = [
            json.loads(line)
            for line in Path(args.input).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        model, vocab, _ = load_tiny_checkpoint(args.checkpoint, args.verification)
        texts = [str(row.get("text", "")) for row in rows]
        label_rows = predict_tiny(model, vocab, texts)
        output_rows = [
            {
                "id": str(row.get("id", f"row-{index:04d}")),
                "text": row.get("text", ""),
                "labels": labels,
                "output": labels_to_punctuation(row.get("text", ""), labels),
            }
            for index, (row, labels) in enumerate(zip(rows, label_rows))
        ]
    except (TinyModelError, ValueError, OSError, ModuleNotFoundError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 3
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows),
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"records": len(output_rows), "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
