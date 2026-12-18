"""Rule/statistical LM baseline CLI; does not require torch, OCR or services."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heraldpica_lm.baseline import punctuate, segment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("punctuate", "segment"))
    parser.add_argument("text", nargs="?")
    parser.add_argument("--input-file")
    args = parser.parse_args(argv)
    text = args.text
    if text is None and args.input_file:
        text = Path(args.input_file).read_text(encoding="utf-8")
    if text is None:
        print("provide text or --input-file", file=sys.stderr)
        return 2
    print(punctuate(text) if args.task == "punctuate" else segment(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
