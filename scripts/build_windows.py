"""Build train/valid windows directly from normalized Corpus JSONL documents."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heraldpica_lm.windows import build_corpus_windows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--valid-work-id", action="append", default=None)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    documents = [
        json.loads(line)
        for line in Path(args.corpus).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = build_corpus_windows(
        documents, args.output, valid_work_ids=args.valid_work_id, seed=args.seed
    )
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
