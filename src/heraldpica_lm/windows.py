"""Training/evaluation window contracts with explicit offset and supervision masks."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .constants import (
    ASCII_TO_FULLWIDTH,
    CODE_LABEL,
    DROP_CHARS,
    EXTRA_PUNCT,
    LABEL_CODE,
    PUNCT_LABELS,
    SEGMENTATION_LABELS,
)
from .labels import (
    LabelError,
    derive_segmentation_labels,
    validate_punctuation_label,
)

TARGET = 384
CONTEXT = 63
MIN_TARGET = 1
SUP_DENSITY_LOW = 0.005
SUP_DENSITY_HIGH = 0.35


def to_plain_with_spans(text: str) -> tuple[str, list[str], list[int]]:
    """Return unpunctuated text, punctuation labels, and original raw-text offsets."""
    translated = text.translate(ASCII_TO_FULLWIDTH)
    chars: list[str] = []
    labels: list[str] = []
    spans: list[int] = []
    for original_index, character in enumerate(translated):
        if character in PUNCT_LABELS:
            if labels:
                labels[-1] = PUNCT_LABELS[character]
            continue
        if character in EXTRA_PUNCT:
            if labels:
                labels[-1] = EXTRA_PUNCT[character]
            continue
        if character in DROP_CHARS or character.isspace():
            continue
        chars.append(character)
        labels.append("O")
        spans.append(original_index)
    return "".join(chars), labels, spans


def to_plain(text: str) -> tuple[str, list[str]]:
    plain, labels, _ = to_plain_with_spans(text)
    return plain, labels


def _validate_window_inputs(plain: str, labels: list[str], target: int, context: int) -> None:
    if target < 1 or context < 0:
        raise ValueError("target must be positive and context non-negative")
    if len(plain) != len(labels):
        raise ValueError("plain and labels length mismatch")
    for position, label in enumerate(labels):
        if label not in LABEL_CODE:
            raise LabelError(f"unknown punctuation label at {position}: {label!r}")


def iter_windows(
    plain: str,
    labels: list[str],
    *,
    target: int = TARGET,
    context: int = CONTEXT,
) -> Iterable[dict[str, Any]]:
    """Tile every target character exactly once; short tails are emitted."""
    _validate_window_inputs(plain, labels, target, context)
    n = len(plain)
    for start in range(0, n, target):
        end = min(n, start + target)
        if end - start < MIN_TARGET:
            continue
        left = max(0, start - context)
        right = min(n, end + context)
        chunk = plain[left:right]
        punct_labels = labels[left:right]
        target_labels = punct_labels[start - left : end - left]
        density = sum(1 for label in target_labels if label != "O") / max(1, len(target_labels))
        reliable = SUP_DENSITY_LOW <= density <= SUP_DENSITY_HIGH
        mlm = "1" * len(chunk)
        sup = "0" * (start - left) + "1" * (end - start) + "0" * (right - end) if reliable else "0" * len(chunk)
        yield {
            "input": chunk,
            "punct": "".join(LABEL_CODE[label] for label in punct_labels),
            "mlm": mlm,
            "sup": sup,
            "target_start": start,
            "target_end": end,
            "window_start": left,
            "window_end": right,
            "punct_density": round(density, 4),
            "sup_reliable": reliable,
        }


def assemble_targets(windows: Iterable[dict[str, Any]]) -> str:
    """Reassemble covered target spans in target order; validates exact tiling."""
    rows = sorted(windows, key=lambda row: row["target_start"])
    pieces: list[str] = []
    expected_start = 0
    for row in rows:
        if row["target_start"] != expected_start:
            raise ValueError(
                f"target gap/overlap at {expected_start}: next starts at {row['target_start']}"
            )
        left = row["target_start"] - row["window_start"]
        right = row["target_end"] - row["window_start"]
        piece = row["input"][left:right]
        if len(piece) != row["target_end"] - row["target_start"]:
            raise ValueError("target mask length does not match input window")
        pieces.append(piece)
        expected_start = row["target_end"]
    if not rows:
        return ""
    return "".join(pieces)


def annotated_windows(
    text: str,
    *,
    doc_id: str,
    split: str = "train",
    source_asset_id: str = "unknown",
    work_id: str = "unknown",
    edition_id: str = "unknown",
    target: int = TARGET,
    context: int = CONTEXT,
) -> list[dict[str, Any]]:
    """Build windows with source offsets and labels directly from annotated text."""
    plain, labels, spans = to_plain_with_spans(text)
    output: list[dict[str, Any]] = []
    for window in iter_windows(plain, labels, target=target, context=context):
        left, right = window["window_start"], window["window_end"]
        target_labels = labels[window["target_start"] : window["target_end"]]
        output.append(
            {
                "sample_id": f"{doc_id}:w{window['target_start']:07d}",
                "doc_id": doc_id,
                "work_id": work_id,
                "edition_id": edition_id,
                "split": split,
                "source_asset_id": source_asset_id,
                "plain_offset": window["target_start"],
                **window,
                "input": plain[left:right],
                "punctuation_labels": labels[left:right],
                "segmentation_labels": derive_segmentation_labels(labels[left:right]),
                "loss_mask": [int(flag) for flag in window["sup"]],
                "mlm_mask": [int(flag) for flag in window["mlm"]],
                "original_offsets": spans[left:right],
                "target_punctuation_labels": target_labels,
            }
        )
    return output


def cclue_windows(
    doc: dict[str, Any],
    *,
    target: int = TARGET,
    context: int = 64,
    split: str = "test",
    source_corpus: str = "unknown",
) -> list[dict[str, Any]]:
    """Build fixed-shape supervised windows from per-character gold labels."""
    text = doc.get("text", "")
    labels_map = doc.get("labels") or {}
    labels = list(labels_map.get("punctuation", []))
    if len(text) != len(labels):
        raise ValueError(f"length mismatch in {doc.get('doc_id')}")
    if target < 1 or context < 0:
        raise ValueError("target must be positive and context non-negative")
    for label in labels:
        validate_punctuation_label(label)
    segmentation = derive_segmentation_labels(labels)
    windows: list[dict[str, Any]] = []
    for start in range(0, len(text), target):
        end = min(len(text), start + target)
        left = max(0, start - context)
        right = min(len(text), end + context)
        loss_mask = [1 if start <= left + offset < end else 0 for offset in range(right - left)]
        if sum(loss_mask) != end - start:
            raise ValueError(f"mask length wrong in {doc.get('doc_id')}@{start}")
        windows.append(
            {
                "sample_id": f"{doc['doc_id']}:win_{start:06d}",
                "doc_id": doc["doc_id"],
                "split": split,
                "source_corpus": source_corpus,
                "window_start": left,
                "window_end": right,
                "target_start": start,
                "target_end": end,
                "input": text[left:right],
                "punctuation_labels": labels[left:right],
                "segmentation_labels": segmentation[left:right],
                "loss_mask": loss_mask,
            }
        )
    return windows


def build_corpus_windows(
    documents: Iterable[dict[str, Any]],
    output_dir: str | Path,
    *,
    valid_work_ids: Iterable[str] | None = None,
    seed: int = 17,
    target: int = TARGET,
    context: int = CONTEXT,
) -> dict[str, Any]:
    """Direct Corpus->LM path: read normalized documents and write train/valid JSONL."""
    docs = list(documents)
    works = sorted({str(doc.get("work_id", "")) for doc in docs})
    if any(not work for work in works):
        raise LabelError("corpus document is missing work_id; cannot isolate splits")
    if valid_work_ids is None:
        rng = np.random.default_rng(seed)
        shuffled = [works[int(index)] for index in rng.permutation(len(works))] if works else []
        n_valid = max(1, int(round(len(shuffled) * 0.2))) if len(shuffled) > 1 else 0
        valid = set(shuffled[:n_valid])
    else:
        valid = set(valid_work_ids)
        missing = sorted(valid - set(works))
        if missing:
            raise LabelError(f"valid work ids not present in corpus: {missing}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "valid": 0}
    chars = {"train": 0, "valid": 0}
    handles = {name: (output / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") for name in counts}
    works_assigned = set()
    try:
        for doc in docs:
            work_id = str(doc["work_id"])
            split = "valid" if work_id in valid else "train"
            works_assigned.add(work_id)
            windows = annotated_windows(
                doc.get("text", ""),
                doc_id=str(doc.get("doc_id", "unknown")),
                split=split,
                source_asset_id=str(doc.get("source_asset_id", "unknown")),
                work_id=work_id,
                edition_id=str(doc.get("edition_id", "unknown")),
                target=target,
                context=context,
            )
            for window in windows:
                handles[split].write(json.dumps(window, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts[split] += 1
                chars[split] += len(window["input"])
    finally:
        for handle in handles.values():
            handle.close()
    manifest = {
        "schema_version": "heraldpica-lm-windows-v1",
        "target": target,
        "context": context,
        "sequence_chars": target + 2 * context,
        "valid_work_ids": sorted(valid),
        "work_ids": sorted(works_assigned),
        "documents": len(docs),
        "windows": counts,
        "input_chars": chars,
        "source": "normalized Corpus JSONL documents",
        "split_by": "work_id",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest
