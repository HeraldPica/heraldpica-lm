"""Bidirectional label/output conversion and annotated sample parsing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .constants import LABEL_PUNCTS, PUNCT_LABELS, SEGMENT_BREAK_LABELS, SEGMENTATION_LABELS
from .labels import (
    LabelError,
    derive_segmentation_label,
    validate_punctuation_label,
    validate_segmentation_label,
)


@dataclass(frozen=True)
class SequenceSample:
    input_text: str
    punctuation_output: str
    segmentation_output: str
    punctuation_labels: list[str]
    segmentation_labels: list[str]
    source: str
    chunk_index: int = 0


def labels_to_punctuation(input_text: str, labels: list[str]) -> str:
    if len(input_text) != len(labels):
        raise ValueError("input_text and labels length mismatch")
    if not input_text:
        return ""
    return "".join(
        character + LABEL_PUNCTS[validate_punctuation_label(label)]
        for character, label in zip(input_text, labels)
    )


def labels_to_segmentation(input_text: str, labels: list[str]) -> str:
    if len(input_text) != len(labels):
        raise ValueError("input_text and labels length mismatch")
    parts: list[str] = []
    last_index = len(input_text) - 1
    for index, (character, label) in enumerate(zip(input_text, labels)):
        validate_segmentation_label(label)
        parts.append(character)
        if label == "B" and index != last_index:
            parts.append("/")
    return "".join(parts)


def punctuation_output_to_labels(input_text: str, output_text: str) -> list[str]:
    labels: list[str] = []
    input_index = 0
    for character in output_text:
        label = PUNCT_LABELS.get(character)
        if label is not None:
            if labels:
                labels[-1] = label
            continue
        if input_index >= len(input_text):
            raise ValueError("output contains extra non-punctuation characters")
        if character != input_text[input_index]:
            raise ValueError(
                f"output text changed input at index {input_index}: {input_text[input_index]!r} != {character!r}"
            )
        labels.append("O")
        input_index += 1
    if input_index != len(input_text):
        raise ValueError("output is missing input characters")
    return labels


def segmentation_output_to_labels(input_text: str, output_text: str) -> list[str]:
    labels: list[str] = []
    input_index = 0
    for character in output_text:
        if character == "/":
            if labels:
                labels[-1] = "B"
            continue
        if input_index >= len(input_text):
            raise ValueError("output contains extra non-segmentation characters")
        if character != input_text[input_index]:
            raise ValueError(
                f"output text changed input at index {input_index}: {input_text[input_index]!r} != {character!r}"
            )
        labels.append("O")
        input_index += 1
    if input_index != len(input_text):
        raise ValueError("output is missing input characters")
    return labels


def parse_annotated_text(text: str, source: str = "") -> SequenceSample:
    input_chars: list[str] = []
    punctuation_labels: list[str] = []
    for character in text.replace("\r\n", "\n").replace("\r", "\n"):
        if character == "\n":
            if punctuation_labels and punctuation_labels[-1] == "O":
                punctuation_labels[-1] = "PERIOD"
            continue
        label = PUNCT_LABELS.get(character)
        if label is not None:
            if punctuation_labels:
                punctuation_labels[-1] = label
            continue
        if character == "！":
            if punctuation_labels:
                punctuation_labels[-1] = "PERIOD"
            continue
        input_chars.append(character)
        punctuation_labels.append("O")
    input_text = "".join(input_chars)
    segmentation_labels = [derive_segmentation_label(label) for label in punctuation_labels]
    return SequenceSample(
        input_text=input_text,
        punctuation_output=labels_to_punctuation(input_text, punctuation_labels),
        segmentation_output=labels_to_segmentation(input_text, segmentation_labels),
        punctuation_labels=punctuation_labels,
        segmentation_labels=segmentation_labels,
        source=source,
    )


def split_sample(sample: SequenceSample, max_chars: int) -> list[SequenceSample]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if len(sample.input_text) <= max_chars:
        return [sample]
    chunks: list[SequenceSample] = []
    for chunk_index, start in enumerate(range(0, len(sample.input_text), max_chars)):
        end = start + max_chars
        input_text = sample.input_text[start:end]
        punctuation_labels = sample.punctuation_labels[start:end]
        segmentation_labels = sample.segmentation_labels[start:end]
        chunks.append(
            SequenceSample(
                input_text=input_text,
                punctuation_output=labels_to_punctuation(input_text, punctuation_labels),
                segmentation_output=labels_to_segmentation(input_text, segmentation_labels),
                punctuation_labels=punctuation_labels,
                segmentation_labels=segmentation_labels,
                source=sample.source,
                chunk_index=chunk_index,
            )
        )
    return chunks


def load_samples(paths: Iterable[Path], max_chars: int) -> list[SequenceSample]:
    samples: list[SequenceSample] = []
    for path in paths:
        sample = parse_annotated_text(path.read_text(encoding="utf-8"), source=str(path))
        if sample.input_text:
            samples.extend(split_sample(sample, max_chars=max_chars))
    return samples


def validate_segmentation_matches_punctuation(
    punctuation_labels: list[str], segmentation_labels: list[str]
) -> None:
    if len(punctuation_labels) != len(segmentation_labels):
        raise LabelError("punctuation/segmentation label length mismatch")
    for position, (punct, segment) in enumerate(zip(punctuation_labels, segmentation_labels)):
        expected = derive_segmentation_label(validate_punctuation_label(punct))
        validate_segmentation_label(segment)
        if segment != expected:
            raise LabelError(
                f"segmentation label mismatch at {position}: {punct} expects {expected}, got {segment}"
            )
