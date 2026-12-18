"""Label algebra and configuration compatibility checks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .constants import (
    PUNCTUATION_LABELS,
    SEGMENT_BREAK_LABELS,
    SEGMENTATION_LABELS,
)


class LabelError(ValueError):
    """Unknown label or inconsistent label map."""


class LabelMismatchError(LabelError):
    """Model/tokenizer label map is misaligned with the configuration."""


def validate_punctuation_label(label: str) -> str:
    if label not in PUNCTUATION_LABELS:
        raise LabelError(f"unknown punctuation label: {label!r}")
    return label


def validate_segmentation_label(label: str) -> str:
    if label not in SEGMENTATION_LABELS:
        raise LabelError(f"unknown segmentation label: {label!r}")
    return label


def derive_segmentation_label(punctuation_label: str) -> str:
    validate_punctuation_label(punctuation_label)
    return "B" if punctuation_label in SEGMENT_BREAK_LABELS else "O"


def derive_segmentation_labels(punctuation_labels: Iterable[str]) -> list[str]:
    return [derive_segmentation_label(label) for label in punctuation_labels]


@dataclass(frozen=True)
class LabelConfig:
    labels: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.labels or len(set(self.labels)) != len(self.labels):
            raise LabelError("label list must be non-empty and unique")

    @property
    def label_to_id(self) -> dict[str, int]:
        return {label: index for index, label in enumerate(self.labels)}

    @property
    def id_to_label(self) -> dict[int, str]:
        return {index: label for index, label in enumerate(self.labels)}

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any],
        *,
        expected_labels: Iterable[str] | None = None,
        source: str = "label_config.json",
    ) -> "LabelConfig":
        if not isinstance(payload, dict) or not isinstance(payload.get("labels"), list):
            raise LabelError(f"{source}: missing labels list")
        labels = payload["labels"]
        if not all(isinstance(label, str) for label in labels):
            raise LabelError(f"{source}: labels must be strings")
        config = cls(tuple(labels))
        for key, expected in (("label_to_id", config.label_to_id),):
            if key in payload:
                actual = payload[key]
                if not isinstance(actual, dict) or actual != expected:
                    raise LabelMismatchError(f"{source}: {key} does not match labels order")
        if "id_to_label" in payload:
            raw = payload["id_to_label"]
            if not isinstance(raw, dict):
                raise LabelMismatchError(f"{source}: id_to_label must be an object")
            try:
                actual_ids = {int(key): value for key, value in raw.items()}
            except (TypeError, ValueError) as error:
                raise LabelMismatchError(f"{source}: id_to_label keys must be integer strings") from error
            if actual_ids != config.id_to_label:
                raise LabelMismatchError(f"{source}: id_to_label does not match labels order")
        if expected_labels is not None and list(config.labels) != list(expected_labels):
            raise LabelMismatchError(
                f"{source}: labels {list(config.labels)!r} != expected {list(expected_labels)!r}"
            )
        return config

    def validate_id2label(self, id2label: dict[Any, str]) -> None:
        try:
            actual = {int(key): value for key, value in id2label.items()}
        except (TypeError, ValueError) as error:
            raise LabelMismatchError("model id2label keys are not integer ids") from error
        if actual != self.id_to_label:
            raise LabelMismatchError(
                f"model id2label {actual!r} is misaligned with configured labels {self.id_to_label!r}"
            )

    def encode(self, labels: Iterable[str], *, allowed: Iterable[str] | None = None) -> list[int]:
        allowed_set = set(allowed) if allowed is not None else set(self.labels)
        output: list[int] = []
        for label in labels:
            if label not in self.label_to_id or label not in allowed_set:
                raise LabelError(f"unknown or disallowed label: {label!r}")
            output.append(self.label_to_id[label])
        return output

    def decode(self, ids: Iterable[int]) -> list[str]:
        output: list[str] = []
        for value in ids:
            index = int(value)
            if index not in self.id_to_label:
                raise LabelError(f"unknown label id: {value!r}")
            output.append(self.id_to_label[index])
        return output
