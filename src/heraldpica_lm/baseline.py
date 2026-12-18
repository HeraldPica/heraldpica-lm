"""Rule baselines and count-based local baselines, independent of sequence models."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import re
from typing import Iterable

from .converter import labels_to_punctuation, labels_to_segmentation
from .labels import validate_punctuation_label, validate_segmentation_label

ENUM_MARKERS = "一二三四五六七八九十"
BREAK_AFTER_PATTERNS = [
    r"何等為[一二三四五六七八九十百千萬\d]+?(?=[一二三四五六七八九十]者|$)",
    r"何以故",
    r"云何為",
    r"是為[^一二三四五六七八九十]{2,16}",
]


def punctuate(text: str) -> str:
    text = re.sub(r"[，。？：；、/\s]+", "", text)
    text = re.sub(
        r"(何等為[一二三四五六七八九十百千萬\d]+?)(?=[一二三四五六七八九十]者|$)", r"\1？", text
    )
    text = re.sub(r"(何以故|云何為)", r"\1？", text)
    text = re.sub(f"([{ENUM_MARKERS}]者)", r"，\1", text)
    text = text.lstrip("，")
    text = re.sub(r"，+", "，", text)
    text = re.sub(r"([。？：；])，", r"\1", text)
    if text and text[-1] not in "。？！；：":
        text += "。"
    return text


def segment(text: str) -> str:
    text = re.sub(r"[，。？：；、/\s]+", "", text)
    for pattern in BREAK_AFTER_PATTERNS:
        text = re.sub(f"({pattern})", r"\1/", text)
    text = re.sub(f"([{ENUM_MARKERS}]者)", r"/\1", text)
    text = re.sub(r"/+", "/", text).strip("/")
    return text


@dataclass
class ContextMajorityTagger:
    label_counts: Counter[str]
    char_counts: dict[str, Counter[str]]
    left_char_counts: dict[tuple[str, str], Counter[str]]
    right_char_counts: dict[tuple[str, str], Counter[str]]
    trigram_counts: dict[tuple[str, str, str], Counter[str]]
    default_label: str = "O"
    min_count: int = 2

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        label_sequences: Iterable[list[str]],
        default_label: str = "O",
        min_count: int = 2,
        validator=None,
    ) -> "ContextMajorityTagger":
        label_counts: Counter[str] = Counter()
        char_counts: dict[str, Counter[str]] = defaultdict(Counter)
        left_char_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        right_char_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        trigram_counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        for text, labels in zip(texts, label_sequences):
            if len(text) != len(labels):
                raise ValueError("text and labels length mismatch")
            for index, (character, label) in enumerate(zip(text, labels)):
                if validator is not None:
                    validator(label)
                left = text[index - 1] if index else "<BOS>"
                right = text[index + 1] if index + 1 < len(text) else "<EOS>"
                label_counts[label] += 1
                char_counts[character][label] += 1
                left_char_counts[(left, character)][label] += 1
                right_char_counts[(character, right)][label] += 1
                trigram_counts[(left, character, right)][label] += 1
        return cls(
            label_counts=label_counts,
            char_counts=dict(char_counts),
            left_char_counts=dict(left_char_counts),
            right_char_counts=dict(right_char_counts),
            trigram_counts=dict(trigram_counts),
            default_label=default_label,
            min_count=min_count,
        )

    def predict_labels(self, text: str) -> list[str]:
        labels: list[str] = []
        for index, character in enumerate(text):
            left = text[index - 1] if index else "<BOS>"
            right = text[index + 1] if index + 1 < len(text) else "<EOS>"
            labels.append(
                self._majority(self.trigram_counts.get((left, character, right)))
                or self._majority(self.left_char_counts.get((left, character)))
                or self._majority(self.right_char_counts.get((character, right)))
                or self._majority(self.char_counts.get(character))
                or self.default_label
            )
        return labels

    def _majority(self, counts: Counter[str] | None) -> str | None:
        if not counts:
            return None
        label, count = counts.most_common(1)[0]
        return None if count < self.min_count else label


@dataclass
class StatisticalPunctuationBaseline:
    tagger: ContextMajorityTagger

    @classmethod
    def fit(cls, rows: list[dict]) -> "StatisticalPunctuationBaseline":
        tagger = ContextMajorityTagger.fit(
            [row["input"] for row in rows],
            [row["labels"] for row in rows],
            default_label="O",
            validator=validate_punctuation_label,
        )
        return cls(tagger=tagger)

    def predict_labels(self, text: str) -> list[str]:
        return self.tagger.predict_labels(text)

    def punctuate(self, text: str) -> str:
        return labels_to_punctuation(text, self.predict_labels(text))


@dataclass
class StatisticalSegmentationBaseline:
    tagger: ContextMajorityTagger

    @classmethod
    def fit(cls, rows: list[dict]) -> "StatisticalSegmentationBaseline":
        tagger = ContextMajorityTagger.fit(
            [row["input"] for row in rows],
            [row["labels"] for row in rows],
            default_label="O",
            validator=validate_segmentation_label,
        )
        return cls(tagger=tagger)

    def predict_labels(self, text: str) -> list[str]:
        return self.tagger.predict_labels(text)

    def segment(self, text: str) -> str:
        return labels_to_segmentation(text, self.predict_labels(text))
