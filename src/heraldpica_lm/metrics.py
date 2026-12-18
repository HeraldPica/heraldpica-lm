"""Internal token-labelling metrics (ported from the legacy evaluation helpers)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class SummaryMetrics:
    accuracy: float
    macro_f1: float
    non_o_macro_f1: float
    non_o_micro_f1: float


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def classification_report(
    gold_labels: Iterable[str],
    pred_labels: Iterable[str],
    labels: Iterable[str] | None = None,
) -> dict[str, ClassMetrics]:
    gold, pred = list(gold_labels), list(pred_labels)
    if len(gold) != len(pred):
        raise ValueError("gold and prediction lengths differ")
    label_list = list(labels) if labels is not None else sorted(set(gold) | set(pred))
    gold_counts = Counter(gold)
    report: dict[str, ClassMetrics] = {}
    for label in label_list:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        precision, recall, f1 = precision_recall_f1(tp, fp, fn)
        report[label] = ClassMetrics(precision, recall, f1, gold_counts[label])
    return report


def accuracy(gold_labels: Iterable[str], pred_labels: Iterable[str]) -> float:
    gold, pred = list(gold_labels), list(pred_labels)
    if len(gold) != len(pred):
        raise ValueError("gold and prediction lengths differ")
    return sum(1 for g, p in zip(gold, pred) if g == p) / len(gold) if gold else 0.0


def micro_f1_for_labels(
    gold_labels: Iterable[str], pred_labels: Iterable[str], positive_labels: Iterable[str]
) -> float:
    gold, pred = list(gold_labels), list(pred_labels)
    positives = set(positive_labels)
    tp = sum(1 for g, p in zip(gold, pred) if g == p and g in positives)
    fp = sum(1 for g, p in zip(gold, pred) if g != p and p in positives)
    fn = sum(1 for g, p in zip(gold, pred) if g != p and g in positives)
    return precision_recall_f1(tp, fp, fn)[2]


def summarize_report(
    gold_labels: Iterable[str], pred_labels: Iterable[str], labels: Iterable[str], o_label: str = "O"
) -> SummaryMetrics:
    gold, pred = list(gold_labels), list(pred_labels)
    label_list = list(labels)
    report = classification_report(gold, pred, labels=label_list)
    non_o_labels = [label for label in label_list if label != o_label]
    macro_f1 = sum(item.f1 for item in report.values()) / len(report) if report else 0.0
    non_o_macro_f1 = (
        sum(report[label].f1 for label in non_o_labels) / len(non_o_labels) if non_o_labels else 0.0
    )
    return SummaryMetrics(
        accuracy=accuracy(gold, pred),
        macro_f1=macro_f1,
        non_o_macro_f1=non_o_macro_f1,
        non_o_micro_f1=micro_f1_for_labels(gold, pred, non_o_labels),
    )


def metrics_to_dict(metrics: ClassMetrics | SummaryMetrics) -> dict[str, float | int]:
    return {
        key: round(value, 6) if isinstance(value, float) else value
        for key, value in metrics.__dict__.items()
    }
