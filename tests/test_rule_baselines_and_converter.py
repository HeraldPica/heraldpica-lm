from __future__ import annotations

import pytest

from heraldpica_lm.baseline import (
    ENUM_MARKERS,
    StatisticalSegmentationBaseline,
    punctuate,
    segment,
)
from heraldpica_lm.converter import (
    labels_to_punctuation,
    labels_to_segmentation,
    parse_annotated_text,
    punctuation_output_to_labels,
    segmentation_output_to_labels,
    split_sample,
    validate_segmentation_matches_punctuation,
)
from heraldpica_lm.labels import LabelError

SAMPLE = "何等為十二一者本為癡二者從癡為所作行"
PUNCTUATED = "何等為十二？一者本為癡，二者從癡為所作行。"
SEGMENTED = "何等為十二/一者本為癡/二者從癡為所作行"


def test_rule_punctuation_marks_question_and_enumeration_heads() -> None:
    assert punctuate(SAMPLE) == PUNCTUATED
    assert ENUM_MARKERS == "一二三四五六七八九十"
    assert punctuate("") == "" and segment("") == ""


def test_rule_segmentation_breaks_after_question_and_before_each_member() -> None:
    assert segment(SAMPLE) == SEGMENTED


def test_statistical_baseline_still_fits_from_label_rows() -> None:
    rows = [{"input": "一二三", "labels": ["O", "B", "O"]} for _ in range(3)]
    model = StatisticalSegmentationBaseline.fit(rows)
    assert model.predict_labels("一二三") == ["O", "B", "O"]


def test_parse_repeated_punctuation_empty_input_and_roundtrip() -> None:
    sample = parse_annotated_text("甲，乙，，丙！！\n丁", source="fixture")
    assert sample.input_text == "甲乙丙丁"
    assert sample.punctuation_labels == ["COMMA", "COMMA", "PERIOD", "O"]
    assert sample.segmentation_labels == ["B", "B", "B", "O"]
    assert punctuation_output_to_labels(sample.input_text, sample.punctuation_output) == sample.punctuation_labels
    assert segmentation_output_to_labels(sample.input_text, sample.segmentation_output) == sample.segmentation_labels
    empty = parse_annotated_text("")
    assert empty.input_text == "" and empty.punctuation_output == "" and empty.segmentation_output == ""
    assert labels_to_punctuation("", []) == ""
    assert labels_to_segmentation("", []) == ""
    assert punctuation_output_to_labels("", "") == []


def test_converter_rejects_unknown_labels_and_mutated_output() -> None:
    with pytest.raises(LabelError, match="unknown"):
        labels_to_punctuation("甲", ["BREAK"])
    with pytest.raises(LabelError, match="unknown"):
        labels_to_segmentation("甲", ["X"])
    with pytest.raises(ValueError, match="changed input"):
        punctuation_output_to_labels("甲", "乙。")
    with pytest.raises(ValueError, match="extra"):
        segmentation_output_to_labels("甲", "甲/乙")
    with pytest.raises(ValueError, match="missing"):
        punctuation_output_to_labels("甲乙", "甲")
    with pytest.raises(LabelError, match="mismatch"):
        validate_segmentation_matches_punctuation(["ENUM"], ["B"])
    with pytest.raises(ValueError, match="positive"):
        split_sample(parse_annotated_text("甲"), 0)


def test_chunking_preserves_original_characters_and_labels() -> None:
    sample = parse_annotated_text("甲乙丙丁，戊己庚辛。")
    chunks = split_sample(sample, 3)
    assert [chunk.input_text for chunk in chunks] == ["甲乙丙", "丁戊己", "庚辛"]
    assert "".join(chunk.input_text for chunk in chunks) == sample.input_text
    assert sum((chunk.punctuation_labels for chunk in chunks), []) == sample.punctuation_labels
