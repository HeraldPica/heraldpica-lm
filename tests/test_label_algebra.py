from __future__ import annotations

import pytest

from heraldpica_lm.constants import PUNCTUATION_LABELS, SEGMENT_BREAK_LABELS, SEGMENTATION_LABELS
from heraldpica_lm.labels import (
    LabelConfig,
    LabelError,
    LabelMismatchError,
    derive_segmentation_label,
    validate_punctuation_label,
)
from heraldpica_lm.vocab import CharVocab, VocabError


def test_every_punctuation_label_maps_to_known_segmentation_label() -> None:
    for label in PUNCTUATION_LABELS:
        assert derive_segmentation_label(label) in SEGMENTATION_LABELS


def test_strong_punctuation_breaks_and_enum_background_do_not() -> None:
    for label in ("COMMA", "PERIOD", "QUESTION", "COLON", "SEMICOLON"):
        assert derive_segmentation_label(label) == "B"
    assert derive_segmentation_label("ENUM") == "O"
    assert derive_segmentation_label("O") == "O"
    assert SEGMENT_BREAK_LABELS == {"COMMA", "PERIOD", "QUESTION", "COLON", "SEMICOLON"}


def test_unknown_label_and_misaligned_label_maps_are_rejected() -> None:
    with pytest.raises(LabelError, match="unknown"):
        validate_punctuation_label("BREAK")
    with pytest.raises(LabelError, match="unknown"):
        derive_segmentation_label("BREAK")
    payload = {
        "labels": ["O", "COMMA", "PERIOD"],
        "label_to_id": {"O": 0, "COMMA": 1, "PERIOD": 2},
        "id_to_label": {"0": "O", "1": "PERIOD", "2": "COMMA"},
    }
    with pytest.raises(LabelMismatchError, match="id_to_label"):
        LabelConfig.from_payload(payload)
    with pytest.raises(LabelMismatchError, match="expected"):
        LabelConfig.from_payload({"labels": ["O", "B"]}, expected_labels=["O", "COMMA"])
    config = LabelConfig.from_payload({"labels": ["O", "B"]}, expected_labels=["O", "B"])
    with pytest.raises(LabelMismatchError, match="misaligned"):
        config.validate_id2label({"0": "B", "1": "O"})


def test_vocab_special_positions_and_unknown_encoding_are_explicit() -> None:
    with pytest.raises(VocabError, match="start"):
        CharVocab(["<unk>", "<pad>", "甲"])
    with pytest.raises(VocabError, match="unique"):
        CharVocab(["<pad>", "<unk>", "甲", "甲"])
    vocab = CharVocab(["<pad>", "<unk>", "甲", "乙"])
    assert vocab.encode("甲丙乙") == [2, 1, 3]
    assert vocab.decode_ids([2, 0, 3]) == "甲乙"
