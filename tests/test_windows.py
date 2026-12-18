from __future__ import annotations

import pytest

from heraldpica_lm.constants import SEGMENT_BREAK_LABELS
from heraldpica_lm.labels import LabelError
from heraldpica_lm.windows import (
    CONTEXT,
    TARGET,
    annotated_windows,
    assemble_targets,
    build_corpus_windows,
    cclue_windows,
    iter_windows,
    to_plain,
    to_plain_with_spans,
)


def test_short_tail_and_boundary_coverage_and_budget() -> None:
    assert TARGET + 2 * CONTEXT == 510
    for length in (1, 32, 383, 384, 385, 447, 448, 503, 1000):
        plain, labels = to_plain("甲" * length)
        windows = list(iter_windows(plain, labels))
        assert assemble_targets(windows) == plain
        for window in windows:
            assert window["target_end"] > window["target_start"]
            assert len(window["input"]) <= 510


def test_unpunctuated_text_is_mlm_eligible_but_unsupervised() -> None:
    plain, labels = to_plain("甲乙丙丁" * 200)
    windows = list(iter_windows(plain, labels))
    assert windows
    for window in windows:
        assert set(window["mlm"]) == {"1"}
        assert set(window["sup"]) == {"0"}
        assert window["sup_reliable"] is False


def test_punctuated_text_supervises_target_context_only_and_mlm_whole_window() -> None:
    text = ("甲乙丙丁，" * 120) + "。"
    plain, labels = to_plain(text)
    windows = list(iter_windows(plain, labels))
    reliable = [window for window in windows if window["sup_reliable"]]
    assert reliable
    for window in reliable:
        left = window["target_start"] - window["window_start"]
        right = window["window_end"] - window["target_end"]
        assert set(window["sup"][:left]) <= {"0"}
        assert set(window["sup"][len(window["sup"]) - right :]) <= {"0"} if right else True
        assert "1" in window["sup"]
        assert set(window["mlm"]) == {"1"} and len(window["mlm"]) == len(window["input"])


def test_annotated_windows_keep_original_offsets_and_cross_window_tiling() -> None:
    text = "甲，乙！！丙丁\n戊？" + "己" * 400
    plain, labels, spans = to_plain_with_spans(text)
    assert [text[index] for index in spans] == list(plain)
    assert labels[0] == "COMMA" and labels[1] == "PERIOD" and labels[4] == "QUESTION"
    windows = annotated_windows(text, doc_id="doc:offset", work_id="work:offset", source_asset_id="asset:test@1")
    assert len(windows) >= 2
    assert assemble_targets(windows) == plain
    for window in windows:
        assert len(window["original_offsets"]) == len(window["input"])
        for offset, character in zip(window["original_offsets"], window["input"]):
            assert text[offset] == character
        assert len(window["loss_mask"]) == len(window["input"])
        assert len(window["punctuation_labels"]) == len(window["input"])
        assert len(window["segmentation_labels"]) == len(window["input"])


def test_cclue_windows_score_each_character_once_and_enum_is_not_break() -> None:
    doc = {
        "doc_id": "d0", "text": "甲" * 1000,
        "labels": {"punctuation": ["PERIOD" if index % 7 == 6 else "O" for index in range(1000)]},
    }
    windows = cclue_windows(doc, target=384, context=64)
    seen: dict[int, int] = {}
    for window in windows:
        for index, flag in enumerate(window["loss_mask"]):
            if flag:
                absolute = window["window_start"] + index
                seen[absolute] = seen.get(absolute, 0) + 1
                assert window["punctuation_labels"][index] == doc["labels"]["punctuation"][absolute]
        assert sum(window["loss_mask"]) == window["target_end"] - window["target_start"]
        assert len(window["loss_mask"]) == len(window["input"])
    assert len(seen) == 1000 and set(seen.values()) == {1}
    doc2 = {"doc_id": "d1", "text": "甲乙丙丁", "labels": {"punctuation": ["ENUM", "COMMA", "PERIOD", "O"]}}
    window = cclue_windows(doc2)[0]
    assert "ENUM" not in SEGMENT_BREAK_LABELS
    assert window["segmentation_labels"] == ["O", "B", "B", "O"]
    assert cclue_windows({"doc_id": "empty", "text": "", "labels": {"punctuation": []}}, target=4) == []
    with pytest.raises(LabelError, match="unknown"):
        cclue_windows({"doc_id": "bad", "text": "甲", "labels": {"punctuation": ["WHAT"]}})
    with pytest.raises(ValueError, match="mismatch"):
        cclue_windows({"doc_id": "bad", "text": "甲乙", "labels": {"punctuation": ["O"]}})


def test_empty_text_has_no_windows_and_unknown_labels_rejected() -> None:
    assert to_plain("") == ("", [])
    assert list(iter_windows("", [])) == []
    with pytest.raises(LabelError, match="unknown"):
        list(iter_windows("甲", ["BREAK"]))
    with pytest.raises(ValueError, match="mismatch"):
        list(iter_windows("甲", []))


def test_corpus_documents_build_work_isolated_train_and_valid(tmp_path) -> None:
    docs = [
        {"doc_id": "d/train", "work_id": "work/train", "edition_id": "e1", "source_asset_id": "asset:text/train@1",
         "text": "甲乙丙丁，" * 40 + "。"},
        {"doc_id": "d/valid", "work_id": "work/valid", "edition_id": "e2", "source_asset_id": "asset:text/valid@1",
         "text": "戊己庚辛，" * 40 + "。"},
    ]
    manifest = build_corpus_windows(docs, tmp_path / "windows", valid_work_ids=["work/valid"], target=64, context=8)
    assert manifest["windows"]["train"] > 0 and manifest["windows"]["valid"] > 0
    assert manifest["valid_work_ids"] == ["work/valid"]
    train_path = tmp_path / "windows" / "train.jsonl"
    valid_path = tmp_path / "windows" / "valid.jsonl"
    assert train_path.is_file() and valid_path.is_file()
    train_rows = [line for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all('"work_id":"work/train"' in line for line in train_rows)
    with pytest.raises(LabelError, match="not present"):
        build_corpus_windows(docs, tmp_path / "bad", valid_work_ids=["missing"])
