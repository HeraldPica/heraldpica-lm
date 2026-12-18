from __future__ import annotations

import json
from pathlib import Path

import pytest

from heraldpica_lm.inference import ModelVerificationError, load_label_config, verify_model_dir
from heraldpica_lm.labels import LabelMismatchError


def _windows(text: str, labels: list[str]) -> list[dict]:
    return [{"input": text, "punctuation_labels": labels, "loss_mask": [1] * len(text)}]


def test_tiny_training_small_batch_real_loss_output_and_verified_inference(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from heraldpica_lm.converter import labels_to_punctuation
    from heraldpica_lm.tiny import (
        TinyModelError,
        load_tiny_checkpoint,
        predict_tiny,
        train_tiny,
    )

    train = [
        *_windows("甲乙丙", ["O", "COMMA", "O"]),
        *_windows("丁戊己", ["O", "PERIOD", "O"]),
        *_windows("庚辛壬", ["O", "QUESTION", "O"]),
        *_windows("癸甲乙", ["O", "COMMA", "O"]),
    ]
    valid = [
        *_windows("甲乙丙", ["O", "COMMA", "O"]),
        *_windows("丁戊己", ["O", "PERIOD", "O"]),
    ]
    summary = train_tiny(train, valid, output_dir=tmp_path / "tiny", epochs=2, batch_size=2, seed=5)
    assert summary["training_rows"] == 4 and summary["valid_rows"] == 2
    assert summary["epochs_completed"] == 2 and len(summary["history"]) == 2
    for record in summary["history"]:
        assert record["train_supervised_positions"] == 12
        assert record["valid_supervised_positions"] == 6
        assert record["steps"] == 2
        assert __import__("math").isfinite(record["train_loss"])
        assert __import__("math").isfinite(record["valid_loss"])
        assert 0.0 <= record["valid_accuracy"] <= 1.0
    model, vocab, labels = load_tiny_checkpoint(tmp_path / "tiny" / "tiny.pt", tmp_path / "tiny" / "verification.json")
    assert labels == ["O", "COMMA", "PERIOD", "QUESTION", "COLON", "SEMICOLON", "ENUM"]
    predictions = predict_tiny(model, vocab, ["甲乙丙", "丁戊"])
    assert [len(row) for row in predictions] == [3, 2]
    assert all(label in labels for row in predictions for label in row)
    assert labels_to_punctuation("甲乙丙", predictions[0]).startswith("甲")
    with pytest.raises(TinyModelError, match="verified"):
        load_tiny_checkpoint(tmp_path / "tiny" / "tiny.pt", tmp_path / "tiny" / "summary.json")
    tampered = tmp_path / "tiny" / "copy.pt"
    tampered.write_bytes((tmp_path / "tiny" / "tiny.pt").read_bytes() + b"x")
    with pytest.raises(TinyModelError, match="verified"):
        load_tiny_checkpoint(tampered, tmp_path / "tiny" / "verification.json")
    with pytest.raises(Exception, match="unknown"):
        train_tiny(_windows("甲", ["BREAK"]), valid, output_dir=tmp_path / "bad")


def _dummy_model_dir(path: Path) -> None:
    path.mkdir()
    (path / "model.safetensors").write_bytes(b"weights")
    (path / "config.json").write_text('{"id2label": {"0": "O", "1": "B"}}', encoding="utf-8")
    (path / "label_config.json").write_text(
        json.dumps({"labels": ["O", "B"], "label_to_id": {"O": 0, "B": 1}, "id_to_label": {"0": "O", "1": "B"}}),
        encoding="utf-8",
    )


def test_model_directory_hash_verification_and_label_config_mismatch(tmp_path: Path) -> None:
    import hashlib

    model_dir = tmp_path / "model"
    _dummy_model_dir(model_dir)
    files = {}
    for name in ("model.safetensors", "config.json", "label_config.json"):
        data = (model_dir / name).read_bytes()
        files[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = tmp_path / "weights.json"
    manifest.write_text(
        json.dumps({"weights": [{"logical_id": "asset:weights/test", "task": "segmentation", "labels": ["O", "B"], "files": files}]}),
        encoding="utf-8",
    )
    receipt = verify_model_dir(model_dir, manifest, task="segmentation")
    assert receipt["logical_id"] == "asset:weights/test"
    assert load_label_config(model_dir, receipt).labels == ("O", "B")
    with pytest.raises(ModelVerificationError, match="exactly one"):
        verify_model_dir(model_dir, manifest, task="punctuation")
    (model_dir / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ModelVerificationError, match="exactly one"):
        verify_model_dir(model_dir, manifest, task="segmentation")
    bad_label = model_dir / "label_config.json"
    bad_label.write_text(json.dumps({"labels": ["B", "O"]}), encoding="utf-8")
    with pytest.raises(LabelMismatchError, match="expected"):
        load_label_config(model_dir, {"labels": ["O", "B"]})
