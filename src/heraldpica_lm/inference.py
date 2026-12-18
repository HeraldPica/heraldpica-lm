"""Verified local Hugging Face token-classification inference for LM task heads."""
from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import json
from pathlib import Path
import sys
import types
from typing import Any

from .converter import labels_to_punctuation, labels_to_segmentation
from .labels import LabelConfig, LabelError, LabelMismatchError


class ModelVerificationError(ValueError):
    """Local model directory does not match a verification manifest entry."""


def _torchaudio_stub_if_broken() -> bool:
    """Work around a verified local torchaudio native-DLL load failure.

    ``transformers`` imports torchaudio unconditionally while loading BERT
    heads; the local torchaudio extension raises OSError 127 on DLL load.
    Only when the real module fails to import do we register an empty module
    so text-only token classification can proceed.  This mirrors the legacy
    local test harness workaround and is recorded as an environment note.
    """
    try:
        importlib.import_module("torchaudio")
        return False
    except (ImportError, OSError):
        for name in ("torchaudio", "torchaudio.transforms"):
            module = types.ModuleType(name)
            module.__spec__ = importlib.machinery.ModuleSpec(name, None)
            module.__version__ = "0.0.0-stub"
            sys.modules[name] = module
        return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model_dir(
    model_dir: str | Path,
    verification_file: str | Path,
    *,
    task: str | None = None,
) -> dict[str, Any]:
    """Match the complete declared file-hash set; refuse unverified/mixed directories."""
    directory = Path(model_dir).resolve()
    if not directory.is_dir():
        raise ModelVerificationError(f"model directory not found: {directory}")
    try:
        manifest = json.loads(Path(verification_file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelVerificationError(f"cannot read verification manifest: {error}") from error
    entries = manifest.get("weights") if isinstance(manifest, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ModelVerificationError("verification manifest has no weights entries")
    matches: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if task is not None and entry.get("task") != task:
            continue
        files = entry.get("files")
        if not isinstance(files, dict) or not files:
            continue
        ok = True
        for relative, expected in files.items():
            candidate = (directory / relative).resolve()
            try:
                candidate.relative_to(directory)
            except ValueError:
                ok = False
                break
            if not candidate.is_file() or not isinstance(expected, dict):
                ok = False
                break
            if (
                candidate.stat().st_size != expected.get("size")
                or _sha256_file(candidate) != expected.get("sha256")
            ):
                ok = False
                break
        if ok:
            matches.append(entry)
    if len(matches) != 1:
        raise ModelVerificationError(
            "model directory hashes do not match exactly one verification entry"
        )
    return dict(matches[0])


def load_label_config(model_dir: str | Path, receipt: dict[str, Any] | None = None) -> LabelConfig:
    path = Path(model_dir) / "label_config.json"
    if not path.is_file():
        raise LabelError(f"label config missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = receipt.get("labels") if receipt else None
    return LabelConfig.from_payload(payload, expected_labels=expected, source=str(path))


def encoded_word_ids(tokenizer: Any, chars: list[str], max_length: int) -> list[int | None]:
    encoded = tokenizer(chars, is_split_into_words=True, truncation=True, max_length=max_length)
    return encoded.word_ids()


def chunk_text(text: str, max_chars: int) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    return [text[index : index + max_chars] for index in range(0, len(text), max_chars)]


class TokenClassifierPredictor:
    """Load a verified local task-head directory and predict one label per input char."""

    def __init__(
        self,
        model_dir: str | Path,
        verification_file: str | Path,
        *,
        task: str | None = None,
        device: str = "cpu",
        max_chars: int = 510,
    ) -> None:
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        self.model_dir = Path(model_dir).resolve()
        self.receipt = verify_model_dir(self.model_dir, verification_file, task=task)
        self.task = task or self.receipt.get("task")
        self.max_chars = max_chars
        self.torchaudio_stubbed = _torchaudio_stub_if_broken()
        try:
            import torch
            from transformers import AutoModelForTokenClassification, AutoTokenizer
        except ImportError as error:
            raise ImportError(
                "real LM head inference requires torch and transformers in the local Python environment"
            ) from error
        self._torch = torch
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir), local_files_only=True, use_fast=True
            )
            self.model = AutoModelForTokenClassification.from_pretrained(
                str(self.model_dir), local_files_only=True
            )
        except Exception as error:
            raise RuntimeError(f"cannot load local verified model directory {self.model_dir}: {error}") from error
        self.label_config = load_label_config(self.model_dir, self.receipt)
        self.label_config.validate_id2label(self.model.config.id2label)
        self.labels = list(self.label_config.labels)
        self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def _predict_chunk(self, text: str) -> list[str]:
        chars = list(text)
        if not chars:
            return []
        encoded = self.tokenizer(
            chars,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_chars + 2,
        )
        word_ids = encoded.word_ids() if hasattr(encoded, "word_ids") else None
        if word_ids is None:
            word_ids = encoded_word_ids(self.tokenizer, chars, self.max_chars + 2)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self._torch.no_grad():
            logits = self.model(**encoded).logits
        pred_ids = logits.argmax(dim=-1)[0].detach().cpu().tolist()
        chunk_labels = ["O"] * len(chars)
        seen: set[int] = set()
        for pred_id, word_id in zip(pred_ids, word_ids):
            if word_id is None or word_id in seen or word_id < 0 or word_id >= len(chunk_labels):
                continue
            label = self.label_config.decode([int(pred_id)])[0]
            chunk_labels[word_id] = label
            seen.add(word_id)
        if len(seen) != len(chars):
            missing = len(chars) - len(seen)
            raise LabelError(f"tokenizer could not align {missing} character positions to subwords")
        return chunk_labels

    def predict_labels(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        labels: list[str] = []
        for chunk in chunk_text(text, self.max_chars):
            labels.extend(self._predict_chunk(chunk))
        return labels

    def predict_punctuation(self, text: str) -> str:
        if self.task not in (None, "punctuation"):
            raise LabelError(f"predict_punctuation called with {self.task!r} model")
        return labels_to_punctuation(text, self.predict_labels(text))

    def predict_segmentation(self, text: str) -> str:
        if self.task not in (None, "segmentation"):
            raise LabelError(f"predict_segmentation called with {self.task!r} model")
        return labels_to_segmentation(text, self.predict_labels(text))
