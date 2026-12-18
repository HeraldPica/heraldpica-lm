"""Small local PyTorch character tagger for offline training smoke checks.

This is intentionally a tiny CNN/embedding tagger, not a claim about the
production JuDou checkpoint.  It shares the same label contract and window
input so the loss/mask/offset checks exercise real code paths.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from .constants import CODE_LABEL, PUNCTUATION_LABELS
from .labels import LabelError, validate_punctuation_label
from .metrics import accuracy, summarize_report
from .vocab import CharVocab, VocabError, build_vocab_from_texts

try:  # keep rule/window modules importable without torch
    import torch
    from torch import nn
    import torch.nn.functional as functional
except ImportError:  # pragma: no cover - exercised only in minimal environments
    torch = None
    nn = None
    functional = None


class TinyModelError(ValueError):
    """Malformed tiny checkpoint or batch."""


@dataclass(frozen=True)
class TinyConfig:
    vocab_size: int
    num_classes: int
    embedding_dim: int = 32
    hidden_channels: int = 64
    kernel_size: int = 3

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


BaseModule = nn.Module if nn is not None else object


class TinyCharTagger(BaseModule):
    def __init__(self, config: TinyConfig) -> None:
        if nn is None or torch is None:
            raise ModuleNotFoundError("PyTorch is required for TinyCharTagger")
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.conv = nn.Conv1d(config.embedding_dim, config.hidden_channels, config.kernel_size, padding=config.kernel_size // 2)
        self.classifier = nn.Linear(config.hidden_channels, config.num_classes)

    def forward(self, input_ids):
        hidden = self.embedding(input_ids)
        hidden = hidden.transpose(1, 2)
        hidden = functional.relu(self.conv(hidden))
        hidden = hidden.transpose(1, 2)
        return self.classifier(hidden)


def _require_torch() -> None:
    if torch is None or nn is None:
        raise ModuleNotFoundError("PyTorch is required for local tiny training/inference")


def _rows_from_windows(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for index, row in enumerate(windows):
        text = row.get("input")
        if not isinstance(text, str):
            raise TinyModelError(f"window {index} has no input text")
        labels = row.get("punctuation_labels")
        if labels is None and isinstance(row.get("punct"), str):
            try:
                labels = [CODE_LABEL[code] for code in row["punct"]]
            except KeyError as error:
                raise LabelError(f"unknown compact punctuation code in window {index}") from error
        if not isinstance(labels, list) or len(labels) != len(text):
            raise TinyModelError(f"window {index} punctuation labels absent or length mismatch")
        for label in labels:
            validate_punctuation_label(label)
        if "loss_mask" in row:
            mask = list(row["loss_mask"])
        elif isinstance(row.get("sup"), str):
            mask = [1 if flag == "1" else 0 for flag in row["sup"]]
        else:
            mask = [1] * len(text)
        if len(mask) != len(text) or any(value not in (0, 1, True, False) for value in mask):
            raise TinyModelError(f"window {index} loss_mask has wrong length or values")
        if not any(mask):
            continue
        parsed.append({"input": text, "labels": labels, "mask": [int(value) for value in mask]})
    if not parsed:
        raise TinyModelError("no supervised windows available")
    return parsed


def _batch(rows: list[dict[str, Any]], vocab: CharVocab, label_to_id: dict[str, int]):
    max_length = max(len(row["input"]) for row in rows)
    input_ids = torch.zeros((len(rows), max_length), dtype=torch.long)
    targets = torch.full((len(rows), max_length), -100, dtype=torch.long)
    for index, row in enumerate(rows):
        ids = vocab.encode(row["input"])
        input_ids[index, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        for position, (label, flag) in enumerate(zip(row["labels"], row["mask"])):
            if flag:
                targets[index, position] = label_to_id[label]
    return input_ids, targets


def _loss_and_counts(model, input_ids, targets):
    logits = model(input_ids)
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    loss = functional.cross_entropy(flat_logits, flat_targets, ignore_index=-100, reduction="sum")
    count = int((flat_targets != -100).sum().item())
    loss = loss / max(1, count)
    predicted = flat_logits.argmax(dim=-1)
    valid = flat_targets != -100
    correct = int((predicted[valid] == flat_targets[valid]).sum().item())
    predicted_labels = [PUNCTUATION_LABELS[int(index)] for index in predicted[valid].detach().cpu().tolist()]
    gold_labels = [PUNCTUATION_LABELS[int(index)] for index in flat_targets[valid].detach().cpu().tolist()]
    return loss, count, correct, gold_labels, predicted_labels


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def train_tiny(
    train_windows: list[dict[str, Any]],
    valid_windows: list[dict[str, Any]],
    *,
    output_dir: str | Path,
    epochs: int = 1,
    batch_size: int = 4,
    learning_rate: float = 1e-2,
    seed: int = 17,
    device: str = "cpu",
    max_steps: int = 0,
) -> dict[str, Any]:
    _require_torch()
    if epochs < 1 or batch_size < 1 or max_steps < 0:
        raise ValueError("epochs/batch_size must be positive and max_steps non-negative")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available for tiny training")
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    train_rows = _rows_from_windows(train_windows)
    valid_rows = _rows_from_windows(valid_windows)
    vocab = build_vocab_from_texts([row["input"] for row in train_rows], max_vocab_size=200, min_freq=1)
    label_to_id = {label: index for index, label in enumerate(PUNCTUATION_LABELS)}
    config = TinyConfig(vocab_size=len(vocab), num_classes=len(PUNCTUATION_LABELS))
    model = TinyCharTagger(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    steps_done = 0
    best_val = -1.0
    best_state: dict[str, Any] | None = None
    for epoch in range(epochs):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(train_rows), generator=generator).tolist()
        total_loss = 0.0
        supervised = 0
        steps = 0
        for start in range(0, len(order), batch_size):
            rows = [train_rows[index] for index in order[start : start + batch_size]]
            input_ids, targets = _batch(rows, vocab, label_to_id)
            input_ids, targets = input_ids.to(device), targets.to(device)
            optimizer.zero_grad()
            loss, count, _, _, _ = _loss_and_counts(model, input_ids, targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * count
            supervised += count
            steps += 1
            steps_done += 1
            if max_steps and steps_done >= max_steps:
                break
        model.eval()
        valid_loss_sum = 0.0
        valid_count = 0
        valid_correct = 0
        gold_all: list[str] = []
        pred_all: list[str] = []
        with torch.no_grad():
            for start in range(0, len(valid_rows), batch_size):
                rows = valid_rows[start : start + batch_size]
                input_ids, targets = _batch(rows, vocab, label_to_id)
                input_ids, targets = input_ids.to(device), targets.to(device)
                loss, count, correct, gold, predicted = _loss_and_counts(model, input_ids, targets)
                valid_loss_sum += float(loss.item()) * count
                valid_count += count
                valid_correct += correct
                gold_all.extend(gold)
                pred_all.extend(predicted)
        val_accuracy = valid_correct / max(1, valid_count)
        summary_metrics = summarize_report(gold_all, pred_all, labels=PUNCTUATION_LABELS)
        record = {
            "epoch": epoch + 1,
            "steps": steps,
            "train_supervised_positions": supervised,
            "train_loss": round(total_loss / max(1, supervised), 6),
            "valid_supervised_positions": valid_count,
            "valid_loss": round(valid_loss_sum / max(1, valid_count), 6),
            "valid_accuracy": round(val_accuracy, 6),
            "valid_macro_f1": round(summary_metrics.macro_f1, 6),
            "seconds": round(time.perf_counter() - started, 3),
        }
        history.append(record)
        if val_accuracy > best_val:
            best_val = val_accuracy
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        if max_steps and steps_done >= max_steps:
            break
    if best_state is None:
        best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    checkpoint = output / "tiny.pt"
    torch.save(
        {
            "format": "heraldpica-lm-tiny-v1",
            "config": config.as_dict(),
            "state_dict": best_state,
            "vocab_tokens": vocab.tokens,
            "labels": PUNCTUATION_LABELS,
        },
        checkpoint,
    )
    digest = _sha256_file(checkpoint)
    verification = {
        "schemaVersion": 1,
        "weights": [
            {
                "logical_id": "trained:tiny-token-tagger",
                "task": "punctuation",
                "sha256": digest,
                "size": checkpoint.stat().st_size,
                "labels": PUNCTUATION_LABELS,
                "vocab_size": len(vocab),
            }
        ],
    }
    (output / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    summary = {
        "schema_version": "heraldpica-lm-tiny-summary-v1",
        "training_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "steps_done": steps_done,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "device": device,
        "vocab_size": len(vocab),
        "labels": PUNCTUATION_LABELS,
        "best_valid_accuracy": round(best_val, 6),
        "history": history,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
        "note": "tiny local educational/smoke tagger; not the JuDou production checkpoint",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def load_tiny_checkpoint(checkpoint: str | Path, verification_file: str | Path | None = None):
    _require_torch()
    path = Path(checkpoint)
    if verification_file is not None:
        manifest = json.loads(Path(verification_file).read_text(encoding="utf-8"))
        entries = manifest.get("weights", [])
        matches = [
            entry
            for entry in entries
            if entry.get("sha256") == _sha256_file(path) and entry.get("size") == path.stat().st_size
        ]
        if len(matches) != 1:
            raise TinyModelError("tiny checkpoint is not verified by the supplied manifest")
        expected_labels = matches[0].get("labels")
    else:
        expected_labels = None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise TinyModelError(f"cannot load tiny checkpoint safely: {error}") from error
    if not isinstance(payload, dict) or payload.get("format") != "heraldpica-lm-tiny-v1":
        raise TinyModelError("unsupported tiny checkpoint format")
    labels = list(payload["labels"])
    if labels != PUNCTUATION_LABELS or (expected_labels is not None and labels != list(expected_labels)):
        raise TinyModelError("tiny checkpoint labels are misaligned with the contract")
    vocab = CharVocab(list(payload["vocab_tokens"]))
    config = TinyConfig(**payload["config"])
    if config.vocab_size != len(vocab) or config.num_classes != len(labels):
        raise TinyModelError("tiny checkpoint config does not match vocab/labels")
    model = TinyCharTagger(config)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, vocab, labels


def predict_tiny(model, vocab: CharVocab, texts: list[str]) -> list[list[str]]:
    outputs: list[list[str]] = []
    with torch.no_grad():
        for text in texts:
            if not text:
                outputs.append([])
                continue
            ids = torch.tensor([vocab.encode(text)], dtype=torch.long)
            logits = model(ids)[0]
            outputs.append([PUNCTUATION_LABELS[int(index)] for index in logits.argmax(dim=-1).tolist()])
    return outputs
