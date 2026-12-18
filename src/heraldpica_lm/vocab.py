"""Character vocabulary for the local tiny LM; checks fixed special positions."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Iterable

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


class VocabError(ValueError):
    """Malformed or misaligned character vocabulary."""


class CharVocab:
    def __init__(self, tokens: list[str]) -> None:
        if len(tokens) < 2 or tokens[:2] != [PAD_TOKEN, UNK_TOKEN]:
            raise VocabError("vocab must start with <pad>, <unk>")
        if len(set(tokens)) != len(tokens):
            raise VocabError("vocab tokens must be unique")
        if any(not isinstance(token, str) or not token for token in tokens):
            raise VocabError("vocab tokens must be non-empty strings")
        self.tokens = list(tokens)
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    def encode(self, text: str, max_chars: int | None = None) -> list[int]:
        if max_chars is not None:
            text = text[:max_chars]
        return [self.token_to_id.get(character, self.unk_id) for character in text]

    def decode_ids(self, ids: Iterable[int]) -> str:
        parts: list[str] = []
        for value in ids:
            index = int(value)
            if not 0 <= index < len(self.tokens):
                raise VocabError(f"token id out of range: {value!r}")
            if index >= 2:
                parts.append(self.tokens[index])
        return "".join(parts)

    def to_dict(self) -> dict:
        return {"special_tokens": {"pad": PAD_TOKEN, "unk": UNK_TOKEN}, "tokens": list(self.tokens)}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    @classmethod
    def from_dict(cls, payload: dict) -> "CharVocab":
        if not isinstance(payload, dict) or not isinstance(payload.get("tokens"), list):
            raise VocabError("vocab payload is missing a tokens list")
        return cls(list(payload["tokens"]))

    @classmethod
    def load(cls, path: str | Path) -> "CharVocab":
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise VocabError(f"cannot read vocab: {error}") from error
        return cls.from_dict(payload)


def build_vocab_from_texts(
    texts: Iterable[str],
    max_vocab_size: int = 8000,
    min_freq: int = 2,
) -> CharVocab:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(text)
    if max_vocab_size < 2:
        raise VocabError("max_vocab_size must be at least 2 for pad and unk")
    kept = [token for token, count in counter.most_common() if count >= min_freq][: max_vocab_size - 2]
    return CharVocab([PAD_TOKEN, UNK_TOKEN, *kept])
