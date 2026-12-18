"""Frozen punctuation and segmentation label definitions."""
from __future__ import annotations

PUNCT_LABELS = {
    "，": "COMMA",
    "。": "PERIOD",
    "？": "QUESTION",
    "：": "COLON",
    "；": "SEMICOLON",
    "、": "ENUM",
}
LABEL_PUNCTS = {label: punct for punct, label in PUNCT_LABELS.items()}
LABEL_PUNCTS["O"] = ""
PUNCTUATION_LABELS = ["O", "COMMA", "PERIOD", "QUESTION", "COLON", "SEMICOLON", "ENUM"]
SEGMENTATION_LABELS = ["O", "B"]
SEGMENT_BREAK_LABELS = {"COMMA", "PERIOD", "QUESTION", "COLON", "SEMICOLON"}
ASCII_TO_FULLWIDTH = str.maketrans(
    {",": "，", ".": "。", "?": "？", ":": "：", ";": "；", "!": "。", "！": "。"}
)
DROP_CHARS = set('"\'“”‘’「」『』《》〈〉（）()[]【】〔〕{}<>…—·﹏')
EXTRA_PUNCT = {"！": "PERIOD"}
LABEL_CODE = {
    "O": "O", "COMMA": "C", "PERIOD": "P", "QUESTION": "Q",
    "COLON": "K", "SEMICOLON": "S", "ENUM": "E",
}
CODE_LABEL = {value: key for key, value in LABEL_CODE.items()}
