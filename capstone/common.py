from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

GT_LABELS = ("폐기", "보존기간재책정(10년)", "보존기간재책정(30년)", "보류")
INPUT_FIELDS = ("department", "production_year", "retention_years", "expiry_year", "title", "volumes")


def clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(value))).strip()


def compact(value: Any) -> str:
    return re.sub(r"\s+", "", clean(value))


def normalize_decision(value: Any) -> str | None:
    text = compact(value)
    # Correct only a documented spelling error, never reinterpret a decision.
    if text == "페기":
        text = "폐기"
    if not text:
        return None
    if text in ("폐기", "보류") or re.fullmatch(r"보존기간재책정\((?:\d+년|준영구|영구)\)", text):
        return text
    raise ValueError(f"Unrecognized decision: {value!r}")


def decision_parts(label: str) -> dict:
    if label == "폐기":
        return {"decision": "폐기", "target_retention": None}
    if label == "보류":
        return {"decision": "보류", "target_retention": None}
    return {"decision": "보존기간 재책정", "target_retention": label.split("(")[1][:-1]}


def digest(value: Any, length: int = 16) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:length]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            result = {}
            for key in fields:
                value = row.get(key)
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False)
                # Prevent spreadsheet formula execution when exporting user text.
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    value = "'" + value
                result[key] = value
            writer.writerow(result)
