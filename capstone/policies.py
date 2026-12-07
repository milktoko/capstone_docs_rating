from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

from .common import clean, compact, sha256

NS = {"p": "http://www.hancom.co.kr/hwpml/2011/paragraph"}


def paragraph_text(paragraph: ET.Element) -> str:
    return "".join("".join(node.itertext()) for node in paragraph.findall("p:run/p:t", NS))


def cell_text(cell: ET.Element) -> str:
    # Preserve paragraph boundaries, but concatenate runs inside one paragraph.
    return "\n".join(paragraph_text(p) for p in cell.findall("p:subList/p:p", NS)).strip()


def retention(label: str) -> dict:
    text = compact(label)
    match = re.fullmatch(r"(\d+)년", text)
    return {"label": text, "years": int(match[1]) if match else None}


def read_policies(path: Path) -> tuple[list[dict], dict, dict]:
    entries, summary_rows, general_paragraphs = [], [], []
    source_hash = sha256(path)
    scope = "ORG"
    with zipfile.ZipFile(path) as archive:
        sections = sorted(name for name in archive.namelist() if re.fullmatch(r"Contents/section\d+\.xml", name))
        for section_name in sections:
            root = ET.fromstring(archive.read(section_name))
            if section_name == "Contents/section0.xml":
                general_paragraphs = [paragraph_text(p) for p in root.findall("p:p", NS) if paragraph_text(p).strip()]
            for table_index, table in enumerate(root.findall(".//p:tbl", NS)):
                rows = []
                for tr in table.findall("p:tr", NS):
                    cells = {}
                    for tc in tr.findall("p:tc", NS):
                        col = int(tc.find("p:cellAddr", NS).get("colAddr"))
                        cells[col] = cell_text(tc)
                    rows.append(cells)
                if not rows:
                    continue
                header = compact(" ".join(rows[0].values()))
                if len(rows) == 1:
                    if "처리과공통업무" in header:
                        scope = "DEPT"
                    elif "기관공통업무" in header:
                        scope = "ORG"
                    continue
                if "연번" not in header or "보존기간" not in header:
                    continue
                detailed = "업무설명" in header and "기록물" in header
                previous_function = ""
                for row_index, row in enumerate(rows[1:], 2):
                    if not compact(row.get(0, "")).isdigit():
                        continue
                    ordinal = int(compact(row[0]))
                    previous_function = clean(row.get(1, previous_function))
                    if not detailed:
                        summary_rows.append({"scope": scope, "ordinal": ordinal, "task_name": clean(row.get(2)),
                                             "retention": retention(row.get(3, "")), "table_index": table_index})
                        continue
                    entries.append({
                        "policy_id": f"U2024-{scope}-{ordinal:03d}", "document_version": "2024", "scope": scope,
                        "ordinal": ordinal, "function": previous_function, "task_name": clean(row.get(2)),
                        "retention": retention(row.get(3, "")), "description": clean(row.get(4)),
                        "record_examples": clean(row.get(5)), "notes": clean(row.get(6)),
                        "original_cells": {str(key): value for key, value in row.items()},
                        "source": {"file": path.name, "sha256": source_hash, "section_xml": section_name,
                                   "table_index_zero_based": table_index, "table_row_one_based": row_index},
                        "quality_flags": [],
                    })
    if not entries or len({p["policy_id"] for p in entries}) != len(entries):
        raise ValueError("Missing or duplicate detailed policy entries")
    discrepancies = []
    for policy in entries:
        summary = next((row for row in summary_rows if row["scope"] == policy["scope"] and row["ordinal"] == policy["ordinal"]), None)
        if summary and (compact(summary["task_name"]) != compact(policy["task_name"]) or summary["retention"] != policy["retention"]):
            policy["quality_flags"].append("summary_detail_discrepancy")
            discrepancies.append({"policy_id": policy["policy_id"], "summary": summary,
                                  "detail": {"task_name": policy["task_name"], "retention": policy["retention"]}})
        if not policy["task_name"] or not policy["description"] or not policy["retention"]["label"]:
            raise ValueError(f"Incomplete policy: {policy['policy_id']}")
    context = {
        "source_file": path.name, "sha256": source_hash, "effective_date": "2024-01-01",
        "general_paragraphs": general_paragraphs,
        "scope_notes": [
            "The source is a retention scheduling reference, not an automatic disposal authorization.",
            "The source directs university-affiliated schools to the separate school common-task guideline.",
            "Policy numbers are table ordinals, not legal article numbers.",
            "Detailed rows are indexed; conflicting summary/index text must not silently override them.",
        ],
    }
    audit = {"entry_count": len(entries), "scope_counts": dict(Counter(p["scope"] for p in entries)),
             "summary_entry_count": len(summary_rows), "summary_detail_discrepancies": discrepancies,
             "retention_counts": dict(Counter(p["retention"]["label"] for p in entries)),
             "index_used_for_labels": False}
    return entries, context, audit
