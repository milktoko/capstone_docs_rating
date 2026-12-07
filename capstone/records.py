from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook

from .common import GT_LABELS, INPUT_FIELDS, clean, compact, digest, normalize_decision, sha256


def title_family(title: str) -> str:
    """Conservative date/volume normalization; keep semantic numbers, e.g. 6대."""
    value = compact(title)
    value = re.sub(r"(?:19|20)\d{2}(?:학년도|회계년도|회계연도|년도|년)?", "{YEAR}", value)
    value = re.sub(r"\d{1,2}(?:[~～-]\d{1,2})?월", "{MONTH}", value)
    value = re.sub(r"\d{1,2}일", "{DAY}", value)
    value = re.sub(r"[12]학기", "{TERM}", value)
    value = re.sub(r"제?\d+(?:책|권|호|분철)", "{VOLUME}", value)
    value = re.sub(r"[（(]\d+(?:[-/]\d+)?[)）]", "{VOLUME}", value)
    value = re.sub(r"[-_]\d+$", "{VOLUME}", value)
    return value


def read_records(path: Path, evaluation_year: int = 2026) -> tuple[list[dict], dict]:
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        if "통합 목록" not in wb.sheetnames:
            raise ValueError("Required sheet '통합 목록' is missing")
        source_hash = sha256(path)
        records = []
        for row_number, values in enumerate(wb["통합 목록"].iter_rows(values_only=True), 1):
            if row_number <= 3 or len(values) < 6 or not clean(values[5]):
                continue
            cells = {chr(65 + i): value for i, value in enumerate(values[:14])}
            required = ("B", "C", "D", "E", "F", "G", "L")
            if any(not clean(cells.get(col)) for col in required):
                raise ValueError(f"Missing required input/GT at row {row_number}")
            label = normalize_decision(cells["L"])
            if label not in GT_LABELS:
                raise ValueError(f"Unexpected GT class {label!r} at row {row_number}")
            metadata = dict(zip(INPUT_FIELDS, [clean(cells["B"]), int(cells["C"]), int(cells["D"]),
                                             int(cells["E"]), clean(cells["F"]), int(cells["G"])]))
            if metadata["volumes"] <= 0 or metadata["retention_years"] <= 0:
                raise ValueError(f"Invalid count/period at row {row_number}")
            flags = []
            if metadata["production_year"] + metadata["retention_years"] != metadata["expiry_year"]:
                flags.append("expiry_arithmetic_mismatch")
            if metadata["expiry_year"] >= evaluation_year:
                flags.append("not_expired_before_evaluation_year")
            if "사대부고" in metadata["department"] or "부설고" in metadata["department"]:
                flags.append("school_policy_required")
            exact_key = [compact(metadata[key]) for key in INPUT_FIELDS]
            family_key = [compact(metadata["department"]), title_family(metadata["title"])]
            records.append({
                "record_id": f"R2026-{row_number:06d}",
                "source": {"file": path.name, "sha256": source_hash, "sheet": "통합 목록", "row": row_number},
                "metadata": metadata, "decision_gt": label,
                "human_reviews": {
                    "department": {"decision": normalize_decision(cells.get("H")), "reason": clean(cells.get("I"))},
                    "specialist": {"decision": normalize_decision(cells.get("J")), "reason": clean(cells.get("K"))},
                },
                "exact_group_id": "E-" + digest(exact_key),
                "family_group_id": "F-" + digest(family_key),
                "family_key": family_key, "quality_flags": flags,
                "raw_cells": {key: str(value) if value is not None else None for key, value in cells.items()},
            })
        if not records:
            raise ValueError("No records were extracted")
        exact_groups = defaultdict(list)
        family_groups = defaultdict(list)
        for record in records:
            exact_groups[record["exact_group_id"]].append(record)
            family_groups[record["family_group_id"]].append(record)
        duplicate_groups = [{"group_id": key, "record_ids": [r["record_id"] for r in group],
                             "decisions": sorted({r["decision_gt"] for r in group})}
                            for key, group in sorted(exact_groups.items()) if len(group) > 1]
        # Confirm that departmental tabs are alternate views, not more samples.
        def normalized_signature(values):
            return tuple((normalize_decision(value) or "") if index in (7, 9, 11) else compact(value)
                         for index, value in enumerate(values[:14]) if index >= 1)
        integrated = Counter(normalized_signature(row) for row in wb["통합 목록"].iter_rows(min_row=4, max_col=14, values_only=True) if clean(row[5]))
        department_tabs = Counter()
        tab_counts = {}
        for sheet in wb:
            if sheet.title in ("통합 목록", "현황표"):
                continue
            valid = [row for row in sheet.iter_rows(min_row=4, max_col=14, values_only=True) if clean(row[5])]
            department_tabs.update(normalized_signature(row) for row in valid)
            tab_counts[sheet.title] = {"records": len(valid), "volumes": sum(int(row[6]) for row in valid)}
        summary_total = None
        for row in wb["현황표"].iter_rows(values_only=True):
            if len(row) >= 3 and compact(row[1]) == "합계":
                summary_total = int(row[2])
        audit = {
            "record_count": len(records), "sheet_count": len(wb.sheetnames),
            "decision_counts": dict(Counter(r["decision_gt"] for r in records)),
            "volume_total": sum(r["metadata"]["volumes"] for r in records), "summary_volume_total": summary_total,
            "production_year_range": [min(r["metadata"]["production_year"] for r in records), max(r["metadata"]["production_year"] for r in records)],
            "expiry_year_range": [min(r["metadata"]["expiry_year"] for r in records), max(r["metadata"]["expiry_year"] for r in records)],
            "department_sheet_counts": tab_counts, "department_tabs_match_integrated": integrated == department_tabs,
            "department_tab_difference_count": sum((integrated - department_tabs).values()) + sum((department_tabs - integrated).values()),
            "department_tab_comparison_normalization": "Whitespace normalized; known 페기 spelling corrected only in decision columns H/J/L. Raw integrated cells preserved.",
            "missing_human_decisions": {name: sum(r["human_reviews"][name]["decision"] is None for r in records) for name in ("department", "specialist")},
            "specialist_disagreement_count": sum(r["human_reviews"]["specialist"]["decision"] != r["decision_gt"] for r in records),
            "quality_flag_counts": dict(Counter(flag for r in records for flag in r["quality_flags"])),
            "exact_duplicate_groups": duplicate_groups, "exact_duplicate_extra_rows": sum(len(g) - 1 for g in exact_groups.values()),
            "exact_input_conflict_groups": [group for group in duplicate_groups if len(group["decisions"]) > 1],
            "family_group_count": len(family_groups),
            "family_groups_by_class": {label: len({r["family_group_id"] for r in records if r["decision_gt"] == label}) for label in GT_LABELS},
            "notes": ["Dates in this workbook are years, not full calendar dates.",
                      "Family groups are conservative heuristic candidates; audit before the final split.",
                      "Only the integrated sheet is a sample source. No record is dropped for disagreement with the policy."]
        }
        audit["summary_volume_difference"] = audit["volume_total"] - summary_total if summary_total is not None else None
        return records, audit
    finally:
        wb.close()
