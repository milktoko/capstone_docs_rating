from __future__ import annotations

import json
import re
from pathlib import Path

from openpyxl import load_workbook

from .common import clean, sha256, write_json, write_jsonl
from .matching import derive_decision


def import_review(workbook: Path, run: Path, output: Path) -> dict:
    if output.exists() or output.with_suffix(".summary.json").exists():
        raise FileExistsError("Review output already exists; choose a new output path")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    annotations = {a["record_id"]: a for a in map(json.loads, (run / manifest.get("annotation_file", "pilot_annotations.jsonl")).read_text(encoding="utf-8").splitlines())}
    policies = {p["policy_id"]: p for p in map(json.loads, (run / "policy_catalog.jsonl").read_text(encoding="utf-8").splitlines())}
    wb = load_workbook(workbook, read_only=True, data_only=False)
    imported, seen = [], set()
    try:
        ws = wb[manifest.get("review_sheet", "파일럿검수")]
        stream = ws.iter_rows(values_only=True)
        headers = next(stream)
        if len(set(headers)) != len(headers):
            raise ValueError("Duplicate review headers")
        for values in stream:
            row = dict(zip(headers, values))
            rid = clean(row.get("record_id"))
            if not rid:
                continue
            if rid in seen or rid not in annotations:
                raise ValueError(f"Duplicate or unknown record_id: {rid}")
            seen.add(rid)
            original = annotations[rid]
            if original.get("split", "train") != "train":
                raise ValueError("Evaluation records must use independent review import, never training review")
            if clean(row.get("심의회정답_수정금지")) != original["decision_gt"]:
                raise ValueError(f"Committee GT was changed: {rid}")
            status = clean(row.get("검수상태"))
            if status not in ("미검수", "승인", "수정", "반려", "추가근거필요"):
                raise ValueError(f"Invalid review status: {rid}: {status}")
            if status == "미검수":
                continue
            ids = [token.strip() for token in re.split(r"[;,\n]", clean(row.get("검수정책ID"))) if token.strip()]
            rule = clean(row.get("검수적용규칙")) or None
            note = clean(row.get("검수메모"))
            if status == "승인":
                # Approval accepts the machine proposal as-is; use 수정 to alter it.
                if ids and ids != original["proposed_policy_ids"]:
                    raise ValueError(f"Use 수정 when changing policy IDs: {rid}")
                if rule and rule != original["decision_rule_id"]:
                    raise ValueError(f"Use 수정 when changing application rule: {rid}")
                ids, rule = original["proposed_policy_ids"], original["decision_rule_id"]
            if status in ("승인", "수정") and not ids:
                raise ValueError(f"Approved/corrected evidence requires policy IDs: {rid}")
            if status == "수정" and (not rule or not note):
                raise ValueError(f"Correction requires an application rule and note: {rid}")
            if len(set(ids)) != len(ids) or any(pid not in policies for pid in ids):
                raise ValueError(f"Unknown or duplicate policy ID: {rid}: {ids}")
            valid_rules = (None, "EXPIRED_DISPOSAL_CANDIDATE", "RESET_TO_LONGER_POLICY_RETENTION", "EXTERNAL_CONTEXT_REQUIRED")
            if rule not in valid_rules:
                raise ValueError(f"Unknown rule: {rid}: {rule}")
            decisions = [derive_decision(original["metadata"], policies[pid], rule, manifest["config"]["evaluation_year"]) for pid in ids]
            reproduces = bool(decisions) and all(decision == original["decision_gt"] for decision in decisions)
            imported.append({
                "record_id": rid, "decision_gt": original["decision_gt"], "review_status": status,
                "reviewed_policy_ids": ids, "reviewed_rule_id": rule, "reviewer_note": note,
                "reviewed_evidence": [{"policy_id": pid, "description_quote": policies[pid]["original_cells"]["4"], "source": policies[pid]["source"]} for pid in ids],
                "rule_reproduces_gt": reproduces,
                "eligible_for_policy_training": status in ("승인", "수정"),
                "eligible_for_rule_training": status in ("승인", "수정") and reproduces,
                "decision_probability": None,
                "future_split_restriction": original.get("future_split_restriction", "train_only"),
                "split": original.get("split"),
                "source_review_sha256": sha256(workbook),
                "source_run_manifest_sha256": sha256(run / "manifest.json"),
            })
        if seen != set(annotations):
            raise ValueError("Review workbook must contain every annotated row, including unreviewed ones")
    finally:
        wb.close()
    summary = {"record_count": len(annotations), "reviewed_count": len(imported),
               "policy_training_candidates": sum(row["eligible_for_policy_training"] for row in imported),
               "rule_training_candidates": sum(row["eligible_for_rule_training"] for row in imported),
               "warning": "Human review is not calibrated confidence. Pilot families remain train-only; freeze group splits before using new reviews to tune rules/models."}
    write_jsonl(output, imported)
    write_json(output.with_suffix(".summary.json"), summary)
    return summary
