from __future__ import annotations

import json
import platform
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import openpyxl

from . import __version__
from .common import GT_LABELS, INPUT_FIELDS, sha256, write_csv, write_json, write_jsonl
from .exports import export_html, export_review
from .matching import PolicyMatcher
from .metrics import baselines
from .pilot import select_pilot
from .policies import read_policies
from .records import read_records


def validate_artifacts(records: list[dict], policies: list[dict], annotations: list[dict], pilot: dict, config: dict) -> dict:
    record_map = {r["record_id"]: r for r in records}
    policy_map = {p["policy_id"]: p for p in policies}
    if len(record_map) != len(records) or len(policy_map) != len(policies):
        raise ValueError("Duplicate IDs")
    if len(annotations) != sum(config["quotas"].values()):
        raise ValueError("Pilot quotas not reached; adjust group constraints explicitly")
    for annotation in annotations:
        source = record_map[annotation["record_id"]]
        if annotation["decision_gt"] != source["decision_gt"] or annotation["metadata"] != source["metadata"]:
            raise ValueError("Annotation changed original GT or metadata")
        if annotation["confidence"]["decision_probability"] is not None or annotation["confidence"]["calibrated"]:
            raise ValueError("A lexical matcher cannot claim calibrated confidence")
        if annotation["proposed_policy_ids"] and annotation["decision_from_proposed_evidence"] != source["decision_gt"]:
            raise ValueError("Proposed application rule disagrees with fixed GT")
        for candidate in annotation["candidates"] + annotation["unconstrained_audit_candidates"]:
            policy = policy_map[candidate["policy_id"]]
            if candidate["description_quote"] != policy["original_cells"]["4"] or candidate["retention_quote"] != policy["original_cells"]["3"]:
                raise ValueError("Policy quote was altered")
    reserved = set(pilot["future_train_only_family_ids"])
    if any(record_map[a["record_id"]]["family_group_id"] not in reserved for a in annotations):
        raise ValueError("Pilot family not reserved for future training")
    return {"passed": True, "record_ids_unique": True, "policy_ids_unique": True, "committee_gt_unchanged": True,
            "quotes_exactly_match_extracted_cells": True, "no_claimed_model_probabilities": True,
            "pilot_quotas_met": True, "pilot_families_reserved": True,
            "scope": "Structural/data integrity validation only. Does NOT validate semantic policy applicability."}


def build(root: Path, output: Path, use_human_reasons: bool = False) -> dict:
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new --out directory; review edits are never overwritten.")
    data = root / "data"
    if output.is_relative_to(data):
        raise ValueError("Outputs must not be written inside the source data directory")
    excel = data / "2026.xlsx"
    policy_file = data / "대학 공통업무 보존기간 준칙(2024년).hwpx"
    config = json.loads((root / "config/pilot.json").read_text(encoding="utf-8"))
    aliases = json.loads((root / "config/retrieval_aliases.json").read_text(encoding="utf-8"))
    config["use_human_reasons"] = use_human_reasons
    if set(config["quotas"]) != set(GT_LABELS) or any(value <= 0 for value in config["quotas"].values()):
        raise ValueError("Positive pilot quotas required for each GT class")
    input_hashes = {path.name: sha256(path) for path in (excel, policy_file)}
    records, record_audit = read_records(excel, config["evaluation_year"])
    policies, context, policy_audit = read_policies(policy_file)
    baseline = baselines(records)
    selected, pilot_manifest = select_pilot(records, config)
    matcher = PolicyMatcher(policies, config, aliases)
    annotations = [matcher.annotate(record) for record in selected]
    integrity = validate_artifacts(records, policies, annotations, pilot_manifest, config)
    annotation_summary = {
        "count": len(annotations), "status_counts": dict(Counter(a["evidence_status"] for a in annotations)),
        "status_by_gt": {label: dict(Counter(a["evidence_status"] for a in annotations if a["decision_gt"] == label)) for label in GT_LABELS},
        "flags": dict(Counter(flag for a in annotations for flag in a["flags"])),
        "candidate_reduction_by_gt": {label: {
            "mean_before": len(policies),
            "mean_after": sum(a["candidate_count_after"] for a in annotations if a["decision_gt"] == label) / sum(a["decision_gt"] == label for a in annotations)
        } for label in GT_LABELS},
        "human_reviewed_count": 0, "model_trained": False, "confidence_calibrated": False,
        "notes": "These are heuristic annotation statuses, not measured policy-label accuracy or model performance."
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capstone-build-", dir=output.parent) as temporary:
        stage = Path(temporary)
        write_jsonl(stage / "records.jsonl", records)
        write_jsonl(stage / "model_inputs.jsonl", [{"record_id": r["record_id"], "metadata": r["metadata"]} for r in records])
        write_csv(stage / "records.csv", [{"record_id": r["record_id"], "excel_row": r["source"]["row"], **r["metadata"],
                                            "decision_gt": r["decision_gt"], "department_decision": r["human_reviews"]["department"]["decision"],
                                            "specialist_decision": r["human_reviews"]["specialist"]["decision"], "family_group_id": r["family_group_id"],
                                            "exact_group_id": r["exact_group_id"], "quality_flags": r["quality_flags"]} for r in records])
        write_jsonl(stage / "policy_catalog.jsonl", policies)
        write_csv(stage / "policy_catalog.csv", [{"policy_id": p["policy_id"], "scope": p["scope"], "ordinal": p["ordinal"],
                                                   "function": p["function"], "task_name": p["task_name"], "retention": p["retention"]["label"],
                                                   "description": p["description"], "record_examples": p["record_examples"], "notes": p["notes"],
                                                   "source": p["source"], "quality_flags": p["quality_flags"]} for p in policies])
        write_json(stage / "record_audit.json", record_audit)
        write_json(stage / "policy_context.json", context)
        write_json(stage / "policy_audit.json", policy_audit)
        write_json(stage / "baselines.json", baseline)
        write_csv(stage / "baselines.csv", [{"comparison": key, **{name: value[name] for name in ("n", "accuracy", "macro_f1", "dangerous_disposal_count", "true_non_disposal_count", "dangerous_disposal_rate", "disposal_precision")}} for key, value in baseline["results"].items()])
        write_jsonl(stage / "pilot_annotations.jsonl", annotations)
        write_json(stage / "pilot_manifest.json", pilot_manifest)
        write_json(stage / "pilot_summary.json", annotation_summary)
        write_json(stage / "validation.json", integrity)
        write_json(stage / "retrieval_aliases.json", aliases)
        write_json(stage / "data_dictionary.json", {
            "model_input_fields": list(INPUT_FIELDS), "decision_gt": "Normalized original committee L-column; never changed by matching.",
            "date_units": "Year integers, not ISO calendar dates. evaluation_year is experiment context.",
            "records_jsonl": "Includes raw columns, GT and human reviews for audit; NEVER feed the entire row to the inference model.",
            "model_inputs_jsonl": "record_id is an identifier only; metadata is the six-field feature allowlist.",
            "policy_id": "U2024-{ORG|DEPT}-{ordinal}; ordinal is a table row identifier, not a legal article.",
            "proposed_policy_ids": "Only populated for candidate_supported. Still unreviewed; not verified policy GT.",
            "candidate_score": "TF-IDF lexical cosine in [0,1]. Not P(correct), not P(disposal), not a calibrated confidence.",
            "annotation_status": "All generated pilot annotations start unreviewed.",
            "decision_from_proposed_evidence": "Historical annotation-rule reconstruction; not a trained model prediction.",
            "family_group_id": "Date/volume-normalized title plus original department. Candidate grouping for leakage prevention; audit before splitting.",
            "confidence": "Final-model probability remains null until calibration on validation data; schema is supplied separately.",
        })
        shutil.copyfile(root / "schemas/model_output.schema.json", stage / "model_output.schema.json")
        export_review(stage / "pilot_review.xlsx", records, annotations, policies, baseline)
        export_html(stage / "overview.html", annotations, record_audit, policy_audit, baseline, pilot_manifest)
        if input_hashes != {path.name: sha256(path) for path in (excel, policy_file)}:
            raise RuntimeError("Source files changed during build")
        code_paths = sorted((root / "capstone").glob("*.py")) + sorted((root / "config").glob("*.json")) + sorted((root / "schemas").glob("*.json")) + [root / "requirements.txt"]
        manifest = {
            "pipeline_version": __version__, "created_at_seoul": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
            "python_version": platform.python_version(), "openpyxl_version": openpyxl.__version__,
            "inputs": input_hashes, "config": config, "code_sha256": {str(p.relative_to(root)): sha256(p) for p in code_paths},
            "outputs_sha256": {p.name: sha256(p) for p in sorted(stage.iterdir()) if p.is_file()},
            "scope": "Initial implementation only: preparation, descriptive human baselines, 200-row heuristic annotation pilot, review exports.",
            "not_done": ["Full-corpus pseudo-labeling", "Final train/val/test split", "Model training", "Confidence calibration", "Held-out evaluation"],
        }
        write_json(stage / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError(f"Output appeared during build: {output}")
        stage.rename(output)
    return {"output": str(output), "records": len(records), "policies": len(policies), "pilot": len(annotations),
            "statuses": annotation_summary["status_counts"], "validation": integrity["passed"]}
