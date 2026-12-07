from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from openpyxl import load_workbook

from .common import GT_LABELS, sha256, write_csv, write_json, write_jsonl
from .context_matching import ContextPolicyMatcher
from .exports import add_table, export_html, export_review
from .pipeline import validate_artifacts


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def validate_reference(reference, annotations, policies):
    policy_ids = {p["policy_id"] for p in policies}
    result = {}
    valid_judgments = {"supported", "conditional", "policy_gap", "external_context", "insufficient", "scope_gap"}
    for group in reference["groups"]:
        if group["judgment"] not in valid_judgments or not group["note"]:
            raise ValueError("Invalid assistant reference judgment/note")
        if any(pid not in policy_ids for pid in group["policies"]):
            raise ValueError(f"Unknown reference policy in {group['id']}")
        for row in group["rows"]:
            record_id = f"R2026-{row:06d}"
            if record_id in result:
                raise ValueError(f"Duplicate assistant reference: {record_id}")
            result[record_id] = group
    if set(result) != {a["record_id"] for a in annotations}:
        raise ValueError("Assistant reference must cover exactly the original pilot")
    if reference["reviewer_type"] != "ai_assistant" or reference["expert_verified"]:
        raise ValueError("AI review must not be represented as expert verification")
    return result


def compare_annotations(previous, updated, references):
    old, new = {a["record_id"]: a for a in previous}, {a["record_id"]: a for a in updated}
    if set(old) != set(new):
        raise ValueError("Comparison requires identical pilot IDs")
    rows = []
    for rid, a in old.items():
        b, ref = new[rid], references[rid]
        if a["decision_gt"] != b["decision_gt"] or a["metadata"] != b["metadata"]:
            raise ValueError("Pilot metadata or committee GT changed")
        related = set(ref["policies"])
        assessable = bool(related) and ref["judgment"] not in ("insufficient", "scope_gap")
        get_top = lambda item: item["unconstrained_audit_candidates"][0]["policy_id"] if item["unconstrained_audit_candidates"] else None
        rows.append({
            "record_id": rid, "decision_gt": a["decision_gt"], "title": a["metadata"]["title"],
            "ai_reference_judgment": ref["judgment"], "ai_related_policy_ids": ref["policies"],
            "v1_status": a["evidence_status"], "v2_status": b["evidence_status"],
            "v1_proposed_policy_ids": a["proposed_policy_ids"], "v2_proposed_policy_ids": b["proposed_policy_ids"],
            "v1_context_top_policy": get_top(a), "v2_context_top_policy": get_top(b),
            "reference_assessable": assessable,
            "v1_context_top_agrees": get_top(a) in related if assessable else None,
            "v2_context_top_agrees": get_top(b) in related if assessable else None,
            "v1_proposal_outside_related_policies": bool(a["proposed_policy_ids"]) and assessable and not set(a["proposed_policy_ids"]).issubset(related),
            "v2_proposal_outside_related_policies": bool(b["proposed_policy_ids"]) and assessable and not set(b["proposed_policy_ids"]).issubset(related),
            "v1_proposal_without_supported_review": bool(a["proposed_policy_ids"]) and ref["judgment"] != "supported",
            "v2_proposal_without_supported_review": bool(b["proposed_policy_ids"]) and ref["judgment"] != "supported",
            "review_note": ref["note"],
        })
    denominator = sum(row["reference_assessable"] for row in rows)
    summary = {
        "same_pilot": True, "record_count": len(rows), "committee_gt_unchanged": True,
        "review_type": "AI-assisted development review; not independent expert labels",
        "comparison_scope": "Same pilot used to author the semantic rules. Agreement is a development diagnostic, NOT held-out accuracy, F1, or calibrated confidence.",
        "ai_reference_judgments": dict(Counter(ref["judgment"] for ref in references.values())),
        "v1_status_counts": dict(Counter(a["evidence_status"] for a in previous)),
        "v2_status_counts": dict(Counter(a["evidence_status"] for a in updated)),
        "context_reference_assessable_count": denominator,
    }
    for prefix in ("v1", "v2"):
        hits = sum(row[f"{prefix}_context_top_agrees"] is True for row in rows)
        summary[prefix] = {
            "context_top_reference_agreement_count": hits,
            "context_top_reference_agreement_rate": hits / denominator if denominator else None,
            "proposals_outside_related_policies": sum(row[f"{prefix}_proposal_outside_related_policies"] for row in rows),
            "proposals_without_supported_review": sum(row[f"{prefix}_proposal_without_supported_review"] for row in rows),
        }
    summary["proposal_withdrawals"] = sum(bool(row["v1_proposed_policy_ids"]) and not row["v2_proposed_policy_ids"] for row in rows)
    summary["new_proposals"] = sum(not row["v1_proposed_policy_ids"] and bool(row["v2_proposed_policy_ids"]) for row in rows)
    summary["unchanged_human_review_count"] = 0
    return rows, summary


def assistant_review_records(records, references, policies, source_run, reference_hash):
    by_id = {p["policy_id"]: p for p in policies}
    result = []
    for record in records:
        ref = references[record["record_id"]]
        supplements = []
        for name, column in (("department", "I"), ("specialist", "K")):
            reason = record["human_reviews"][name]["reason"]
            if any(token in reason for token in ("단위과제", "KORUS", "감사", "1년 연장", "인사 관련", "재계약")):
                supplements.append({"source_type": "historical_human_opinion", "stage": name,
                                    "column": column, "row": record["source"]["row"],
                                    "raw_quote": record["raw_cells"].get(column),
                                    "stage_decision": record["human_reviews"][name]["decision"],
                                    "used_by_v2_matcher": False,
                                    "observable_in_six_metadata_fields": False})
        result.append({
            "record_id": record["record_id"], "decision_gt": record["decision_gt"],
            "reviewer_type": "ai_assistant", "expert_verified": False,
            "review_group": ref["id"], "review_judgment": ref["judgment"], "review_note": ref["note"],
            "related_policy_ids": ref["policies"],
            "policy_evidence": [{"policy_id": pid, "task_name": by_id[pid]["task_name"],
                                 "retention_quote": by_id[pid]["original_cells"]["3"],
                                 "description_quote": by_id[pid]["original_cells"]["4"],
                                 "examples_quote": by_id[pid]["original_cells"].get("5", ""),
                                 "source": by_id[pid]["source"]} for pid in ref["policies"]],
            "supplemental_historical_evidence": supplements,
            "decision_probability": None, "future_split_restriction": "train_only",
            "source_run": str(source_run), "reference_sha256": reference_hash,
        })
    return result


def refine_pilot(root: Path, base_run: Path, output: Path):
    root, base_run, output = root.resolve(), base_run.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists; choose a new directory: {output}")
    if output.is_relative_to(base_run) or output.is_relative_to(root / "data"):
        raise ValueError("Refinement output must be outside original data and base run")
    base_hashes = {p.name: sha256(p) for p in base_run.iterdir() if p.is_file()}
    base_manifest = json.loads((base_run / "manifest.json").read_text(encoding="utf-8"))
    for filename, expected in base_manifest["outputs_sha256"].items():
        if sha256(base_run / filename) != expected:
            raise ValueError(f"Base artifact changed: {filename}. Preserve reviewer edits in a separate file.")
    for filename, expected in base_manifest["inputs"].items():
        if sha256(root / "data" / filename) != expected:
            raise ValueError(f"Original source changed: {filename}")
    records = read_jsonl(base_run / "records.jsonl")
    policies = read_jsonl(base_run / "policy_catalog.jsonl")
    previous = read_jsonl(base_run / "pilot_annotations.jsonl")
    pilot_manifest = json.loads((base_run / "pilot_manifest.json").read_text(encoding="utf-8"))
    ids = set(pilot_manifest["selected_record_ids"])
    selected = [r for r in records if r["record_id"] in ids]
    reference_path = root / "reviews/pilot_v1_assistant_reference.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    references = validate_reference(reference, previous, policies)
    rules_path = root / "config/semantic_rules_v2.json"
    semantic_rules = json.loads(rules_path.read_text(encoding="utf-8"))
    config = dict(base_manifest["config"], use_human_reasons=False)
    matcher = ContextPolicyMatcher(policies, config, {"rules": []}, semantic_rules)
    annotations = [matcher.annotate(r) for r in selected]
    integrity = validate_artifacts(records, policies, annotations, pilot_manifest, config)
    comparisons, comparison_summary = compare_annotations(previous, annotations, references)
    reviews = assistant_review_records(selected, references, policies, base_run, sha256(reference_path))
    annotation_summary = {
        "count": len(annotations), "status_counts": dict(Counter(a["evidence_status"] for a in annotations)),
        "status_by_gt": {label: dict(Counter(a["evidence_status"] for a in annotations if a["decision_gt"] == label)) for label in GT_LABELS},
        "assistant_reviewed_count": len(reviews), "human_reviewed_count": 0, "model_trained": False,
        "confidence_calibrated": False, "semantic_rule_count": len(semantic_rules["rules"]),
        "notes": "Same development pilot, AI review only. All expert annotation statuses remain unreviewed. No held-out evaluation."
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capstone-refine-", dir=output.parent) as temp:
        stage = Path(temp)
        fixed = ("records.jsonl", "records.csv", "model_inputs.jsonl", "record_audit.json", "policy_catalog.jsonl",
                 "policy_catalog.csv", "policy_context.json", "policy_audit.json", "baselines.json", "baselines.csv",
                 "pilot_manifest.json", "model_output.schema.json")
        for filename in fixed:
            shutil.copyfile(base_run / filename, stage / filename)
        write_json(stage / "data_dictionary.json", {
            **json.loads((base_run / "data_dictionary.json").read_text()),
            "semantic_rule_ids": "Versioned metadata-only domain restrictions, authored on this pilot; weak supervision, not expert labels.",
            "assistant_reviews": "AI-authored reference judgments. No expert approval or decision probability is implied.",
            "supplemental_historical_evidence": "Exact I/K quotes for inspection only. Not used by v2 matcher or inference features.",
            "context_agreement": "Development diagnostic on the same data used to author rules; not independent accuracy.",
        })
        write_jsonl(stage / "pilot_annotations.jsonl", annotations)
        write_jsonl(stage / "assistant_reviews.jsonl", reviews)
        write_json(stage / "assistant_reference.json", reference)
        write_json(stage / "semantic_rules.json", semantic_rules)
        write_json(stage / "pilot_summary.json", annotation_summary)
        write_json(stage / "comparison.json", comparison_summary)
        write_csv(stage / "comparison.csv", comparisons)
        write_json(stage / "validation.json", {**integrity, "same_pilot_as_v1": True, "expert_approval_not_implied": True})
        baseline = json.loads((base_run / "baselines.json").read_text())
        export_review(stage / "pilot_review.xlsx", records, annotations, policies, baseline)
        workbook = load_workbook(stage / "pilot_review.xlsx")
        add_table(workbook, "AI검수_전문가미확정", [{
            "record_id": r["record_id"], "심의회정답": r["decision_gt"], "검수주체": "AI 보조 검수 / 전문가 미확정",
            "검토판정": r["review_judgment"], "관련정책ID": ";".join(r["related_policy_ids"]),
            "검토메모": r["review_note"], "정책원문": "\n\n".join(e["policy_id"] + " " + e["retention_quote"] + "\n" + e["description_quote"] for e in r["policy_evidence"]),
            "선택참고_기존사유": "\n".join(f"{e['column']}{e['row']}: {e['raw_quote']}" for e in r["supplemental_historical_evidence"]),
            "신뢰도": "확률 미보정 / 전문가 확인 필요", "추후분할": "train 전용",
        } for r in reviews])
        add_table(workbook, "V1_V2_개발비교", [{
            "record_id": row["record_id"], "제목": row["title"], "AI검토": row["ai_reference_judgment"],
            "V1상태": row["v1_status"], "V2상태": row["v2_status"],
            "V1제안정책ID": ";".join(row["v1_proposed_policy_ids"]), "V2제안정책ID": ";".join(row["v2_proposed_policy_ids"]),
            "검토메모": row["review_note"],
        } for row in comparisons])
        add_table(workbook, "업무규칙", [{"규칙ID": rule["id"], "제목패턴": rule["title_regex"],
                                       "부서패턴": rule.get("department_regex", ""), "정책ID": ";".join(rule["policy_ids"]),
                                       "적용구분": rule["applicability"], "조건설명": rule["condition"]} for rule in semantic_rules["rules"]])
        workbook["읽어주세요"].append(["V2 AI 검수", "AI검수 시트는 개발용 보조 검토입니다. 파일럿검수의 사람 승인 열은 미검수로 유지합니다. 동일 표본에서 규칙을 만들었으므로 개선 수치를 test 성능으로 해석하지 않습니다."])
        workbook["읽어주세요"].append(["V2 후보 진단", "전체정책진단은 업무 유형으로 제한한 정책 중 Decision 제약 전 후보입니다. 원래 어휘 검색 결과는 JSONL의 raw_lexical_audit_candidates에 보존합니다."])
        workbook.save(stage / "pilot_review.xlsx")
        workbook.close()
        export_html(stage / "overview.html", annotations, json.loads((base_run / "record_audit.json").read_text()),
                    json.loads((base_run / "policy_audit.json").read_text()), baseline, pilot_manifest)
        overview = (stage / "overview.html").read_text(encoding="utf-8")
        overview = overview.replace("<h1>", "<p class='note'>V2: 동일 200건을 AI가 정책 원문과 대조했습니다. 전문가 검수는 아직이며, 규칙 개발에 사용한 표본이라 비교 결과는 test 성능이 아닙니다. <a href='comparison.csv'>전후 비교</a> · <a href='assistant_reviews.jsonl'>AI 검토 원자료</a></p><h1>", 1)
        (stage / "overview.html").write_text(overview, encoding="utf-8")
        # This is a new run; neither old artifacts nor checked review files are overwritten.
        if base_hashes != {p.name: sha256(p) for p in base_run.iterdir() if p.is_file()}:
            raise RuntimeError("Base run changed during refinement")
        manifest = {
            "pipeline_version": "0.2-refinement", "created_at_seoul": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
            "inputs": base_manifest["inputs"], "config": config,
            "base_run": str(base_run), "base_manifest_sha256": sha256(base_run / "manifest.json"),
            "assistant_reference_sha256": sha256(reference_path), "semantic_rules_sha256": sha256(rules_path),
            "code_sha256": {str(p.relative_to(root)): sha256(p) for p in sorted((root / "capstone").glob("*.py"))},
            "outputs_sha256": {p.name: sha256(p) for p in sorted(stage.iterdir()) if p.is_file()},
            "scope": "AI-assisted 200-record pilot review and context-rule refinement; no human approvals or held-out claims.",
            "not_done": ["Expert verification", "Full-corpus labeling", "Final split", "Model training", "Confidence calibration"],
        }
        write_json(stage / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError(f"Output appeared during refinement: {output}")
        stage.rename(output)
    return {"output": str(output), "reviewed_by_ai": len(reviews), "semantic_rules": len(semantic_rules["rules"]),
            "v2_status_counts": annotation_summary["status_counts"], "development_comparison": comparison_summary}
