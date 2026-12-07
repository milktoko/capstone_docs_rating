from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .common import GT_LABELS, INPUT_FIELDS, compact, sha256, write_csv, write_json, write_jsonl
from .context_matching import ContextPolicyMatcher
from .exports import export_review
from .matching import derive_decision
from .metrics import baselines
from .refinement import read_jsonl


def verify_snapshot(path):
    manifest = json.loads((path / "manifest.json").read_text())
    for name, expected in manifest["outputs_sha256"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Frozen artifact changed: {path / name}")
    return manifest


def validate_rule_citations(rules, policies, split_run):
    if rules["development_split_manifest_sha256"] != sha256(split_run / "manifest.json"):
        raise ValueError("Rules were not authored against this frozen split")
    by_id = {p["policy_id"]: p for p in policies}
    ids = [r["id"] for r in rules["rules"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate semantic rule IDs")
    for r in rules["rules"]:
        if set(r) & {"record_id", "decision_gt", "rows", "human_reviews"}:
            raise ValueError("GT/record-specific semantic rules forbidden")
        if [e["policy_id"] for e in r["policy_citations"]] != r["policy_ids"]:
            raise ValueError("Rule citations must cover every policy")
        for e in r["policy_citations"]:
            p = by_id[e["policy_id"]]
            if (e["description_quote"] != p["original_cells"]["4"] or e["retention_quote"] != p["original_cells"]["3"]
                    or e["source"] != p["source"]):
                raise ValueError("Rule citation differs from source policy")


def historical_context(record):
    """Exact source opinions, never promoted to policy authority or input features."""
    result = []
    for stage, column in (("department", "I"), ("specialist", "K")):
        reason = record["human_reviews"][stage]["reason"]
        kinds = []
        if "감사" in reason:
            kinds.append("audit_need")
        if "행정업무 참고" in reason or re.search(r"\d+년\s*연장", reason):
            kinds.append("administrative_extension")
        if "단위과제" in reason or "KORUS" in reason:
            kinds.append("unprovided_institutional_schedule_reference")
        if any(word in reason for word in ("재계약", "임용관련", "학생상벌", "진료기록", "논문심사", "학사관리 관련", "시험관련", "졸업관리")):
            kinds.append("record_specific_historical_explanation")
        if not kinds:
            continue
        result.append({"source_type": "historical_opinion_not_policy", "stage": stage,
            "raw_quote": record["raw_cells"][column], "source": {**record["source"], "column": column},
            "stage_decision": record["human_reviews"][stage]["decision"], "context_kinds": kinds,
            "agrees_with_fixed_decision": record["human_reviews"][stage]["decision"] == record["decision_gt"],
            "is_policy_authority": False, "used_for_policy_matching": False,
            "observable_in_model_inputs": False,
            "limitation": "Existing opinion only; does not prove that the committee adopted it or that the cited institutional rule exists in the supplied policy."})
    return result


def revise_record(record, previous, split, matcher):
    a = matcher.annotate(record)
    a["labeling_method"] = "decision_conditioned_context_rules_with_policy_citations"
    a["split"] = split
    a["review_provenance"] = {
        "method": "automatic_application_of_policy_and_train_reviewed_rules",
        "per_record_expert_review": False, "per_record_ai_manual_review": False,
        "prior_review_provenance": previous.get("review_provenance"),
        "rule_development_scope": "train_only", "heldout_usage": "diagnostic_pseudo_label_only" if split != "train" else None}
    a["future_split_restriction"] = "train_only" if split == "train" else "evaluation_only"
    context_rules = matcher.identify_context(record["metadata"])
    a["matching_anchors"] = [{"rule_id": r["id"], "title_match": re.search(r["title_regex"], compact(record["metadata"]["title"])).group(),
                             "rule_review_level": r["review_level"], "condition": r["condition"]} for r in context_rules]
    a["historical_context"] = historical_context(record)
    old_ids, new_ids = set(previous["proposed_policy_ids"]), set(a["proposed_policy_ids"])
    action = ("retained" if old_ids == new_ids else "revised") if old_ids and new_ids else "withdrawn" if old_ids else "new_candidate" if new_ids else "still_unresolved"
    a["previous_candidate_audit"] = {"previous_status": previous["evidence_status"], "previous_policy_ids": previous["proposed_policy_ids"],
                                    "action": action, "is_semantic_expert_validation": False}
    a["eligible_for_weak_policy_training"] = split == "train" and bool(new_ids)
    a["eligible_for_independent_policy_evaluation"] = False
    a["policy_target_semantics"] = "alternative_compatible_candidates_not_all_verified_applicable"
    return a


def evidence_pair(a, policies):
    evidence = [{"policy_id": pid, "task_name": policies[pid]["task_name"], "retention": policies[pid]["retention"],
                 "description_quote": policies[pid]["original_cells"]["4"], "retention_quote": policies[pid]["original_cells"]["3"],
                 "source": policies[pid]["source"], "compatible_policy_target": pid in a["proposed_policy_ids"]} for pid in a["semantic_policy_ids"]]
    pair_kind = ("policy_rule_candidate" if a["proposed_policy_ids"] else "related_policy_unresolved" if evidence
                 else "historical_opinion_only" if a["historical_context"] else "no_grounded_evidence")
    return {"record_id": a["record_id"], "split": a["split"], "metadata": a["metadata"], "decision_gt": a["decision_gt"],
            "pair_kind": pair_kind, "evidence_status": a["evidence_status"], "policy_evidence": evidence,
            "policy_target_ids": a["proposed_policy_ids"], "rule_target": a["decision_rule_id"],
            "policy_target_present": bool(a["proposed_policy_ids"]), "unverified_conditions": a["applicability_conditions"],
            "historical_context": a["historical_context"], "rationale": a["rationale"],
            "expert_verified": False, "confidence": a["confidence"], "review_required": True,
            "eligible_for_training": a["eligible_for_weak_policy_training"], "eligible_for_independent_policy_evaluation": False}


def validate_revision(records, previous, annotations, pairs, assignments, policies, config):
    records = {r["record_id"]: r for r in records}
    by_id = {p["policy_id"]: p for p in policies}
    if len(annotations) != len(records) or len({a["record_id"] for a in annotations}) != len(records):
        raise ValueError("Incomplete or duplicate revision rows")
    if {a["record_id"] for a in annotations} != set(records) or {p["record_id"] for p in pairs} != set(records) or len(pairs) != len(records):
        raise ValueError("Revision must preserve every source row")
    for a, pair in zip(annotations, pairs):
        r = records[a["record_id"]]
        if a["metadata"] != r["metadata"] or a["decision_gt"] != r["decision_gt"] or a["split"] != assignments[r["record_id"]]:
            raise ValueError("Metadata, fixed GT or frozen split changed")
        if set(a["metadata"]) != set(INPUT_FIELDS) or a["used_human_reasons"]:
            raise ValueError("Feature or historical-opinion leakage")
        if a["annotation_status"] != "unreviewed" or a["confidence"]["calibrated"] or a["confidence"]["decision_probability"] is not None:
            raise ValueError("Fabricated review/probability")
        if a["eligible_for_weak_policy_training"] != (a["split"] == "train" and bool(a["proposed_policy_ids"])) or a["eligible_for_independent_policy_evaluation"]:
            raise ValueError("Evaluation/training label leakage")
        if bool(a["proposed_policy_ids"]) != (a["evidence_status"] == "candidate_supported"):
            raise ValueError("Unresolved evidence cannot become a policy target")
        for pid in a["proposed_policy_ids"]:
            if pid not in a["semantic_policy_ids"] or derive_decision(a["metadata"], by_id[pid], a["decision_rule_id"], config["evaluation_year"]) != a["decision_gt"]:
                raise ValueError("Policy/rule incompatible with fixed GT")
        for item in a["historical_context"]:
            if item["raw_quote"] != r["raw_cells"][item["source"]["column"]] or item["is_policy_authority"] or item["used_for_policy_matching"]:
                raise ValueError("Historical opinion misrepresented")
        if a["previous_candidate_audit"]["previous_policy_ids"] != previous[a["record_id"]]["proposed_policy_ids"]:
            raise ValueError("Original candidate audit changed")
        if pair != evidence_pair(a, by_id):
            raise ValueError("Evidence pairs differ from annotations/source quotations")
    return {"passed": True, "all_rows_preserved": True, "committee_gt_unchanged": True, "split_unchanged": True,
            "policy_and_history_quotes_exact": True, "human_opinions_not_matcher_inputs": True,
            "expert_verified_count": 0, "independent_evaluation_labels_created": 0,
            "scope": "Structural provenance and rule compatibility only; not evidence accuracy."}


def revise_evidence(root: Path, corpus_run: Path, split_run: Path, rules_path: Path, output: Path):
    root, corpus_run, split_run, output = root.resolve(), corpus_run.resolve(), split_run.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    if any(output.is_relative_to(p) for p in (root / "data", corpus_run, split_run)):
        raise ValueError("Use a new output directory outside frozen inputs")
    corpus_manifest, split_manifest = verify_snapshot(corpus_run), verify_snapshot(split_run)
    if split_manifest["base_manifest_sha256"] != sha256(corpus_run / "manifest.json"):
        raise ValueError("Split does not belong to the requested corpus")
    for name, expected in corpus_manifest["inputs"].items():
        if sha256(root / "data" / name) != expected:
            raise ValueError("Original source changed")
    rules = json.loads(rules_path.read_text())
    rules_hash = sha256(rules_path)
    policies = read_jsonl(corpus_run / "policy_catalog.jsonl")
    validate_rule_citations(rules, policies, split_run)
    records = read_jsonl(corpus_run / "records.jsonl")
    previous = {a["record_id"]: a for a in read_jsonl(corpus_run / "full_annotations.jsonl")}
    assignments = {r["record_id"]: r["split"] for r in read_jsonl(split_run / "assignments.jsonl")}
    config = dict(corpus_manifest["config"], use_human_reasons=False)
    matcher = ContextPolicyMatcher(policies, config, {"rules": []}, rules)
    annotations = [revise_record(r, previous[r["record_id"]], assignments[r["record_id"]], matcher) for r in records]
    policy_map = {p["policy_id"]: p for p in policies}
    pairs = [evidence_pair(a, policy_map) for a in annotations]
    validation = validate_revision(records, previous, annotations, pairs, assignments, policies, config)
    changes = [{"record_id": a["record_id"], "split": a["split"], "decision_gt": a["decision_gt"],
                **a["previous_candidate_audit"], "new_status": a["evidence_status"], "new_policy_ids": a["proposed_policy_ids"],
                "matching_rule_ids": a["semantic_rule_ids"], "conditions": a["applicability_conditions"]} for a in annotations]
    coverage = [{"split": split, "decision_gt": label, "total": len(items),
                 "policy_candidates": sum(bool(a["proposed_policy_ids"]) for a in items),
                 "related_policy": sum(bool(a["semantic_policy_ids"]) for a in items),
                 "specific_historical_context": sum(bool(a["historical_context"]) for a in items),
                 "statuses": dict(Counter(a["evidence_status"] for a in items))}
                for split in ("all", "train", "validation", "test") for label in GT_LABELS
                for items in [[a for a in annotations if a["decision_gt"] == label and (split == "all" or a["split"] == split)]]]
    summary = {"record_count": len(annotations), "status_counts": dict(Counter(a["evidence_status"] for a in annotations)),
               "pair_kinds": dict(Counter(p["pair_kind"] for p in pairs)), "coverage_by_split_gt": coverage,
               "old_candidate_count": sum(bool(a["proposed_policy_ids"]) for a in previous.values()),
               "new_candidate_count": sum(bool(a["proposed_policy_ids"]) for a in annotations),
               "candidate_audit_actions": dict(Counter(row["action"] for row in changes)),
               "rule_count": len(rules["rules"]), "authored_rule_count": sum(not r["id"].startswith("catalog_literal_") for r in rules["rules"]),
               "historical_context_available": sum(bool(a["historical_context"]) for a in annotations),
               "historical_context_aligned_with_gt": sum(any(e["agrees_with_fixed_decision"] for e in a["historical_context"]) for a in annotations),
               "expert_verified_count": 0, "independent_policy_evaluation_labels": 0,
               "all_records_individually_reviewed_by_ai": False, "model_trained": False,
               "interpretation": "Train-pattern/policy-text rule review followed by automatic application to all rows. Held-out diagnostics are not independent GT or model accuracy. Historical opinions are not policy authority."}
    needs = []
    for a in annotations:
        if a["proposed_policy_ids"]:
            continue
        request = {"scope_gap": "별도 학교 준칙 원문·적용 범위", "policy_conflict": "기관별 보존기간표·조정 근거 또는 실제 업무 구성",
                   "needs_external_context": "보류 사유·동일기간 재책정 절차의 원자료", "ambiguous": "원본/사본·업무 범위·편철 구성·신분 등 적용 조건",
                   "insufficient_evidence": "철 내 문서목록·업무 설명 또는 추가 정책"}[a["evidence_status"]]
        needs.append({"record_id": a["record_id"], "split": a["split"], "decision_gt": a["decision_gt"],
                      "title": a["metadata"]["title"], "evidence_status": a["evidence_status"],
                      "policy_ids": a["semantic_policy_ids"], "required_material": request,
                      "conditions": a["applicability_conditions"], "existing_specific_opinion": bool(a["historical_context"])})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capstone-evidence-", dir=output.parent) as tmp:
        stage = Path(tmp)
        for name in ("policy_catalog.jsonl", "policy_catalog.csv", "policy_context.json", "policy_audit.json", "model_inputs.jsonl"):
            shutil.copyfile(corpus_run / name, stage / name)
        shutil.copyfile(split_run / "assignments.jsonl", stage / "assignments.jsonl")
        shutil.copyfile(rules_path, stage / "semantic_rules.json")
        write_jsonl(stage / "full_annotations.jsonl", annotations)
        write_jsonl(stage / "evidence_pairs.jsonl", pairs)
        write_jsonl(stage / "train_evidence_pairs.jsonl", [p for p in pairs if p["split"] == "train"])
        write_jsonl(stage / "train_targets.jsonl", [{"record_id": p["record_id"], "decision_gt": p["decision_gt"],
                    "policy_target_ids": p["policy_target_ids"], "rule_target": p["rule_target"],
                    "policy_target_present": p["policy_target_present"], "quality": "unverified_weak_label", "split": "train"}
                   for p in pairs if p["split"] == "train"])
        write_csv(stage / "evidence_pairs.csv", [{"record_id": p["record_id"], "split": p["split"],
                  "decision_gt": p["decision_gt"], **p["metadata"], "pair_kind": p["pair_kind"], "evidence_status": p["evidence_status"],
                  "policy_target_ids": p["policy_target_ids"], "related_policy_ids": [e["policy_id"] for e in p["policy_evidence"]],
                  "policy_quotes": "\n".join(e["policy_id"] + ": " + e["retention_quote"] + " / " + e["description_quote"] for e in p["policy_evidence"]),
                  "historical_opinions_not_policy": "\n".join(e["source"]["column"] + str(e["source"]["row"]) + ": " + e["raw_quote"] for e in p["historical_context"]),
                  "rationale": p["rationale"], "expert_verified": False} for p in pairs])
        write_json(stage / "summary.json", summary)
        write_json(stage / "data_dictionary.json", {
            "evidence_pairs.jsonl": "All records with fixed decision GT and cited policy candidates or explicit missing-evidence status; not all pairs are complete/verified.",
            "policy_rule_candidate": "Metadata context and retention rule agree with fixed GT. Unverified weak target, not proof that the committee used this policy.",
            "related_policy_unresolved": "Related policy text exists, but scope, applicability, retention period or external decision context remains unresolved. Not a positive policy target.",
            "historical_opinion_only": "Specific I/K opinion exists without a grounded policy candidate. Not a policy authority or a completed policy/decision pair.",
            "no_grounded_evidence": "Neither a contextual policy candidate nor a specific historical opinion was found. Full row/GT retained.",
            "policy_target_ids": "Alternative compatible weak candidates, not a claim that all listed policies apply jointly.",
            "historical_context": "Exact original I/K quotations. Stage agreement is separately recorded and does not prove committee adoption. Never used by the matcher or inference model.",
            "candidate_audit": "Exhaustive automatic reapplication to all original candidates after policy-text/train-pattern review. Not individual expert verification.",
            "heldout_rows": "Full annotations include GT-conditioned validation/test diagnostics. Never use these as independent policy ground truth or training data.",
            "train_targets.jsonl": "Use only this train-filtered weak target file for subsequent training; unresolved rows retain decision GT and a false policy mask.",
            "confidence": "Uncalibrated lexical match score only; no probability or reliability guarantee.",
        })
        write_json(stage / "validation.json", validation)
        write_csv(stage / "coverage_by_split_gt.csv", coverage)
        write_csv(stage / "candidate_audit.csv", changes)
        write_jsonl(stage / "candidate_audit.jsonl", changes)
        write_csv(stage / "missing_evidence_requests.csv", needs)
        write_jsonl(stage / "missing_evidence_requests.jsonl", needs)
        train = [a for a in annotations if a["split"] == "train"]
        ledger = [{**r, "train_matched_record_ids": [a["record_id"] for a in train if r["id"] in a["semantic_rule_ids"]],
                   "expert_verified": False, "development_split": "train"} for r in rules["rules"]]
        write_jsonl(stage / "rule_review_ledger.jsonl", ledger)
        # Full workbook is an annotation audit, never the independent test packet.
        export_review(stage / "full_evidence_review.xlsx", records, annotations, policies, json.loads((corpus_run / "baselines.json").read_text()),
                      review_sheet="전체후보진단", extra_tables={"이전후보재검토": [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in changes if row["previous_policy_ids"]],
                      "추가자료요청": [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in needs],
                      "검토출처_주의": [{"항목": "검토 수준", "내용": "규칙·정책 원문 및 train 패턴 검토 후 전 행 자동 재적용. 개별 전문가 검수 아님."},
                                      {"항목": "평가 기록", "내용": "validation/test 행은 진단용 약지도 결과다. 이 파일로 독립 검수를 대체하거나 test에 맞춰 규칙을 수정하지 않는다."}]})
        train_records = [r for r in records if assignments[r["record_id"]] == "train"]
        export_review(stage / "train_review.xlsx", train_records, train, policies, baselines(train_records), review_sheet="학습검수")
        write_jsonl(stage / "train_annotations.jsonl", train)
        if sha256(rules_path) != rules_hash:
            raise RuntimeError("Rules changed during full application")
        verify_snapshot(corpus_run)
        verify_snapshot(split_run)
        write_json(stage / "manifest.json", {"pipeline_version": "0.5-evidence-revision", "created_at_seoul": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
            "inputs": corpus_manifest["inputs"], "config": config, "corpus_manifest_sha256": sha256(corpus_run / "manifest.json"),
            "split_manifest_sha256": sha256(split_run / "manifest.json"), "rules_sha256": rules_hash, "rule_version": rules["version"],
            "annotation_file": "train_annotations.jsonl", "review_sheet": "학습검수",
            "rule_development_split": "train", "heldout_use": "Frozen-rule diagnostics only; not expert labels or evaluation targets.",
            "code_sha256": {str(p.relative_to(root)): sha256(p) for p in sorted((root / "capstone").glob("*.py"))},
            "outputs_sha256": {str(p.relative_to(stage)): sha256(p) for p in sorted(stage.rglob("*")) if p.is_file()},
            "not_done": ["Per-record expert verification", "External institutional/school policy acquisition", "Independent held-out evidence adjudication", "Model training", "Probability calibration"]})
        if output.exists():
            raise FileExistsError(f"Output appeared: {output}")
        stage.rename(output)
    return {"output": str(output), **summary}
