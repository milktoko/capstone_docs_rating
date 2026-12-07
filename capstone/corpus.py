from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .common import GT_LABELS, INPUT_FIELDS, sha256, write_csv, write_json, write_jsonl
from .context_matching import ContextPolicyMatcher
from .exports import STATUS_NAMES, export_html, export_review
from .matching import derive_decision
from .refinement import read_jsonl


def validate_corpus(records, policies, annotations, pilot, previous, config):
    record_map = {r["record_id"]: r for r in records}
    policy_map = {p["policy_id"]: p for p in policies}
    ids = [a["record_id"] for a in annotations]
    if len(record_map) != len(records) or len(policy_map) != len(policies):
        raise ValueError("Duplicate source IDs")
    if len(set(ids)) != len(ids) or set(ids) != set(record_map):
        raise ValueError("Full annotations must cover every source record exactly once")
    pilot_ids = set(pilot["selected_record_ids"])
    if pilot_ids != set(previous):
        raise ValueError("Pilot provenance mismatch")
    reserved = set(pilot["future_train_only_family_ids"])
    reserved_ids = {r["record_id"] for r in records if r["family_group_id"] in reserved}
    if reserved_ids != set(pilot["future_train_only_record_ids"]):
        raise ValueError("Pilot family reservation mismatch")
    # The only allowed differences on the development pilot are presentation and
    # explicit provenance fields. Never silently change its labels or rankings.
    for a in annotations:
        r = record_map[a["record_id"]]
        if a["metadata"] != r["metadata"] or a["decision_gt"] != r["decision_gt"]:
            raise ValueError("Original metadata or committee GT changed")
        if set(a["metadata"]) != set(INPUT_FIELDS):
            raise ValueError("Inference metadata allowlist violated")
        if a["annotation_status"] != "unreviewed" or a["used_human_reasons"] or not a["review_required"]:
            raise ValueError("Unexpected review or human-opinion provenance")
        c = a["confidence"]
        if c["decision_probability"] is not None or c["calibrated"] or c["reliability_label"] != "미검증":
            raise ValueError("Uncalibrated labels must not claim probabilities")
        expected_origin = "pilot_ai_reviewed" if a["record_id"] in pilot_ids else "automatic_unreviewed"
        if a["review_provenance"]["origin"] != expected_origin or a["review_provenance"]["expert_verified"]:
            raise ValueError("False review provenance")
        restriction = "train_only" if a["record_id"] in reserved_ids else "unassigned"
        if a["future_split_restriction"] != restriction:
            raise ValueError("Incorrect future split restriction")
        proposed = a["proposed_policy_ids"]
        if bool(proposed) != (a["evidence_status"] == "candidate_supported"):
            raise ValueError("Unresolved annotation cannot supply a policy target")
        if not proposed and (a["decision_rule_id"] is not None or a["decision_from_proposed_evidence"] is not None):
            raise ValueError("Unresolved annotation cannot supply a derived decision")
        for pid in proposed:
            if pid not in a["semantic_policy_ids"] or derive_decision(r["metadata"], policy_map[pid], a["decision_rule_id"], config["evaluation_year"]) != r["decision_gt"]:
                raise ValueError("Proposed policy/rule does not reproduce fixed GT")
        if proposed and a["decision_from_proposed_evidence"] != r["decision_gt"]:
            raise ValueError("Derived decision differs from fixed GT")
        for key in ("candidates", "unconstrained_audit_candidates", "raw_lexical_audit_candidates"):
            for candidate in a[key]:
                p = policy_map[candidate["policy_id"]]
                if (candidate["description_quote"] != p["original_cells"]["4"]
                        or candidate["retention_quote"] != p["original_cells"]["3"] or candidate["source"] != p["source"]):
                    raise ValueError("Policy quote or citation changed")
        if a["record_id"] in previous:
            for key, value in previous[a["record_id"]].items():
                if key != "rationale" and a[key] != value:
                    raise ValueError(f"Frozen pilot behavior changed: {a['record_id']}: {key}")
    return {"passed": True, "record_count": len(records), "complete_unique_coverage": True,
            "committee_gt_and_metadata_unchanged": True, "quotes_and_citations_exact": True,
            "frozen_pilot_behavior_unchanged": True, "pilot_family_reservations_unchanged": True,
            "unresolved_targets_masked": True, "expert_approvals": 0, "no_claimed_probabilities": True,
            "scope": "Structural integrity and rule consistency only; not semantic accuracy or held-out evaluation."}


def summarize(records, annotations):
    groups = defaultdict(list)
    for a in annotations:
        groups[a["decision_gt"]].append(a)
    coverage = []
    for label in GT_LABELS:
        items = groups[label]
        supported = [a for a in items if a["proposed_policy_ids"]]
        coverage.append({"decision_gt": label, "total": len(items), "policy_target_present": len(supported),
                         "unresolved": len(items) - len(supported), "coverage": len(supported) / len(items) if items else 0,
                         "unreserved_policy_targets": sum(a["future_split_restriction"] == "unassigned" for a in supported),
                         "status_counts": dict(Counter(a["evidence_status"] for a in items))})
    department = []
    for name in sorted({r["metadata"]["department"] for r in records}):
        items = [a for a in annotations if a["metadata"]["department"] == name]
        department.append({"department": name, "total": len(items),
                           **{status: sum(a["evidence_status"] == status for a in items) for status in STATUS_NAMES}})
    return {"record_count": len(annotations), "status_counts": dict(Counter(a["evidence_status"] for a in annotations)),
            "coverage_by_gt": coverage, "department_counts": department,
            "review_origins": dict(Counter(a["review_provenance"]["origin"] for a in annotations)),
            "status_by_origin": {origin: dict(Counter(a["evidence_status"] for a in annotations if a["review_provenance"]["origin"] == origin))
                                 for origin in ("pilot_ai_reviewed", "automatic_unreviewed")},
            "policy_target_counts": dict(Counter(pid for a in annotations for pid in a["proposed_policy_ids"])),
            "semantic_rule_counts": dict(Counter(rule for a in annotations for rule in a["semantic_rule_ids"])),
            "non_disposal_records_preserved": sum(a["decision_gt"] != "폐기" for a in annotations),
            "classes_without_policy_targets": [row["decision_gt"] for row in coverage if not row["policy_target_present"]],
            "human_reviewed_count": 0, "model_trained": False, "confidence_calibrated": False,
            "is_train_val_test_split": False,
            "warning": "Decision-conditioned weak labels, not verified policy GT. Coverage is not prediction accuracy. Missing targets do not remove records from decision evaluation."}


def review_queue(records, annotations):
    by_id = {r["record_id"]: r for r in records}
    result = []
    for a in annotations:
        r = by_id[a["record_id"]]
        non_disposal = a["decision_gt"] != "폐기"
        priority = 0 if non_disposal else (1 if not a["proposed_policy_ids"] else 2)
        result.append({"record_id": a["record_id"], "priority": priority,
                       "priority_reason": "非폐기 GT: 위험 오류 검토 대상" if non_disposal else "근거 미확정" if priority == 1 else "정책 후보 표본 검수",
                       "decision_gt": a["decision_gt"], "evidence_status": a["evidence_status"],
                       "department": r["metadata"]["department"], "title": r["metadata"]["title"],
                       "family_group_id": r["family_group_id"], "origin": a["review_provenance"]["origin"],
                       "future_split_restriction": a["future_split_restriction"],
                       "semantic_policy_ids": ";".join(a["semantic_policy_ids"]),
                       "conditions": " ".join(a["applicability_conditions"]), "flags": ";".join(a["flags"])})
    return sorted(result, key=lambda row: (row["priority"], row["evidence_status"], row["family_group_id"], row["record_id"]))


def label_corpus(root: Path, base_run: Path, output: Path):
    root, base_run, output = root.resolve(), base_run.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists; choose a new directory: {output}")
    if output.is_relative_to(base_run) or output.is_relative_to(root / "data"):
        raise ValueError("Output must be outside original data and base run")
    manifest = json.loads((base_run / "manifest.json").read_text())
    base_hashes = {p.name: sha256(p) for p in base_run.iterdir() if p.is_file()}
    for name, expected in manifest["outputs_sha256"].items():
        if sha256(base_run / name) != expected:
            raise ValueError(f"Base artifact changed: {name}")
    for name, expected in manifest["inputs"].items():
        if sha256(root / "data" / name) != expected:
            raise ValueError(f"Original source changed: {name}")
    records = read_jsonl(base_run / "records.jsonl")
    policies = read_jsonl(base_run / "policy_catalog.jsonl")
    previous = {a["record_id"]: a for a in read_jsonl(base_run / "pilot_annotations.jsonl")}
    pilot = json.loads((base_run / "pilot_manifest.json").read_text())
    # Use the immutable snapshot, not any later edits to the live rule config.
    rules = json.loads((base_run / "semantic_rules.json").read_text())
    config = dict(manifest["config"], use_human_reasons=False)
    matcher = ContextPolicyMatcher(policies, config, {"rules": []}, rules)
    reserved = set(pilot["future_train_only_family_ids"])
    annotations, targets = [], []
    for r in records:
        a = matcher.annotate(r)
        a["review_provenance"] = {"origin": "pilot_ai_reviewed" if r["record_id"] in previous else "automatic_unreviewed",
                                  "expert_verified": False, "prior_review_file": "assistant_reviews.jsonl" if r["record_id"] in previous else None}
        a["future_split_restriction"] = "train_only" if r["family_group_id"] in reserved else "unassigned"
        annotations.append(a)
        targets.append({"record_id": r["record_id"], "decision_gt": r["decision_gt"],
                        "policy_target_ids": a["proposed_policy_ids"], "rule_target": a["decision_rule_id"],
                        "policy_target_present": bool(a["proposed_policy_ids"]), "target_quality": "unverified_weak_label",
                        "evidence_status": a["evidence_status"], "include_in_decision_evaluation": True,
                        "exact_group_id": r["exact_group_id"], "family_group_id": r["family_group_id"],
                        "future_split_restriction": a["future_split_restriction"], "split": None})
    validation = validate_corpus(records, policies, annotations, pilot, previous, config)
    summary = summarize(records, annotations)
    queue = review_queue(records, annotations)
    family_queue = defaultdict(list)
    for row in queue:
        family_queue[(row["priority"], row["decision_gt"], row["evidence_status"], row["family_group_id"])].append(row)
    families = [{"priority": key[0], "decision_gt": key[1], "evidence_status": key[2], "family_group_id": key[3],
                 "count": len(rows), "record_ids": ";".join(r["record_id"] for r in rows), "department": rows[0]["department"]}
                for key, rows in family_queue.items()]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capstone-corpus-", dir=output.parent) as tmp:
        stage = Path(tmp)
        for name in ("records.jsonl", "records.csv", "model_inputs.jsonl", "record_audit.json", "policy_catalog.jsonl",
                     "policy_catalog.csv", "policy_context.json", "policy_audit.json", "baselines.json", "baselines.csv",
                     "pilot_manifest.json", "model_output.schema.json", "semantic_rules.json", "assistant_reviews.jsonl"):
            shutil.copyfile(base_run / name, stage / name)
        write_jsonl(stage / "full_annotations.jsonl", annotations)
        write_jsonl(stage / "pseudo_targets.jsonl", targets)
        write_json(stage / "summary.json", summary)
        write_json(stage / "validation.json", validation)
        write_json(stage / "split_constraints.json", {
            "is_train_val_test_split": False, "future_train_only_family_ids": pilot["future_train_only_family_ids"],
            "future_train_only_record_ids": pilot["future_train_only_record_ids"],
            "grouping": "family_group_id (contains exact duplicate groups)",
            "policy_evaluation_requires_independent_review": True,
            "warning": "Do not evaluate policy correctness against these same GT-conditioned automatic labels. Freeze group splits before further rule tuning."})
        write_json(stage / "data_dictionary.json", {
            "full_annotations.jsonl": "GT-conditioned annotation/audit only. Must never be fed wholesale into inference.",
            "model_inputs.jsonl": "Only six metadata fields; record_id is a trace ID, not a feature.",
            "pseudo_targets.jsonl": "Separate weak supervision targets. Empty policy targets are masked, not disposal labels. No split or training yet.",
            "review_provenance": "pilot_ai_reviewed refers only to prior development review; automatic_unreviewed has no per-row AI/expert review.",
            "review_queue.csv": "Ground-truth-based annotation review priority, NOT predicted disposal risk/confidence.",
            "confidence": "Lexical tie score only. No calibrated probability or reliability claim.",
        })
        coverage_rows = [{k: v for k, v in row.items() if k != "status_counts"} for row in summary["coverage_by_gt"]]
        write_csv(stage / "coverage_by_gt.csv", coverage_rows)
        write_csv(stage / "coverage_by_department.csv", summary["department_counts"])
        write_csv(stage / "review_queue.csv", queue)
        write_csv(stage / "family_review_queue.csv", families)
        write_csv(stage / "non_disposal_review.csv", [r for r in queue if r["priority"] == 0])
        baseline = json.loads((base_run / "baselines.json").read_text())
        export_review(stage / "full_review.xlsx", records, annotations, policies, baseline,
                      review_sheet="전체검수", extra_tables={
                          "결정별근거확보율": coverage_rows,
                          "라벨출처_조회용": [{"record_id": a["record_id"], **a["review_provenance"],
                                              "future_split_restriction": a["future_split_restriction"]} for a in annotations],
                          "비폐기299건_조회용": [r for r in queue if r["priority"] == 0],
                          "그룹검토순서_조회용": families})
        export_html(stage / "overview.html", annotations, json.loads((base_run / "record_audit.json").read_text()),
                    json.loads((base_run / "policy_audit.json").read_text()), baseline, pilot)
        html = (stage / "overview.html").read_text()
        html = html.replace("pilot_review.", "full_review.").replace("Capstone 파일럿 검수", "Capstone 전체 근거 후보 검수")
        html = html.replace("정책 근거 파일럿", "전체 정책 근거 후보").replace("/ 파일럿 ", "/ 자동 라벨링 ").replace("<h2>파일럿 근거 후보", "<h2>전체 근거 후보")
        note = (f"<p class='note'>고정된 V2 규칙 {len(rules['rules'])}개를 적용했습니다. 기존 AI 검토 {len(previous)}건 / 신규 자동 라벨 {len(records)-len(previous)}건이며 전문가 확정은 0건입니다. "
                "신규 행은 개별 AI 검토를 받지 않았습니다. 출처 구분은 Excel의 라벨출처 시트에서 확인합니다. "
                "<a href='coverage_by_gt.csv'>결정별 근거 확보율</a> · <a href='non_disposal_review.csv'>비폐기 검토 목록</a>. 검수 편집은 전체검수 시트에서만 합니다.</p>")
        html = html.replace("<h1>", note + "<h1>", 1)
        # Cap visible rows while retaining offline search over all records.
        html = html.replace('const rows=[', 'let page=0;const pageSize=100;const rows=[')
        html = html.replace('let n=0;for(const r of rows)', 'let n=0;for(const r of rows)')
        html = html.replace('r.hidden=!show;n+=show;', 'r.hidden=!(show&&n>=page*pageSize&&n<(page+1)*pageSize);n+=show;')
        html = html.replace("n+'건 표시'", "n+'건 검색 / '+(page+1)+'페이지 (100건씩)' ")
        html = html.replace("addEventListener('input',filter)", "addEventListener('input',()=>{page=0;filter();})")
        html = html.replace("addEventListener('change',filter)", "addEventListener('change',()=>{page=0;filter();})")
        html = html.replace('let page=0;', 'let matched=0;let page=0;')
        html = html.replace("document.getElementById('count').textContent", "matched=n;document.getElementById('count').textContent")
        html = html.replace('<span id="count"></span>', '<span id="count"></span> <button onclick="page=Math.max(0,page-1);filter()">이전</button> <button onclick="if((page+1)*pageSize<matched){page++;filter()}">다음</button>')
        (stage / "overview.html").write_text(html, encoding="utf-8")
        if base_hashes != {p.name: sha256(p) for p in base_run.iterdir() if p.is_file()}:
            raise RuntimeError("Base artifacts changed during corpus labeling")
        for name, expected in manifest["inputs"].items():
            if sha256(root / "data" / name) != expected:
                raise RuntimeError("Original data changed during corpus labeling")
        write_json(stage / "manifest.json", {
            "pipeline_version": "0.3-full-corpus", "created_at_seoul": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
            "inputs": manifest["inputs"], "config": config, "base_run": str(base_run),
            "base_manifest_sha256": sha256(base_run / "manifest.json"), "semantic_rules_sha256": sha256(base_run / "semantic_rules.json"),
            "annotation_file": "full_annotations.jsonl", "review_sheet": "전체검수", "rules_tuned_on_new_records": False,
            "code_sha256": {str(p.relative_to(root)): sha256(p) for p in sorted((root / "capstone").glob("*.py"))},
            "outputs_sha256": {p.name: sha256(p) for p in sorted(stage.iterdir()) if p.is_file()},
            "scope": "Frozen-rule full-corpus weak annotation, coverage audit and review exports; no performance claim.",
            "not_done": ["Expert verification", "Final split", "Model training", "Confidence calibration", "Held-out evaluation"]})
        if output.exists():
            raise FileExistsError(f"Output appeared during labeling: {output}")
        stage.rename(output)
    return {"output": str(output), "record_count": len(records), "status_counts": summary["status_counts"],
            "coverage_by_gt": summary["coverage_by_gt"], "validation": validation["passed"]}
