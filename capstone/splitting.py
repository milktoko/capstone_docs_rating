from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .common import GT_LABELS, INPUT_FIELDS, digest, sha256, write_csv, write_json, write_jsonl
from .refinement import read_jsonl

SPLITS = ("train", "validation", "test")


def assign_groups(records, reserved, config):
    """Deterministic class stratification; sees no opinions or policy annotations."""
    ratios = config["ratios"]
    if set(ratios) != set(SPLITS) or any(not 0 < value < 1 for value in ratios.values()) or not math.isclose(sum(ratios.values()), 1):
        raise ValueError("Split ratios must be positive and sum to one")
    minimum = config["minimum_evaluation_groups_per_class"]
    if not isinstance(minimum, int) or minimum < 1:
        raise ValueError("Evaluation group minimum must be a positive integer")
    groups = defaultdict(Counter)
    for r in records:
        if r["decision_gt"] not in GT_LABELS:
            raise ValueError("Unknown decision GT")
        groups[r["family_group_id"]][r["decision_gt"]] += 1
    if not set(reserved).issubset(groups):
        raise ValueError("Unknown reserved family")
    totals = Counter(r["decision_gt"] for r in records)
    available = Counter(label for family, counts in groups.items() if family not in reserved for label in counts)
    size_bin = lambda size: "1" if size == 1 else "2-4" if size <= 4 else "5+"
    vectors = {family: Counter({**counts, **{(label, size_bin(sum(counts.values()))): count for label, count in counts.items()}})
               for family, counts in groups.items()}
    stratum_totals = Counter()
    for values in vectors.values():
        stratum_totals.update({key: count for key, count in values.items() if isinstance(key, tuple)})
    for label in GT_LABELS:
        if available[label] < minimum * 2:
            raise ValueError(f"Insufficient unreserved groups for {label}: {available[label]}")
    assigned = {family: "train" for family in sorted(reserved)}
    counts = {split: Counter() for split in SPLITS}
    group_counts = {split: Counter() for split in SPLITS}
    for family in assigned:
        counts["train"].update(vectors[family])
        group_counts["train"].update(groups[family].keys())
    # Allocate *remaining* size strata according to unmet class quotas. A large
    # pilot family already fixed to train must not force extra singleton rows of
    # its class into train merely to match an infeasible global stratum ratio.
    stratum_targets = {split: {} for split in SPLITS}
    for key, total in stratum_totals.items():
        label = key[0]
        unmet = {split: max(0, totals[label] * ratios[split] - (counts["train"][label] if split == "train" else 0)) for split in SPLITS}
        denominator = sum(unmet.values())
        fixed = counts["train"][key]
        for split in SPLITS:
            stratum_targets[split][key] = (fixed if split == "train" else 0) + (total - fixed) * unmet[split] / max(1, denominator)

    def penalty(split, values):
        # Equal class weights prevent the 93% disposal class from dominating.
        class_error = sum(((values[label] - totals[label] * ratios[split]) / max(1, totals[label])) ** 2 for label in GT_LABELS)
        stratum_error = sum(((values[key] - stratum_targets[split][key]) / count) ** 2 for key, count in stratum_totals.items())
        return class_error + config["group_size_stratum_weight"] * stratum_error

    def tie(value):
        return digest([config["seed"], value])

    remaining = available.copy()
    order = sorted((g for g in groups if g not in reserved),
                   key=lambda g: (min(available[label] for label in groups[g]), -sum(groups[g].values()), tie(g)))
    for family in order:
        values = groups[family]
        remaining.subtract(values.keys())
        choices = []
        for split in SPLITS:
            possible = all(sum(max(0, minimum - group_counts[s][label] - int(s == split and label in values))
                               for s in ("validation", "test")) <= remaining[label] for label in GT_LABELS)
            if possible:
                delta = penalty(split, counts[split] + vectors[family]) - penalty(split, counts[split])
                choices.append((delta, tie(family + split), split))
        if not choices:
            raise ValueError("Cannot meet group constraints; revise split design explicitly")
        split = min(choices)[2]
        assigned[family] = split
        counts[split].update(vectors[family])
        group_counts[split].update(values.keys())
    # Improve row balance without relaxing fixed train groups or class coverage.
    for _ in range(config["local_improvement_passes"]):
        changed = False
        for family in order:
            source, values = assigned[family], groups[family]
            lower = minimum if source != "train" else 1
            if any(group_counts[source][label] <= lower for label in values):
                continue
            alternatives = []
            for target in SPLITS:
                if target == source:
                    continue
                delta = (penalty(source, counts[source] - vectors[family]) + penalty(target, counts[target] + vectors[family])
                         - penalty(source, counts[source]) - penalty(target, counts[target]))
                if delta < -1e-12:
                    alternatives.append((delta, tie(family + target), target))
            if alternatives:
                target = min(alternatives)[2]
                counts[source].subtract(vectors[family])
                counts[target].update(vectors[family])
                group_counts[source].subtract(values.keys())
                group_counts[target].update(values.keys())
                assigned[family], changed = target, True
        if not changed:
            break
    return assigned


def validate_split(records, assignments, reserved, config):
    ids = [r["record_id"] for r in records]
    if len(ids) != len(set(ids)) or set(assignments) != {r["family_group_id"] for r in records}:
        raise ValueError("Split must cover unique records and every family exactly once")
    if set(assignments.values()) - set(SPLITS):
        raise ValueError("Unknown split")
    if any(assignments[g] != "train" for g in reserved):
        raise ValueError("Development pilot family leaked into evaluation")
    exact_splits = defaultdict(set)
    for r in records:
        exact_splits[r["exact_group_id"]].add(assignments[r["family_group_id"]])
        if set(r["metadata"]) != set(INPUT_FIELDS):
            raise ValueError("Feature allowlist violated")
    if any(len(splits) != 1 for splits in exact_splits.values()):
        raise ValueError("Exact duplicates cross splits")
    for split in SPLITS:
        for label in GT_LABELS:
            count = len({r["family_group_id"] for r in records if r["decision_gt"] == label and assignments[r["family_group_id"]] == split})
            if count < (1 if split == "train" else config["minimum_evaluation_groups_per_class"]):
                raise ValueError("Insufficient class groups in split")
    return {"passed": True, "complete_unique_coverage": True, "family_overlap": 0, "exact_duplicate_overlap": 0,
            "all_pilot_families_train_only": True, "all_classes_in_every_split": True,
            "scope": "Group/feature integrity, not semantic independence or model performance."}


def build_split(root: Path, base_run: Path, output: Path, config_path: Path):
    from .independent_review import export_blind_review
    from .exports import export_review
    from .metrics import baselines

    root, base_run, output = root.resolve(), base_run.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    if output.is_relative_to(base_run) or output.is_relative_to(root / "data"):
        raise ValueError("Split output must be outside base run and original data")
    manifest = json.loads((base_run / "manifest.json").read_text())
    before = {p.name: sha256(p) for p in base_run.iterdir() if p.is_file()}
    for name, expected in manifest["outputs_sha256"].items():
        if sha256(base_run / name) != expected:
            raise ValueError(f"Changed base artifact: {name}")
    for name, expected in manifest["inputs"].items():
        if sha256(root / "data" / name) != expected:
            raise ValueError(f"Changed original source: {name}")
    config = json.loads(config_path.read_text())
    records = read_jsonl(base_run / "records.jsonl")
    annotations = {a["record_id"]: a for a in read_jsonl(base_run / "full_annotations.jsonl")}
    policies = read_jsonl(base_run / "policy_catalog.jsonl")
    constraints = json.loads((base_run / "split_constraints.json").read_text())
    reserved = set(constraints["future_train_only_family_ids"])
    if {r["record_id"] for r in records if r["family_group_id"] in reserved} != set(constraints["future_train_only_record_ids"]):
        raise ValueError("Train reservation IDs do not match families")
    assignments = assign_groups(records, reserved, config)
    validation = validate_split(records, assignments, reserved, config)
    family_sizes = Counter(r["family_group_id"] for r in records)
    size_audit = [{"split": split, "size_bin": category,
                   "families": sum(assignments[g] == split and ("1" if size == 1 else "2-4" if size <= 4 else "5+") == category for g, size in family_sizes.items()),
                   "rows": sum(size for g, size in family_sizes.items() if assignments[g] == split and ("1" if size == 1 else "2-4" if size <= 4 else "5+") == category)}
                  for split in SPLITS for category in ("1", "2-4", "5+")]
    split_rows = [{"record_id": r["record_id"], "family_group_id": r["family_group_id"],
                   "exact_group_id": r["exact_group_id"], "split": assignments[r["family_group_id"]],
                   "pilot_family_reserved": r["family_group_id"] in reserved} for r in records]
    summary_rows = []
    for split in SPLITS:
        for label in GT_LABELS:
            subset = [r for r in records if assignments[r["family_group_id"]] == split and r["decision_gt"] == label]
            summary_rows.append({"split": split, "decision_gt": label, "rows": len(subset),
                                 "families": len({r["family_group_id"] for r in subset}),
                                 "target_rows": round(sum(r["decision_gt"] == label for r in records) * config["ratios"][split], 2),
                                 "weak_policy_targets": sum(bool(annotations[r["record_id"]]["proposed_policy_ids"]) for r in subset),
                                 "independently_reviewed_policy_targets": 0})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capstone-split-", dir=output.parent) as tmp:
        stage = Path(tmp)
        write_jsonl(stage / "assignments.jsonl", split_rows)
        write_csv(stage / "assignments.csv", split_rows)
        write_json(stage / "config.json", config)
        write_json(stage / "validation.json", validation)
        write_json(stage / "summary.json", {"rows": len(records), "families": len(assignments),
                    "by_split_class": summary_rows, "pilot_reserved_rows": len(constraints["future_train_only_record_ids"]),
                    "pilot_reserved_families": len(reserved), "model_trained": False, "independent_review_complete": False,
                    "notes": ["Ratios are soft targets; family separation and rare-class group counts take precedence.",
                              "Full-corpus aggregate statistics and frozen automatic labels existed before this split. No new rule tuning used evaluation records.",
                              "Group isolation does not guarantee independence of unrecognized near duplicates or similar titles in different departments."]})
        write_csv(stage / "summary.csv", summary_rows)
        write_csv(stage / "group_size_audit.csv", size_audit)
        for name in ("policy_catalog.jsonl", "policy_catalog.csv", "policy_context.json", "policy_audit.json", "model_output.schema.json"):
            shutil.copyfile(base_run / name, stage / name)
        for split in SPLITS:
            subset = [r for r in records if assignments[r["family_group_id"]] == split]
            write_jsonl(stage / f"{split}_inputs.jsonl", [{"record_id": r["record_id"], "metadata": r["metadata"]} for r in subset])
            if split == "train":
                train_annotations = [{**annotations[r["record_id"]], "split": "train"} for r in subset]
                write_jsonl(stage / "train_annotations.jsonl", train_annotations)
                write_jsonl(stage / "train_records.jsonl", subset)
                write_jsonl(stage / "train_targets.jsonl", [{"record_id": r["record_id"], "decision_gt": r["decision_gt"],
                           "policy_target_ids": annotations[r["record_id"]]["proposed_policy_ids"],
                           "rule_target": annotations[r["record_id"]]["decision_rule_id"],
                           "policy_target_present": bool(annotations[r["record_id"]]["proposed_policy_ids"]),
                           "quality": "unverified_weak_label", "split": "train"} for r in subset])
                requests = []
                for r in subset:
                    a = annotations[r["record_id"]]
                    if r["decision_gt"] == "폐기" and a["evidence_status"] != "scope_gap":
                        continue
                    requests.append({"record_id": r["record_id"], "decision_gt": r["decision_gt"],
                         "evidence_status": a["evidence_status"], "semantic_policy_ids": a["semantic_policy_ids"],
                         "conditions": a["applicability_conditions"], "flags": a["flags"],
                         "historical_opinions": [{"stage": name, "column": column, "row": r["source"]["row"],
                             "raw_quote": r["raw_cells"].get(column), "source": r["source"],
                             "is_policy_authority": False} for name, column in (("department", "I"), ("specialist", "K"))],
                         "review_status": "pending", "split": "train",
                         "request": ("별도 학교 준칙의 원문·적용 범위" if a["evidence_status"] == "scope_gap" else
                                     "보류의 행정적 필요·연장 기간 및 기관 기준" if r["decision_gt"] == "보류" else
                                     "재책정 근거와 정책 적용 조건, 기관별 기준 또는 절차 자료")})
                write_jsonl(stage / "train_evidence_requests.jsonl", requests)
                write_csv(stage / "train_evidence_requests.csv", requests)
                export_review(stage / "train_review.xlsx", subset, train_annotations, policies, baselines(subset), review_sheet="학습검수")
            else:
                private = stage / "evaluation_private"
                write_jsonl(private / f"{split}_decision_reference.jsonl", [{"record_id": r["record_id"], "decision_gt": r["decision_gt"],
                            "human_reviews": r["human_reviews"], "family_group_id": r["family_group_id"]} for r in subset])
                # No decision GT, human opinions, candidate scores, status or
                # proposed labels enter the independent reviewer packet.
                export_blind_review(stage / f"{split}_independent_review.xlsx", subset, policies, split)
                write_json(private / f"{split}_review_completion.json", {"expected_records": len(subset), "reviewed": 0,
                           "independent_policy_labels_available": False})
        write_json(stage / "evaluation_contract.json", {
            "reference": "Fixed committee decisions; no relabeling of conflicts.",
            "input_fields": list(INPUT_FIELDS), "id_is_feature": False,
            "all_records_in_decision_evaluation": True, "drop_unresolved_evidence": False,
            "primary_metrics": ["accuracy", "macro_f1_fixed_four_classes", "non_disposal_to_disposal_count_and_rate"],
            "additional_metrics": ["per_class_precision_recall_f1", "disposal_precision", "review_required_rate", "automatic_coverage", "selective_risk_at_coverage"],
            "human_comparison": "Same fixed test IDs; compare both humans/model on common available-opinion IDs, plus specialist/model on all available. Report missing department decisions.",
            "abstentions": "review_required is not GT hold. Report all-record predictive metrics plus explicit coverage/selective metrics; never silently omit review requests.",
            "policy_metrics": "Only independently reviewed evidence, with coverage/unknown cases and alternative acceptable policies reported. Never score against GT-conditioned pseudo labels as truth.",
            "calibration": "Fit probability calibration and disposal thresholds on validation only; freeze before test. Current confidence remains null/uncalibrated.",
            "test_access": "Evaluation-private files are local workflow separation, not cryptographic access control. Do not use test labels/opinions/reviews for model/rule tuning.",
            "rare_class_uncertainty": "Report group counts and family-cluster bootstrap intervals when model predictions exist; do not claim zero observed errors establishes zero risk.",
            "evidence_limits": "Retention policy alone cannot establish audit needs, original/copy status, disposal exceptions or identical-period reset procedure.",
            "independent_review_state": "Prepared only; no independent expert labels fabricated."})
        if before != {p.name: sha256(p) for p in base_run.iterdir() if p.is_file()}:
            raise RuntimeError("Base run changed")
        for name, expected in manifest["inputs"].items():
            if sha256(root / "data" / name) != expected:
                raise RuntimeError("Source data changed")
        write_json(stage / "manifest.json", {
            "pipeline_version": "0.4-group-split", "created_at_seoul": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
            "base_run": str(base_run), "base_manifest_sha256": sha256(base_run / "manifest.json"), "inputs": manifest["inputs"],
            "config": manifest["config"], "split_config": config, "annotation_file": "train_annotations.jsonl", "review_sheet": "학습검수",
            "independent_review_sheets": {"validation": "독립근거검수", "test": "독립근거검수"},
            "code_sha256": {str(p.relative_to(root)): sha256(p) for p in sorted((root / "capstone").glob("*.py"))},
            "outputs_sha256": {str(p.relative_to(stage)): sha256(p) for p in sorted(stage.rglob("*")) if p.is_file()},
            "not_done": ["Independent expert review", "External evidence acquisition", "Model training", "Confidence calibration", "Held-out evaluation"]})
        if output.exists():
            raise FileExistsError(f"Output appeared: {output}")
        stage.rename(output)
    return {"output": str(output), "split_counts": dict(Counter(row["split"] for row in split_rows)),
            "by_split_class": summary_rows, "validation": validation["passed"], "independent_review_complete": False}
