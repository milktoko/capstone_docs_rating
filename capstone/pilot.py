from __future__ import annotations

import random
from collections import Counter, defaultdict

from .common import GT_LABELS, compact


def select_pilot(records: list[dict], config: dict) -> tuple[list[dict], dict]:
    """Quota sampling with group budgets; no test/validation split is made here."""
    rng = random.Random(config["seed"])
    anchors = set(config["anchor_rows"])
    selected, selected_ids = [], set()
    budget_report = {}
    family_class_counts = defaultdict(Counter)
    totals = Counter(r["decision_gt"] for r in records)
    for record in records:
        family_class_counts[record["family_group_id"]][record["decision_gt"]] += 1
    reserved_families, reserved_counts = set(), Counter()

    def may_reserve(record):
        family = record["family_group_id"]
        if family in reserved_families:
            return True
        return all(reserved_counts[cls] + count <= int(totals[cls] * config["max_future_train_row_fraction_per_class"])
                   for cls, count in family_class_counts[family].items())
    for label in GT_LABELS:
        pool = [r for r in records if r["decision_gt"] == label]
        rng.shuffle(pool)
        groups = {r["family_group_id"] for r in pool}
        budget = max(1, int(len(groups) * config["max_family_fraction_per_class"]))
        # Always leave at least one group for later evaluation, when possible.
        budget = min(budget, max(1, len(groups) - 1))
        chosen, families, exact, departments = [], set(), set(), Counter()
        required = sorted([r for r in pool if r["source"]["row"] in anchors], key=lambda r: r["record_id"])
        if len({r["family_group_id"] for r in required}) > budget:
            raise ValueError(f"Anchor groups exceed pilot group budget for {label}")

        def take(record):
            if not may_reserve(record):
                raise ValueError(f"Pilot anchor exceeds future training row budget: {record['record_id']}")
            chosen.append(record)
            selected_ids.add(record["record_id"])
            families.add(record["family_group_id"])
            exact.add(record["exact_group_id"])
            departments[record["metadata"]["department"]] += 1
            family = record["family_group_id"]
            if family not in reserved_families:
                reserved_families.add(family)
                reserved_counts.update(family_class_counts[family])

        for record in required:
            take(record)
        while len(chosen) < config["quotas"][label]:
            available = [r for r in pool if r["record_id"] not in selected_ids and r["exact_group_id"] not in exact
                         and (r["family_group_id"] in families or len(families) < budget) and may_reserve(r)]
            if not available:
                # Exact duplicates may be needed to reach a rare-class quota, but
                # never relax the family reservation constraint.
                available = [r for r in pool if r["record_id"] not in selected_ids
                             and (r["family_group_id"] in families or len(families) < budget) and may_reserve(r)]
            if not available:
                break
            def priority(r):
                disagreement = r["human_reviews"]["specialist"]["decision"] != r["decision_gt"]
                return (departments[r["metadata"]["department"]], r["family_group_id"] in families, not disagreement)
            take(min(available, key=priority))
        selected.extend(chosen)
        budget_report[label] = {"requested": config["quotas"][label], "selected": len(chosen),
                                "available_groups": len(groups), "selected_groups": len(families), "group_budget": budget}
    selected.sort(key=lambda r: r["record_id"])
    reserved = {r["family_group_id"] for r in selected}
    remaining = [r for r in records if r["family_group_id"] not in reserved]
    if any(not any(r["decision_gt"] == label for r in remaining) for label in GT_LABELS):
        raise ValueError("Pilot would consume all future evaluation candidates for a class")
    manifest = {
        "seed": config["seed"], "requested_count": sum(config["quotas"].values()), "selected_count": len(selected),
        "class_sampling": budget_report, "anchor_rows": config["anchor_rows"],
        "selected_record_ids": [r["record_id"] for r in selected], "future_train_only_family_ids": sorted(reserved),
        "future_train_only_record_ids": [r["record_id"] for r in records if r["family_group_id"] in reserved],
        "remaining_nonpilot_family_class_counts": dict(Counter(r["decision_gt"] for r in remaining)),
        "remaining_nonpilot_family_counts": {label: len({r["family_group_id"] for r in remaining if r["decision_gt"] == label}) for label in GT_LABELS},
        "is_train_val_test_split": False,
        "notes": ["Purposive development sample, not a representative test set.",
                  "Selected families, including unsampled sibling rows, must be training-only in the future split.",
                  "Human opinions affect development sampling only; they are not default matcher inputs."]
    }
    return selected, manifest
