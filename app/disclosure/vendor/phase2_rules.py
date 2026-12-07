# Vendored from projects/disclosure/disclosure_v11/phase2_rules.py (sha256 e6c5dd98790649a65a2eec9369e73108ecf52f40a51578ead11b9533bb08bec2).
# Only change: import path and rule file location.
"""Phase 2: business-document topic relationships, never body/legal findings.

The frozen v11.1 engine supplies exact-span extraction and source validation.
Only this new module and the new phase2/rules specification change behavior.
Old benchmarks are development evidence; new phase-2 references are not read.
"""
from __future__ import annotations

from pathlib import Path

from .topic_rules import DEFAULT_INVENTORY, EVIDENCE, TopicRuleEngine


DEFAULT_PHASE2_RULES = EVIDENCE / "topic_rules_v11_2.json"
DISPLAY = {
    "not_mentioned": "관측 표현 없음",
    "unspecified": "표현은 있으나 범위·상태 미확인",
    "completed": "메타데이터상 완료·충족 주장, 본문 미확인",
    "pending": "예정·진행·요청 단계",
    "negated_or_unknown": "미취득·부정 또는 확인되지 않음",
    "partial_masking": "일부 삭제·가림 또는 식별자 유지, 비식별 미확인",
    "conflicting": "완료와 미확인·부정 단서가 함께 있어 상태 미확인",
}


class Phase2TopicRuleEngine(TopicRuleEngine):
    def __init__(self, inventory_path=DEFAULT_INVENTORY, rules_path=DEFAULT_PHASE2_RULES):
        super().__init__(inventory_path, rules_path)
        if self.spec.get("phase_version") != "v11.2":
            raise ValueError("Expected phase-2 rules, not the frozen phase-1 specification")
        for rule in self.spec["rules"]:
            groups = {g["group_id"] for g in rule["cue_groups"]}
            if not rule.get("support_branches"):
                raise ValueError("Missing phase-2 topic branches")
            for branch in rule["support_branches"]:
                if not branch["all_of_groups"] or any(g not in groups for g in branch["all_of_groups"]):
                    raise ValueError("Invalid phase-2 topic branch")

    @staticmethod
    def _condition_state(matches, mapping):
        def present(kind):
            return any(matches.get(g) for g in mapping.get(kind, []))

        completed = present("completed")
        pending = present("pending")
        negated = present("negated_or_unknown")
        partial = present("partial_masking")
        contradictory = present("contradictory")
        mention = present("mention") or completed or pending or negated or partial
        completed_cues = [c for g in mapping.get("completed", []) for c in matches.get(g, [])]
        unresolved_cues = [c for k in ("pending", "negated_or_unknown")
                           for g in mapping.get(k, []) for c in matches.get(g, [])]
        # '완료 예정' is one future assertion, not evidence of a completed act.
        completed_is_locally_qualified = completed and all(any(
            c["field"] == u["field"] and c["start"] < u["end"] and u["start"] < c["end"]
            for u in unresolved_cues) for c in completed_cues)
        if completed and contradictory:
            state = "conflicting"
        elif completed and (pending or negated) and not completed_is_locally_qualified:
            state = "conflicting"
        elif negated:
            state = "negated_or_unknown"
        elif pending:
            state = "pending"
        elif completed:
            state = "completed"
        elif partial:
            state = "partial_masking"
        elif mention:
            state = "unspecified"
        else:
            state = "not_mentioned"
        all_groups = {g for ids in mapping.values() for g in ids}
        cues = [cue for g, rows in matches.items() if g in all_groups for cue in rows]
        return {"metadata_state": state, "display_label": DISPLAY[state],
                "observed_cues": cues, "actual_fulfillment": "unknown",
                "blocks_fine_candidate": state == "completed"}

    def _assess(self, metadata, rule):
        result = super()._assess(metadata, rule)
        matches = {g["group_id"]: [] for g in rule["cue_groups"]}
        for field in ("positive_cues", "negative_cues", "exception_cues", "weak_cues"):
            for cue in result[field]:
                matches[cue["group_id"]].append(cue)
        branches = []
        for branch in rule["support_branches"]:
            missing = [g for g in branch["all_of_groups"] if not matches[g]]
            branches.append({"branch_id": branch["branch_id"], "satisfied": not missing,
                             "required_groups": branch["all_of_groups"], "missing_groups": missing,
                             "source_basis": branch["source_basis"],
                             "author_interpretation": branch["author_interpretation"]})
        supported = any(b["satisfied"] for b in branches)
        nearest = min(branches, key=lambda b: (len(b["missing_groups"]), b["branch_id"]))
        states = {name: self._condition_state(matches, mapping)
                  for name, mapping in rule["condition_state_groups"].items()}
        block_reasons = list(result["block_reasons"])
        for name, state in states.items():
            if state["blocks_fine_candidate"]:
                block_reasons.append({
                    "block_id": f"metadata_asserts_completed_{name}", "when_group": name,
                    "reason": "메타데이터에 완료·충족을 주장하는 표현이 있어 실제 상태를 확인할 때까지 세부후보를 보류함",
                    "scope": "detailed_candidate_only", "legal_condition_or_exception_fulfillment": "unknown",
                    "author_interpretation": "제목의 주장이 실제로 참이거나 법적 공개 예외가 충족됐다는 결론이 아니다. 기존 Decision은 변경하지 않는다.",
                })
        explicit = bool(result["exception_cues"])
        blocked = bool(block_reasons)
        supporting_groups = {g for b in branches if b["satisfied"] for g in b["required_groups"]}
        all_positive_cues = result["positive_cues"]
        result.update({
            "schema_version": "disclosure.topic_assessment.v11.2", "phase_version": "v11.2",
            "topic_supported": supported, "blocked": blocked, "eligible": supported and not blocked,
            "topic_status": "supported" if supported else "insufficient_metadata_context",
            "missing_roles": [] if supported else nearest["missing_groups"],
            "role_assessments": branches, "topic_support_branches": branches,
            "positive_cues": ([c for c in all_positive_cues if c["group_id"] in supporting_groups]
                              if supported else all_positive_cues),
            "additional_context_cues": ([c for c in all_positive_cues if c["group_id"] not in supporting_groups]
                                        if supported else []),
            "block_reasons": block_reasons, "condition_states": states,
            "exception_check_required": explicit,
            "explicit_exception_cue_present": explicit,
            "general_exception_review_needed": supported and bool(rule["source_explicit_exceptions"]),
            "context_check_required": bool(result["negative_cues"]) or blocked,
            "actual_personal_attributes_required_in_title": False,
            "object_relations": {key: matches.get(key, []) for key in
                                 ("private_contact_relation", "office_or_facility_contact", "network_address", "specific_personal_field")},
            "body_conditions_status": "unknown", "legal_applicability": "unknown",
            "exception_fulfillment": "unknown", "body_observed": False, "decision_effect": "none",
        })
        return result


def evaluate(metadata, inventory_path=DEFAULT_INVENTORY, rules_path=DEFAULT_PHASE2_RULES):
    return Phase2TopicRuleEngine(inventory_path, rules_path).evaluate(metadata)
