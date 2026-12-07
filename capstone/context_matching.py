from __future__ import annotations

import re

from .common import compact, decision_parts
from .matching import PolicyMatcher, decision_compatible, derive_decision, features


class ContextPolicyMatcher(PolicyMatcher):
    """Metadata-only domain constraints, followed by decision-conditioned labeling.

    The policy mapping rules were developed on the pilot. They are weak supervision,
    not a trained classifier or an independent source of verified ground truth.
    """

    def __init__(self, policies, config, aliases, semantic_rules):
        super().__init__(policies, config, aliases)
        self.semantic_rules = semantic_rules["rules"]
        for rule in self.semantic_rules:
            if not rule["policy_ids"] or any(pid not in self.by_id for pid in rule["policy_ids"]):
                raise ValueError(f"Unknown/empty policies in semantic rule {rule['id']}")
            if rule["applicability"] not in ("direct", "conditional"):
                raise ValueError("Invalid semantic applicability")
            re.compile(rule["title_regex"])
            if rule.get("department_regex"):
                re.compile(rule["department_regex"])

    def identify_context(self, metadata):
        title, department = compact(metadata["title"]), compact(metadata["department"])
        matches = [rule for rule in self.semantic_rules if re.search(rule["title_regex"], title)
                   and (not rule.get("department_regex") or re.search(rule["department_regex"], department))]
        if not matches:
            return []
        priority = max(rule["priority"] for rule in matches)
        return sorted([rule for rule in matches if rule["priority"] == priority], key=lambda rule: rule["id"])

    def annotate(self, record):
        metadata, gt = record["metadata"], record["decision_gt"]
        year = self.config["evaluation_year"]
        # Narrow by fixed GT first. Semantic restrictions never infer hidden facts
        # such as failed recruitment or original/copy status from that GT.
        decision_pool = [p for p in self.policies if decision_compatible(metadata, gt, p, year)]
        context_rules = self.identify_context(metadata)
        semantic_ids = sorted({pid for rule in context_rules for pid in rule["policy_ids"]})
        pool = [p for p in decision_pool if p["policy_id"] in semantic_ids]
        # V2 uses the original metadata for lexical tie-breaking, avoiding v1 query
        # expansions that could conflate admission forms and general admission work.
        query = " ".join([metadata["title"]] * 3 + [metadata["department"]])
        vector = self.vector(features(query))
        ranked = self.rank(vector, pool)
        semantic_ranked = self.rank(vector, [self.by_id[pid] for pid in semantic_ids])
        raw_ranked = self.rank(vector, self.policies)
        top = ranked[0] if ranked else None
        flags = list(record["quality_flags"])
        conditional = any(rule["applicability"] == "conditional" for rule in context_rules)
        rule_id = "EXPIRED_DISPOSAL_CANDIDATE" if gt == "폐기" else "RESET_TO_LONGER_POLICY_RETENTION"
        if "school_policy_required" in flags:
            status = "scope_gap"
        elif gt == "보류":
            status = "needs_external_context"
            flags.append("retention_policy_cannot_explain_hold")
        elif decision_parts(gt)["target_retention"] == f"{metadata['retention_years']}년":
            status = "needs_external_context"
            flags.append("same_period_reset_not_interpreted_as_extension")
        elif not context_rules:
            status = "insufficient_evidence"
            flags.append("no_business_context_anchor")
        elif not pool:
            status = "policy_conflict"
            flags.append("semantic_policies_do_not_support_fixed_gt")
        elif conditional:
            status = "ambiguous"
            flags.append("semantic_applicability_condition_unverified")
        else:
            status = "candidate_supported"
        # An explicitly conditional mapping never becomes certain just because the
        # incompatible alternatives were removed by the decision constraint.
        for _, policy in ranked:
            flags.extend(policy["quality_flags"])
            if "원본" in policy["description"]:
                flags.append("original_record_status_unverified")
        if status == "candidate_supported" and ("original_record_status_unverified" in flags or "summary_detail_discrepancy" in flags):
            status = "ambiguous"
        proposed = [p["policy_id"] for _, p in ranked] if status == "candidate_supported" else []
        decisions = [derive_decision(metadata, self.by_id[pid], rule_id, year) for pid in proposed]
        derived = gt if decisions and all(value == gt for value in decisions) else None
        if proposed and derived is None:
            proposed, status = [], "needs_external_context"
            flags.append("application_rule_does_not_reproduce_gt")
        if gt == "폐기":
            flags.append("absence_of_hold_or_other_exception_not_observable")
        score = top[0] if top else 0.0
        margin = score - ranked[1][0] if len(ranked) > 1 else score
        conditions = [rule["condition"] for rule in context_rules]
        names = ", ".join(f"{p['policy_id']} {p['task_name']}({p['retention']['label']})" for _, p in semantic_ranked)
        explanation = f"심의회 정답 '{gt}'를 유지한다. "
        explanation += f"업무 유형과 관련된 정책은 {names}이다. " if names else "현재 업무 규칙으로 신뢰할 수 있는 정책 후보를 좁히지 못했다. "
        explanation += " ".join(conditions) + " "
        if status == "policy_conflict":
            explanation += "이 정책들 중 정답 결정의 기간 조건을 만족하는 항목이 없어 추가 기관 기준을 확인해야 한다. "
        elif status == "ambiguous":
            explanation += "정답으로 일부 후보가 제거되어도 미확인 적용 조건을 충족했다고 간주하지 않는다. "
        elif status == "needs_external_context":
            explanation += "관련 업무 정책과 별개로 보류 사유·재책정 절차의 추가 증거가 필요하다. "
        elif status == "scope_gap":
            explanation += "부설학교에는 별도 학교 준칙이 필요하다. "
        if proposed:
            explanation += "정책 기간과 기존 기간·생산연도의 적용 규칙이 고정된 정답과 양립한다. "
        if gt == "폐기":
            explanation += "기간 경과는 설명할 수 있어도 업무상 불필요성·예외 부재는 입력만으로 증명하지 않는다. "
        explanation += "개발용 규칙으로 생성한 근거 후보이며 전문가 확정 라벨이 아니다."
        return {
            "record_id": record["record_id"], "metadata": metadata, "decision_gt": gt,
            "labeling_method": "decision_conditioned_context_rules_v0.2", "used_human_reasons": False,
            "evidence_status": status, "annotation_status": "unreviewed",
            "proposed_policy_ids": proposed, "decision_rule_id": rule_id if proposed else None,
            "decision_from_proposed_evidence": derived, "rationale": explanation,
            "query_expansion_ids": [], "semantic_rule_ids": [rule["id"] for rule in context_rules],
            "semantic_policy_ids": semantic_ids, "applicability_conditions": conditions,
            "candidate_count_before": len(self.policies), "candidate_count_after": len(decision_pool),
            "candidate_count_after_semantic": len(pool),
            "candidates": [self.candidate(s, p, True) for s, p in ranked[:self.config["top_k"]]],
            "unconstrained_audit_candidates": [self.candidate(s, p, decision_compatible(metadata, gt, p, year)) for s, p in semantic_ranked],
            "audit_search_scope": "business-context policies without decision constraint",
            "raw_lexical_audit_candidates": [self.candidate(s, p, decision_compatible(metadata, gt, p, year)) for s, p in raw_ranked[:3]],
            "confidence": {"type": "uncalibrated_lexical_tiebreak_with_context_rules", "match_score": round(score, 6),
                           "score_margin": round(margin, 6), "decision_probability": None, "calibrated": False,
                           "reliability_label": "미검증"}, "review_required": True, "flags": sorted(set(flags)),
        }
