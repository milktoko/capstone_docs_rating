from __future__ import annotations

import math
import re
from collections import Counter

from .common import compact, decision_parts


def features(text: str) -> Counter:
    normalized = re.sub(r"[^가-힣a-zA-Z]", "", text).lower()
    tokens = Counter({"w:" + token: 1 for token in re.findall(r"[가-힣A-Za-z]{2,}", text.lower())})
    for width in (2, 3):
        tokens.update("c:" + normalized[i:i + width] for i in range(len(normalized) - width + 1))
    return tokens


def decision_compatible(metadata: dict, gt: str, policy: dict, evaluation_year: int) -> bool:
    years = policy["retention"]["years"]
    if gt == "보류":
        # A retention schedule alone cannot identify the reason for a hold.
        return True
    if gt == "폐기":
        return years is not None and metadata["production_year"] + years < evaluation_year
    return policy["retention"]["label"] == decision_parts(gt)["target_retention"]


def derive_decision(metadata: dict, policy: dict, rule_id: str | None, evaluation_year: int) -> str | None:
    """Prototype application rules. Deliberately receives NO committee decision.

    EXPIRED_DISPOSAL_CANDIDATE is a historical annotation rule, not permission to
    destroy records. Missing exception/audit context remains visible to reviewers.
    """
    years = policy["retention"]["years"]
    if rule_id == "RESET_TO_LONGER_POLICY_RETENTION" and years is not None and years > metadata["retention_years"]:
        return f"보존기간재책정({years}년)"
    if rule_id == "EXPIRED_DISPOSAL_CANDIDATE" and years is not None and metadata["production_year"] + years < evaluation_year:
        return "폐기"
    return None


class PolicyMatcher:
    """Transparent local lexical baseline; no LLM calls or probability claims."""

    def __init__(self, policies: list[dict], config: dict, aliases: dict):
        self.policies = policies
        self.by_id = {p["policy_id"]: p for p in policies}
        self.config = config
        self.aliases = aliases["rules"]
        documents = [features(" ".join([p["task_name"]] * 4 + [p["function"], p["description"], p["record_examples"], p["record_examples"]])) for p in policies]
        df = Counter(term for doc in documents for term in doc)
        self.idf = {term: math.log((1 + len(documents)) / (1 + count)) + 1 for term, count in df.items()}
        self.vectors = {p["policy_id"]: self.vector(doc) for p, doc in zip(policies, documents)}

    def vector(self, counts: Counter) -> dict:
        raw = {term: (1 + math.log(count)) * self.idf[term] for term, count in counts.items() if term in self.idf}
        norm = math.sqrt(sum(value * value for value in raw.values())) or 1.0
        return {term: value / norm for term, value in raw.items()}

    def query(self, record: dict) -> tuple[str, list[str]]:
        m = record["metadata"]
        expansions, applied = [], []
        for rule in self.aliases:
            title_ok = not rule.get("title_any") or any(compact(t) in compact(m["title"]) for t in rule["title_any"])
            department_ok = not rule.get("department_any") or any(compact(t) in compact(m["department"]) for t in rule["department_any"])
            if title_ok and department_ok:
                expansions.extend([rule["terms"]] * 2)
                applied.append(rule["id"])
        parts = [m["title"]] * 3 + [m["department"]] + expansions
        if self.config["use_human_reasons"]:
            for stage in ("department", "specialist"):
                reason = record["human_reviews"][stage]["reason"]
                # Only explicitly policy-referential reasons; boilerplate cannot
                # increase similarity simply because it agrees with the target.
                if any(word in reason for word in ("단위과제", "KORUS", "준영구")):
                    parts.append(reason)
        return " ".join(parts), applied

    def rank(self, query_vector: dict, candidates: list[dict]) -> list[tuple[float, dict]]:
        scores = [(sum(value * self.vectors[p["policy_id"]].get(term, 0.0) for term, value in query_vector.items()), p) for p in candidates]
        return sorted(scores, key=lambda pair: (-pair[0], pair[1]["policy_id"]))

    def candidate(self, score: float, policy: dict, compatible: bool) -> dict:
        return {"policy_id": policy["policy_id"], "task_name": policy["task_name"],
                "retention": policy["retention"]["label"], "match_score": round(score, 6),
                "decision_compatible": compatible, "description_quote": policy["original_cells"]["4"],
                "retention_quote": policy["original_cells"]["3"], "source": policy["source"],
                "policy_quality_flags": policy["quality_flags"]}

    def annotate(self, record: dict) -> dict:
        m, gt = record["metadata"], record["decision_gt"]
        year = self.config["evaluation_year"]
        # Decision-conditioned narrowing belongs ONLY to annotation.
        pool = [p for p in self.policies if decision_compatible(m, gt, p, year)]
        query, aliases = self.query(record)
        vector = self.vector(features(query))
        ranked = self.rank(vector, pool)
        # Independent diagnostic search prevents forcing an irrelevant compatible
        # policy over a much more relevant but incompatible one.
        audit_ranked = self.rank(vector, self.policies)
        top = ranked[0] if ranked else None
        score = top[0] if top else 0.0
        margin = score - ranked[1][0] if len(ranked) > 1 else score
        flags = list(record["quality_flags"])
        status = "candidate_supported"
        rule = "EXPIRED_DISPOSAL_CANDIDATE" if gt == "폐기" else "RESET_TO_LONGER_POLICY_RETENTION"
        if gt == "보류":
            status, rule = "needs_external_context", None
            flags.append("retention_policy_cannot_explain_hold")
        elif decision_parts(gt)["target_retention"] == f"{m['retention_years']}년":
            status, rule = "needs_external_context", None
            flags.append("same_period_reset_not_interpreted_as_extension")
        elif not top or score < self.config["minimum_match_score"]:
            status = "insufficient_evidence"
        elif margin < self.config["minimum_score_margin"]:
            status = "ambiguous"
        if audit_ranked:
            audit_score, audit_policy = audit_ranked[0]
            if (not decision_compatible(m, gt, audit_policy, year)
                    and audit_score >= self.config["minimum_match_score"]
                    and audit_score - score >= self.config["conflict_score_margin"]):
                flags.append("stronger_incompatible_policy")
                if status not in ("needs_external_context",):
                    status = "policy_conflict"
        if "school_policy_required" in flags:
            status = "scope_gap"
        if top:
            policy = top[1]
            flags.extend(policy["quality_flags"])
            if policy["quality_flags"] and status == "candidate_supported":
                status = "ambiguous"
            if "원본" in policy["description"]:
                flags.append("original_record_status_unverified")
                if status == "candidate_supported":
                    status = "ambiguous"
            if "단과대학" in policy["task_name"] and not any(word in m["department"] for word in ("대학", "학과", "학부")):
                flags.append("college_scope_unverified")
                if status == "candidate_supported":
                    status = "ambiguous"
        proposed = [top[1]["policy_id"]] if top and status == "candidate_supported" else []
        derived = derive_decision(m, top[1], rule, year) if top and proposed else None
        if proposed and derived != gt:
            status, proposed, derived = "needs_external_context", [], None
            flags.append("application_rule_does_not_reproduce_gt")
        if gt == "폐기":
            flags.append("absence_of_hold_or_other_exception_not_observable")
        explanation = f"심의회 정답은 '{gt}'로 고정한다. "
        if top:
            p = top[1]
            explanation += f"메타데이터에서 검색한 정답 조건 내 최상위 후보는 {p['policy_id']} '{p['task_name']}'(보존기간 {p['retention']['label']})이다. "
            if derived == "폐기":
                explanation += f"생산연도 {m['production_year']} + 후보 정책 기간 {p['retention']['years']}년은 평가연도 {year}보다 이르므로 기간 경과를 뒷받침하는 후보 근거다. 업무상 불필요성이나 별도 보류 사유 부재는 입력만으로 확인되지 않는다. "
            elif derived:
                explanation += f"기존 {m['retention_years']}년보다 후보 정책 기간이 길어 재책정 규칙과 연결된다. 재책정은 그만큼의 추가 연장을 뜻하지 않는다. "
        else:
            explanation += "정답 조건을 만족하는 정책 후보가 없다. "
        explanation += {"candidate_supported": "원문 적용 범위에 대한 사람의 검수 전 후보 라벨이다.",
                        "ambiguous": "후보 간 구분 또는 원본·업무 범위 확인이 필요하므로 근거를 확정하지 않는다.",
                        "insufficient_evidence": "문구 유사성이 낮아 근거를 확정하지 않는다.",
                        "policy_conflict": "더 관련성 높은 정책이 정답 조건과 불일치하여 근거를 강제로 연결하지 않는다.",
                        "needs_external_context": "보류 사유 또는 재책정 적용 절차에 관한 추가 근거가 필요하다.",
                        "scope_gap": "대학 부설학교에 적용할 별도 학교 준칙이 필요하다."}[status]
        return {
            "record_id": record["record_id"], "decision_gt": gt, "metadata": m,
            "labeling_method": "decision_conditioned_lexical_v0.1", "used_human_reasons": self.config["use_human_reasons"],
            "evidence_status": status, "annotation_status": "unreviewed",
            "proposed_policy_ids": proposed, "decision_rule_id": rule if proposed else None,
            "decision_from_proposed_evidence": derived,
            "rationale": explanation, "query_expansion_ids": aliases,
            "candidate_count_before": len(self.policies), "candidate_count_after": len(pool),
            "candidates": [self.candidate(s, p, True) for s, p in ranked[:self.config["top_k"]]],
            "unconstrained_audit_candidates": [self.candidate(s, p, decision_compatible(m, gt, p, year)) for s, p in audit_ranked[:3]],
            "confidence": {"type": "uncalibrated_lexical_match", "match_score": round(score, 6),
                           "score_margin": round(margin, 6), "decision_probability": None,
                           "calibrated": False, "reliability_label": "미검증"},
            "review_required": True, "flags": sorted(set(flags)),
        }
