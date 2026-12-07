"""Metadata-only research models. No annotation or evaluation reference is read here."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .common import INPUT_FIELDS, compact, decision_parts
from .matching import derive_decision


def validate_input(row):
    if set(row) != {"record_id", "metadata"}:
        raise ValueError("Input must contain only record_id and metadata; labels/opinions are forbidden")
    m = row["metadata"]
    if set(m) != set(INPUT_FIELDS):
        raise ValueError("Exactly six metadata fields are required")
    if not isinstance(row["record_id"], str) or not row["record_id"].strip():
        raise ValueError("record_id must be a nonempty string")
    for k in ("department", "title"):
        if not isinstance(m[k], str) or not m[k].strip():
            raise ValueError(f"Missing text field: {k}")
    for k in ("production_year", "retention_years", "expiry_year", "volumes"):
        if type(m[k]) is not int or m[k] <= 0:
            raise ValueError(f"Positive integer required: {k}")
    if not 1800 <= m["production_year"] <= 2200 or not 1800 <= m["expiry_year"] <= 2500:
        raise ValueError("Year outside supported range")
    return row


def metadata_text(row):
    m = validate_input(row)["metadata"]
    return (f"제목: {m['title']}\n생산부서: {m['department']}\n"
            f"생산연도: {m['production_year']}\n보존기간: {m['retention_years']}년\n"
            f"보존기간 만료연도: {m['expiry_year']}\n권수: {m['volumes']}")


def policy_text(p):
    return f"업무: {p['task_name']}\n기능: {p['function']}\n보존기간: {p['retention']['label']}\n{p['description']}\n{p['record_examples']}"


def family_weights(groups):
    counts = Counter(groups)
    w = np.array([1 / counts[g] for g in groups], dtype=np.float32)
    return w / w.mean()


def direct_classifier(rows, labels, groups):
    model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1,
                                         max_features=60000, sublinear_tf=True),
                          LogisticRegression(C=4.0, max_iter=1200, class_weight="balanced", random_state=20261005))
    model.fit([metadata_text(r) for r in rows], labels,
              logisticregression__sample_weight=family_weights(groups))
    return model


class LexicalRetriever:
    def __init__(self, policies):
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
        self.policy_vectors = self.vectorizer.fit_transform([policy_text(p) for p in policies])

    def score(self, rows):
        return (self.vectorizer.transform([metadata_text(r) for r in rows]) @ self.policy_vectors.T).toarray()


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def fit_adapter(query_vectors, policy_vectors, targets, groups, policy_ids, seed=20261005, epochs=80, device="cpu"):
    """Train a small residual query adapter on frozen BGE embeddings.

    Alignment to the mean of acceptable positives needs no assumed negative policies.
    An identity penalty limits collapse/overfitting. The encoder is NOT fine-tuned.
    """
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    by_id = {pid: i for i, pid in enumerate(policy_ids)}
    keep = [i for i, t in enumerate(targets) if t["policy_target_present"]]
    if not keep:
        raise ValueError("No weak policy targets in training partition")
    x = torch.tensor(query_vectors[keep], dtype=torch.float32, device=device)
    y = torch.tensor(normalize(np.array([policy_vectors[[by_id[p] for p in targets[i]["policy_target_ids"]]].mean(0)
                                       for i in keep])), dtype=torch.float32, device=device)
    w = torch.tensor(family_weights([groups[i] for i in keep]), device=device)
    d = x.shape[1]
    layer = torch.nn.Linear(d, d, bias=False, device=device)
    torch.nn.init.zeros_(layer.weight)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.0003, weight_decay=0.02)
    losses = []
    for _ in range(epochs):
        optimizer.zero_grad()
        delta = layer(x)
        pred = torch.nn.functional.normalize(x + delta, dim=-1)
        loss = ((1 - (pred * y).sum(-1)) * w).mean() + 0.2 * delta.square().sum(-1).mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return layer.weight.detach().cpu().numpy(), {"n_weak_targets": len(keep), "epochs": epochs,
        "seed": seed, "encoder_frozen": True, "loss": "positive_alignment_plus_identity_penalty",
        "initial_loss": losses[0], "final_loss": losses[-1]}


def adapted_vectors(x, weight):
    return normalize(x + x @ weight.T)


class PolicyEngine:
    def __init__(self, policies, rules, evaluation_year=2026):
        self.policies, self.rules, self.year = policies, rules["rules"], evaluation_year

    def contexts(self, m):
        found = [r for r in self.rules if re.search(r["title_regex"], compact(m["title"]))
                 and (not r.get("department_regex") or re.search(r["department_regex"], compact(m["department"])))]
        return [r for r in found if r["priority"] == max(x["priority"] for x in found)] if found else []

    def apply(self, row, scores):
        m = validate_input(row)["metadata"]
        scores = np.asarray(scores)
        if scores.shape != (len(self.policies),) or not np.isfinite(scores).all():
            raise ValueError("Invalid policy scores")
        order = np.argsort(-scores, kind="stable")
        p = self.policies[int(order[0])]
        rule = "RESET_TO_LONGER_POLICY_RETENTION" if p["retention"]["years"] is not None and p["retention"]["years"] > m["retention_years"] else "EXPIRED_DISPOSAL_CANDIDATE"
        raw = derive_decision(m, p, rule, self.year)
        contexts = self.contexts(m)
        reasons = []
        if any(s in m["department"] for s in ("사대부고", "부설고", "부설중", "부설초")):
            reasons.append("school_policy_required")
        if m["production_year"] + m["retention_years"] != m["expiry_year"]:
            reasons.append("expiry_arithmetic_mismatch")
        if m["production_year"] >= self.year:
            reasons.append("production_year_not_before_evaluation_year")
        if not contexts:
            reasons.append("no_confirmed_applicability_rule")
        elif any(r["applicability"] != "direct" for r in contexts):
            reasons.append("conditional_policy_requires_context")
        if contexts and p["policy_id"] not in {pid for r in contexts for pid in r["policy_ids"]}:
            reasons.append("retrieval_disagrees_with_applicability_rule")
        if "원본" in p["description"]:
            reasons.append("original_record_status_unverified")
        if "단과대학" in p["task_name"] and not any(x in m["department"] for x in ("대학", "학과", "학부")):
            reasons.append("college_scope_unverified")
        reasons.extend(p["quality_flags"])
        if raw is None:
            reasons.append("no_supported_decision_rule")
        # Similar candidates with distinct decisions warrant review, independent of GT.
        if len(order) > 1 and scores[order[0]] - scores[order[1]] < 0.01:
            other = self.policies[int(order[1])]
            other_rule = "RESET_TO_LONGER_POLICY_RETENTION" if other["retention"]["years"] is not None and other["retention"]["years"] > m["retention_years"] else "EXPIRED_DISPOSAL_CANDIDATE"
            if derive_decision(m, other, other_rule, self.year) != raw:
                reasons.append("close_candidates_disagree_on_decision")
        result = {"record_id": row["record_id"], "raw_decision": raw,
            "decision_label": raw if not reasons else None, "policy_id": p["policy_id"],
            "rule_id": rule, "score": float(scores[order[0]]),
            "margin": float(scores[order[0]] - scores[order[1]]), "review_reasons": sorted(set(reasons)),
            "applicability_conditions": [r["condition"] for r in contexts],
            "top_candidates": [{"policy_id": self.policies[int(i)]["policy_id"], "score": float(scores[i])} for i in order[:5]]}
        return result

    def batch(self, rows, scores):
        if len(rows) != len(scores):
            raise ValueError("Score/input length mismatch")
        return [self.apply(r, s) for r, s in zip(rows, scores)]


def output_record(row, prediction, policy, non_disposal_probability, correctness_probability,
                  threshold, model_version, calibration_version):
    reasons = list(prediction["review_reasons"])
    label = prediction["decision_label"]
    if label == "폐기" and (non_disposal_probability is None or non_disposal_probability > threshold):
        reasons.append("non_disposal_risk_above_operating_threshold")
        label = None
    parts = decision_parts(label) if label is not None else {"decision": None, "target_retention": None}
    evidence = {"policy_id": policy["policy_id"], "task_name": policy["task_name"],
        "source_quote": policy["original_cells"]["4"], "retention_quote": policy["original_cells"]["3"],
        "source": policy["source"], "applicability_conditions": prediction["applicability_conditions"],
        "decision_rule_id": prediction["rule_id"], "expert_verified": False}
    m = row["metadata"]
    calculation = {"production_year": m["production_year"], "policy_years": policy["retention"]["years"],
        "current_retention_years": m["retention_years"], "metadata_expiry_year": m["expiry_year"],
        "evaluation_year": prediction.get("evaluation_year", 2026)}
    rationale = f"검색 후보 {policy['policy_id']} '{policy['task_name']}', 정책 보존기간 {policy['retention']['label']}. "
    rationale += "확인 필요: " + ", ".join(reasons) if reasons else "메타데이터와 기존 적용 규칙에 따른 연구용 추천이다."
    return {"schema_version": "2.0", "record_id": row["record_id"], "metadata": m, **parts,
        "raw_decision": prediction["raw_decision"], "evidence": [evidence],
        "evidence_status": "unresolved" if reasons else "unverified_policy_candidate",
        "rationale": rationale, "calculation": calculation,
        "confidence": {"decision_probability": correctness_probability if label is not None else None,
            "non_disposal_probability": non_disposal_probability,
            "evidence_match_score": prediction["score"], "evidence_probability": None,
            "calibration_status": "provisional" if calibration_version else "not_calibrated",
            "calibration_version": calibration_version,
            "reliability_label": "검토 필요" if reasons else "주의"},
        "review_required": bool(reasons), "review_reasons": reasons,
        "limitations": ["정책 근거는 전문가 미검수", "보류·감사·업무상 필요 사유는 6개 입력으로 확인되지 않음",
                       "연도 단위 기산 가정; 실제 폐기 승인 결과가 아님"],
        "top_candidates": prediction["top_candidates"], "model_version": model_version,
        "policy_version": "university-common-2024"}
