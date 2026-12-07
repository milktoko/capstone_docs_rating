# Vendored from projects/disclosure/disclosure_v10/evidence_contract.py (sha256 deb9f95a0050786e5ded2d4539a2dc9f7a3a691eb39cb66af137b74d45284daf).
# Only change: case_evaluation_status may be "web_upload".
"""Deterministic, source-grounded explanations independent of the decision model.

This module neither fits a model nor reads targets.  A cited criterion is always
an applicability candidate.  Exact text matching proves the citation, not the
criterion's applicability to a document whose body is unavailable.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "disclosure_evidence_v10.1"
GUARDRAIL_SCHEMA_VERSION = "disclosure_evidence_v10.2"
GUARDRAIL_EXCLUDED_IDS = {"JBNU-9-1-1-7", "JBNU-9-1-6-6"}
INPUT_FIELDS = ("title", "folder_title", "department", "electronic_status")
DECISIONS = {0: "공개", 1: "검토 필요", 2: "비공개"}
SUPERVISION_KINDS = {
    "none_retrieval_only", "historical_reason_code", "weak_pseudo_label",
    "historical_case_retrieval", "hybrid_historical_and_retrieval",
}
SCORE_MEANING = (
    "과거 명확한 공개·비공개 라벨에 보정한 비공개 방향 참고 점수이며, "
    "현재 문서의 법적 판단 확률이나 검토 필요의 확률이 아님"
)
CHECKS = [
    "본문과 첨부자료에서 후보 기준에 해당하는 정보가 실제로 존재하는지 확인",
    "후보 기준의 적용 조건, 예외와 현재 적용되는 기준의 유효성을 확인",
    "공개 가능한 부분을 분리할 수 있는지와 최종 공개 범위를 전문가가 확인",
]
NO_EVIDENCE_CHECKS = [
    "제목·철명·부서만으로 적용 가능한 세부기준을 특정하기 어려워 본문과 첨부자료 확인",
    "확인한 내용에 대응하는 세부기준과 예외를 전문가가 직접 대조",
    "공개 가능한 부분을 분리할 수 있는지와 최종 공개 범위를 전문가가 확인",
]


class EvidenceContractError(ValueError):
    """An explanation violated the frozen evidence contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceContractError(message)


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_sha256(value: Any) -> str:
    return text_sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False))


def decision_name(value: Any) -> str:
    if isinstance(value, str):
        _require(value in DECISIONS.values(), "unknown decision")
        return value
    _require(not isinstance(value, bool) and value in DECISIONS, "unknown action")
    return DECISIONS[value]


def inference_view(row: Mapping[str, Any]) -> dict[str, Any]:
    """Project an input-only row; target-bearing rows are rejected, not filtered.

    Existing input files also contain production_date.  It may be present in the
    raw input object but is deliberately omitted from this stage's input view.
    """
    _require(set(row) == {"record_id", "metadata"}, "input row contains non-input fields")
    _require(isinstance(row["record_id"], str) and bool(row["record_id"]), "invalid record_id")
    metadata = row["metadata"]
    _require(isinstance(metadata, Mapping), "metadata is not a mapping")
    _require(set(metadata) <= set(INPUT_FIELDS) | {"production_date"}, "forbidden metadata field")
    out = {"record_id": row["record_id"], "metadata": {}}
    for field in INPUT_FIELDS:
        value = metadata.get(field, "")
        _require(value is None or isinstance(value, (str, int, float, bool)), "non-scalar metadata")
        if isinstance(value, float):
            _require(math.isfinite(value), "non-finite metadata")
        out["metadata"][field] = "" if value is None else str(value)
    return out


def validate_inference_view(query: Mapping[str, Any]) -> None:
    _require(dict(query) == inference_view(query), "query is not the canonical metadata-only view")


def _span_quote(fragment: Mapping[str, Any], text: str,
                paragraphs: Mapping[str, Mapping[str, Any]]) -> str:
    spans = fragment.get("source_spans", [])
    _require(bool(spans), "citation has no source span")
    pieces = []
    for span in spans:
        start, end = span.get("global_start"), span.get("global_end")
        _require(type(start) is int and type(end) is int, "global span offsets must be integers")
        _require(0 <= start < end <= len(text), "global span out of range")
        piece = text[start:end]
        if paragraphs:
            pid = span.get("paragraph_id")
            _require(pid in paragraphs, "unknown source paragraph")
            paragraph = paragraphs[pid]
            local_start, local_end = span.get("start"), span.get("end")
            _require(type(local_start) is int and type(local_end) is int, "local offsets must be integers")
            _require(0 <= local_start < local_end <= len(paragraph["text"]), "local span out of range")
            _require(paragraph["global_start"] + local_start == start and
                     paragraph["global_start"] + local_end == end, "local/global offset mismatch")
            _require(paragraph["text"][local_start:local_end] == piece, "paragraph text mismatch")
            for key in ("paragraph_index", "source_section", "record_offset", "payload_offset"):
                if key in paragraph and key in span:
                    _require(paragraph[key] == span[key], f"source location mismatch: {key}")
        pieces.append(piece)
    quote = "\n".join(pieces)
    _require(fragment.get("exact_quote") == quote, "citation quote differs from exact source spans")
    if "quote_sha256" in fragment:
        _require(fragment["quote_sha256"] == text_sha256(quote), "quote hash mismatch")
    return quote


def validate_inventory(inventory: Mapping[str, Any], text: str,
                       source_bytes: bytes | None = None) -> dict[str, int | bool]:
    """Audit extracted-source citations, including retained context/exceptions."""
    _require(inventory["extracted_text_sha256"] == text_sha256(text), "extracted text hash mismatch")
    if source_bytes is not None:
        _require(inventory["source_document_sha256"] == hashlib.sha256(source_bytes).hexdigest(),
                 "original source document hash mismatch")
    paragraphs = {p["paragraph_id"]: p for p in inventory.get("paragraphs", [])}
    _require(len(paragraphs) == len(inventory.get("paragraphs", [])), "duplicate paragraph ID")
    for paragraph in paragraphs.values():
        start, end = paragraph["global_start"], paragraph["global_end"]
        _require(type(start) is int and type(end) is int and 0 <= start <= end <= len(text),
                 "paragraph offsets out of range")
        _require(paragraph["text"] == text[start:end], "paragraph source mismatch")
    criteria = inventory["criteria"]
    _require(len({c["criterion_id"] for c in criteria}) == len(criteria), "duplicate criterion ID")
    fragments = 0
    for criterion in criteria:
        _span_quote(criterion, text, paragraphs)
        fragments += 1
        codes = criterion.get("reason_codes", [criterion.get("reason_code")])
        _require(bool(codes) and all(type(c) is int and 1 <= c <= 8 for c in codes), "invalid reason code")
        _require(criterion.get("body_evidence_required") is True, "criterion must require body verification")
        _require(criterion.get("applicability") == "candidate_only_unverified", "criterion wrongly asserted applicable")
        contexts = ([criterion["clause_context"]] if criterion.get("clause_context") else [])
        if criterion.get("parent_context"):
            contexts.append(criterion["parent_context"])
        contexts.extend(criterion.get("conditions", []))
        contexts.extend(criterion.get("exceptions", []))
        for context in contexts:
            _span_quote(context, text, paragraphs)
            fragments += 1
    clauses = inventory.get("clauses", [])
    if isinstance(clauses, Mapping):
        clauses = clauses.values()
    for clause in clauses:
        _span_quote(clause, text, paragraphs)
        fragments += 1
    return {"criteria_n": len(criteria), "source_fragments_n": fragments,
            "paragraphs_n": len(paragraphs), "source_document_checked": source_bytes is not None,
            "legal_applicability_verified": False}


def _criterion_map(inventory: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {c["criterion_id"]: c for c in inventory["criteria"]}


def _clause_map(inventory: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    clauses = inventory.get("clauses", [])
    if isinstance(clauses, Mapping):
        clauses = clauses.values()
    return {c["reason_code"]: c for c in clauses}


def _citation(criterion: Mapping[str, Any], inventory: Mapping[str, Any]) -> dict[str, Any]:
    out = {"source_document_sha256": inventory["source_document_sha256"],
           "extracted_text_sha256": inventory["extracted_text_sha256"],
           "exact_quote": criterion["exact_quote"],
           "quote_sha256": criterion.get("quote_sha256", text_sha256(criterion["exact_quote"])),
           "source_spans": copy.deepcopy(criterion["source_spans"]),
           "clause_context": copy.deepcopy(criterion.get("clause_context")),
           "parent_context": copy.deepcopy(criterion.get("parent_context")),
           "conditions": copy.deepcopy(criterion.get("conditions", [])),
           "exceptions": copy.deepcopy(criterion.get("exceptions", []))}
    for key in ("source_document_path", "extracted_text_path"):
        if key in inventory:
            out[key] = inventory[key]
    return out


def make_candidate(criterion_id: str, inventory: Mapping[str, Any], *, method: str,
                   score: float | None, score_meaning: str, supervision_kind: str,
                   supporting_record_ids: Iterable[str] = (),
                   metadata_matches: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Copy a criterion's source, never fabricate a quote or a current-body fact."""
    criteria = _criterion_map(inventory)
    _require(criterion_id in criteria, "unknown criterion ID")
    _require(bool(method) and bool(score_meaning), "candidate score needs method and meaning")
    _require(score is None or math.isfinite(float(score)), "non-finite candidate score")
    _require(supervision_kind in SUPERVISION_KINDS, "unknown supervision kind")
    criterion = criteria[criterion_id]
    return {"criterion_id": criterion_id,
            "reason_codes": copy.deepcopy(criterion.get("reason_codes", [criterion["reason_code"]])),
            "citation": _citation(criterion, inventory),
            "applicability": "candidate_only_unverified",
            "body_evidence_required": True,
            "document_time_status": criterion.get("document_time_status", "undated_reference_not_verified_historical"),
            "polarity": criterion.get("polarity", "non_disclosure_candidate"),
            "researcher_checklist": copy.deepcopy(criterion.get("researcher_checklist", [])),
            "ranking": {"method": method, "score": None if score is None else float(score),
                        "score_meaning": score_meaning, "supervision_kind": supervision_kind},
            "supporting_record_ids": list(dict.fromkeys(supporting_record_ids)),
            "metadata_matches": copy.deepcopy(list(metadata_matches))}


def make_clause_candidate(code: int, inventory: Mapping[str, Any], score: float,
                          threshold: float, model_id: str) -> dict[str, Any]:
    """A selected historical code points to a clause, never to a hidden fact."""
    clauses = _clause_map(inventory)
    _require(type(code) is int and code in clauses, "unknown source clause code")
    score, threshold = float(score), float(threshold)
    _require(math.isfinite(score) and 0 <= score <= 1, "invalid historical code score")
    _require(math.isfinite(threshold) and 0 <= threshold <= 1 and score >= threshold,
             "clause score does not pass selected past threshold")
    _require(isinstance(model_id, str) and bool(model_id), "missing reason model ID")
    clause = clauses[code]
    citation = _citation(clause, inventory)
    # A clause with no inline exception does not establish that no exception
    # exists.  Keep the full contexts of all explicit same-code exceptions.
    citation["same_code_exception_contexts"] = [
        {"criterion_id": c["criterion_id"], "exact_quote": c["exact_quote"],
         "quote_sha256": c.get("quote_sha256", text_sha256(c["exact_quote"])),
         "source_spans": copy.deepcopy(c["source_spans"]),
         "exceptions": copy.deepcopy(c["exceptions"])}
        for c in inventory["criteria"] if code in c.get("reason_codes", [c["reason_code"]])
        and c.get("exceptions")]
    return {"evidence_type": "clause", "clause_id": clause["clause_id"], "reason_code": code,
            "citation": citation, "applicability": "candidate_only_unverified",
            "body_evidence_required": True,
            "detail_status": "clause_candidate_does_not_establish_any_detailed_criterion",
            "researcher_checklist": copy.deepcopy(clause.get("researcher_checklist", [])),
            "selection": {"score": score, "threshold": threshold, "model_id": model_id,
                          "supervision_kind": "historical_reason_code",
                          "score_meaning": "과거 사유 코드 연관 점수이며 본문 정보 존재·법적 적용·세부항목 정확도의 확률이 아님"}}


def _decision_reason(decision: str, has_candidates: bool, has_clauses: bool = False) -> str:
    first = {
        "비공개": "기존 고정 모델의 참고 점수가 비공개 추천 기준을 충족하여 비공개를 추천함.",
        "검토 필요": "기존 고정 모델에서 확정적인 추천을 보류하여 전문가 검토 대상으로 분류함.",
        "공개": "기존 고정 모델의 공개 추천을 유지함.",
    }[decision]
    if has_candidates:
        return (first + " 제시한 세부기준은 메타데이터와 과거 자료로 찾은 적용 후보임. "
                "현재 본문에서 해당 정보의 존재와 적용 조건·예외를 확인한 것은 아니므로 전문가 확인이 필요함.")
    if has_clauses:
        return (first + " 과거 사유 코드 모델이 호수 단위의 조건부 근거 후보를 제시했으나 세부기준 항목은 특정하지 못함. "
                "호수 점수로 세부항목의 정확성을 판단할 수 없으며 실제 정보의 존재·조건·예외는 본문 확인이 필요함.")
    return (first + " 메타데이터만으로 뒷받침할 세부기준을 특정하지 못해 근거 부족으로 표시함. "
            "이는 공개 가능 또는 비공개 사유 부재를 뜻하지 않으며 본문 확인이 필요함.")


def _case_explanations(candidates: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    labels = {"title": "제목", "folder_title": "철명", "department": "부서", "electronic_status": "전자 여부"}
    explanations = []
    for candidate in candidates:
        # These quotations describe observed metadata, never inferred body text.
        cues = list(dict.fromkeys(
            f"{labels[m['field']]}의 «{m['text']}»" for m in candidate["metadata_matches"]))
        observed = (", ".join(cues) + " 표현을 바탕으로") if cues else "허용된 메타데이터의 검색 결과를 바탕으로"
        codes = "·".join(str(code) for code in candidate["reason_codes"])
        reason = (f"{observed} 제9조제1항 제{codes}호 세부기준 {candidate['criterion_id']}를 적용 후보로 제시함. "
                  "실제 정보의 존재와 해당 조건·예외의 충족 여부는 본문 확인이 필요함.")
        explanations.append({"criterion_id": candidate["criterion_id"], "reason": reason,
                             "verification_checklist": list(dict.fromkeys(
                                 list(candidate.get("researcher_checklist", [])) + CHECKS))})
    return explanations


def _clause_explanations(clauses: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"clause_id": clause["clause_id"], "reason_code": clause["reason_code"],
             "reason": (f"메타데이터를 입력한 과거 사유 코드 모델의 점수가 과거 개발 자료에서 정한 기준을 통과하여 "
                        f"제9조제1항 제{clause['reason_code']}호 총칙을 조건부 검토 후보로 제시함. "
                        "이 호수 후보만으로 개별 세부항목을 특정하거나 현재 본문에 해당 정보가 있다고 판단할 수 없음."),
             "verification_checklist": list(dict.fromkeys(
                 list(clause.get("researcher_checklist", [])) + CHECKS))} for clause in clauses]


def _validate_evidence_provenance(provenance: Mapping[str, Any]) -> None:
    if not provenance:
        return
    _require(provenance.get("status") == "posthoc_guardrail_after_test_inspection", "guardrail status must disclose posthoc selection")
    for key in ("protocol_addendum_sha256", "reason_model_sha256", "reason_selection_sha256"):
        value = provenance.get(key)
        _require(isinstance(value, str) and len(value) == 64 and
                 all(c in "0123456789abcdef" for c in value), f"invalid guardrail provenance: {key}")


def _validate_baseline_provenance(provenance: Mapping[str, Any]) -> None:
    required = {"model_id", "seed", "prediction_artifact_sha256", "case_evaluation_status"}
    _require(required <= set(provenance), "baseline provenance incomplete")
    _require(provenance["model_id"] == "v8.anchor_department", "unapproved baseline model")
    _require(provenance["seed"] == 20261116, "unapproved baseline seed")
    _require(isinstance(provenance["prediction_artifact_sha256"], str) and
             len(provenance["prediction_artifact_sha256"]) == 64 and
             all(c in "0123456789abcdef" for c in provenance["prediction_artifact_sha256"]),
             "invalid baseline artifact hash")
    _require(provenance["case_evaluation_status"] in {
        "heldout_2024", "historical_retrospective_or_in_sample", "web_upload"}, "unknown evaluation status")


def _validate_reason_code_predictions(predictions: Iterable[Mapping[str, Any]]) -> None:
    codes = []
    for prediction in predictions:
        _require(set(prediction) == {"reason_code", "score", "score_meaning", "supervision_kind"},
                 "reason prediction contains forbidden/free-form fields")
        code = prediction["reason_code"]
        _require(type(code) is int and 1 <= code <= 8, "invalid predicted reason code")
        _require(math.isfinite(float(prediction["score"])), "non-finite reason score")
        _require(bool(prediction["score_meaning"]), "missing reason score meaning")
        _require(prediction["supervision_kind"] in SUPERVISION_KINDS, "unknown reason supervision kind")
        codes.append(code)
    _require(len(codes) == len(set(codes)), "duplicate predicted reason code")


def render_evidence_record(query: Mapping[str, Any], baseline_decision: Any,
                           reference_score: float, candidates: Iterable[Mapping[str, Any]], *,
                           baseline_provenance: Mapping[str, Any],
                           reason_code_predictions: Iterable[Mapping[str, Any]] = (),
                           reason_code_evidence: Iterable[Mapping[str, Any]] = (),
                           evidence_provenance: Mapping[str, Any] | None = None) -> dict[str, Any]:
    validate_inference_view(query)
    decision = decision_name(baseline_decision)
    score = float(reference_score)
    _require(math.isfinite(score) and 0 <= score <= 1, "invalid baseline reference score")
    _validate_baseline_provenance(baseline_provenance)
    candidates = copy.deepcopy(list(candidates))
    predictions = copy.deepcopy(list(reason_code_predictions))
    clauses = copy.deepcopy(list(reason_code_evidence))
    evidence_provenance = copy.deepcopy(dict(evidence_provenance or {}))
    _validate_evidence_provenance(evidence_provenance)
    _validate_reason_code_predictions(predictions)
    _require(not clauses or bool(evidence_provenance), "clause fallback requires declared guardrail provenance")
    if evidence_provenance:
        selected_codes = {c["reason_code"] for c in clauses}
        _require(all(set(c["reason_codes"]) <= selected_codes for c in candidates),
                 "fine candidate bypassed selected reason-code gate")
        _require(not ({c["criterion_id"] for c in candidates} & GUARDRAIL_EXCLUDED_IDS),
                 "generic residual criterion must not masquerade as a detailed match")
    checks = list(CHECKS if candidates or clauses else NO_EVIDENCE_CHECKS)
    for candidate in candidates + clauses:
        for check in candidate.get("researcher_checklist", []):
            if check not in checks:
                checks.append(check)
    status = "detailed_candidate_available" if candidates else "coarse_candidate_only" if clauses else "insufficient_evidence"
    return {"schema_version": GUARDRAIL_SCHEMA_VERSION if evidence_provenance else SCHEMA_VERSION,
            "record_id": query["record_id"],
            "metadata": copy.deepcopy(query["metadata"]),
            "decision": decision, "nonpublic_reference_score": score,
            "score_meaning": SCORE_MEANING,
            "baseline_provenance": copy.deepcopy(dict(baseline_provenance)),
            "evidence_status": status,
            "reason": _decision_reason(decision, bool(candidates), bool(clauses)),
            "criteria_evidence": candidates, "reason_code_predictions": predictions,
            "reason_code_evidence": clauses, "evidence_provenance": evidence_provenance,
            "case_explanations": _case_explanations(candidates),
            "clause_explanations": _clause_explanations(clauses),
            "evidence_relationship": "기준 후보는 전문가 검토 자료이며 기존 결정 모델의 내부 원인이나 현재 문서의 확정된 법적 근거를 증명하지 않음",
            "expert_checks": checks, "body_observed": False,
            "expert_final_decision_required": True, "query_reference_used_in_reason": False,
            "inference_input_sha256": canonical_sha256(query),
            "evidence_limitation": "세부기준 후보의 실제 적용 여부와 사람의 수용성은 검증되지 않음"}


def validate_candidate(candidate: Mapping[str, Any], query: Mapping[str, Any],
                       inventory: Mapping[str, Any], allowed_train_ids: set[str]) -> None:
    criteria = _criterion_map(inventory)
    cid = candidate.get("criterion_id")
    _require(cid in criteria, "unknown candidate criterion")
    criterion = criteria[cid]
    expected = make_candidate(cid, inventory, **candidate["ranking"],
                              supporting_record_ids=candidate["supporting_record_ids"],
                              metadata_matches=candidate["metadata_matches"])
    _require(dict(candidate) == expected, "candidate contains invented/mutated source or fields")
    references = set(candidate["supporting_record_ids"])
    _require(references <= allowed_train_ids, "historical evidence uses a non-training record")
    _require(query["record_id"] not in references, "query cites its own target as evidence")
    _require(candidate["citation"] == _citation(criterion, inventory), "citation differs from inventory")
    for match in candidate["metadata_matches"]:
        _require(set(match) == {"field", "start", "end", "text"}, "metadata cue has extra fields")
        field, start, end = match["field"], match["start"], match["end"]
        _require(field in INPUT_FIELDS, "cue uses forbidden input field")
        _require(type(start) is int and type(end) is int and
                 0 <= start < end <= len(query["metadata"][field]), "metadata cue span invalid")
        _require(query["metadata"][field][start:end] == match["text"], "metadata cue not observed")
        source_context = criterion["exact_quote"]
        if criterion.get("parent_context"):
            source_context += "\n" + criterion["parent_context"]["exact_quote"]
        _require(match["text"] in source_context, "metadata cue does not occur in the cited criterion context")


def validate_clause_candidate(candidate: Mapping[str, Any], inventory: Mapping[str, Any]) -> None:
    selection = candidate["selection"]
    expected = make_clause_candidate(candidate["reason_code"], inventory, selection["score"],
                                     selection["threshold"], selection["model_id"])
    _require(dict(candidate) == expected, "clause source/context/score metadata was mutated")


def validate_outputs(records: Iterable[Mapping[str, Any]], queries: Iterable[Mapping[str, Any]],
                     baseline_by_id: Mapping[str, Mapping[str, Any]],
                     inventory: Mapping[str, Any], text: str,
                     allowed_train_ids: Iterable[str], *,
                     expected_evidence_provenance: Mapping[str, Any] | None = None,
                     expected_reason_code_predictions: Mapping[str, Any] | None = None,
                     expected_reason_thresholds: Mapping[str | int, float | None] | None = None,
                     expected_reason_model_id: str | None = None) -> dict[str, Any]:
    """Validate serialized outputs; the caller supplies independent baseline rows."""
    inventory_audit = validate_inventory(inventory, text)
    query_list = list(queries)
    query_by_id = {q["record_id"]: q for q in query_list}
    _require(len(query_by_id) == len(query_list), "duplicate query ID")
    _require(set(query_by_id) == set(baseline_by_id), "query/baseline record population differs")
    allowed = set(allowed_train_ids)
    seen, stats, statuses = set(), Counter(), Counter()
    for record in records:
        rid = record["record_id"]
        _require(rid in query_by_id and rid not in seen, "unknown/duplicate output record")
        seen.add(rid)
        query, baseline = query_by_id[rid], baseline_by_id[rid]
        validate_inference_view(query)
        candidates = record["criteria_evidence"]
        _require(len({c["criterion_id"] for c in candidates}) == len(candidates), "duplicate criterion candidate")
        for candidate in candidates:
            validate_candidate(candidate, query, inventory, allowed)
            stats["citations_n"] += 1
            stats["metadata_cues_n"] += len(candidate["metadata_matches"])
            stats["historical_references_n"] += len(candidate["supporting_record_ids"])
        clauses = record.get("reason_code_evidence", [])
        _require(len({c["reason_code"] for c in clauses}) == len(clauses), "duplicate clause evidence")
        for clause in clauses:
            validate_clause_candidate(clause, inventory)
            stats["clause_citations_n"] += 1
        evidence_provenance = record.get("evidence_provenance", {})
        if evidence_provenance:
            _require(expected_evidence_provenance is not None and expected_reason_code_predictions is not None
                     and expected_reason_thresholds is not None and expected_reason_model_id is not None,
                     "guardrail audit needs independently pinned provenance, predictions, thresholds and model ID")
            _require(evidence_provenance == expected_evidence_provenance, "guardrail provenance differs from pinned artifacts")
            _require(record["reason_code_predictions"] == expected_reason_code_predictions[rid],
                     "output reason predictions differ from saved model predictions")
            threshold_by_code = {int(c): t for c, t in expected_reason_thresholds.items()}
            score_by_code = {p["reason_code"]: p["score"] for p in record["reason_code_predictions"]}
            eligible_codes = {c for c, t in threshold_by_code.items()
                              if t is not None and c in score_by_code and score_by_code[c] >= t}
            _require({c["reason_code"] for c in clauses} == eligible_codes,
                     "clause evidence does not match frozen score thresholds")
            for clause in clauses:
                code, selection = clause["reason_code"], clause["selection"]
                _require(selection["score"] == score_by_code[code] and
                         selection["threshold"] == threshold_by_code[code] and
                         selection["model_id"] == expected_reason_model_id,
                         "clause confidence/threshold/model ID differs from independent reference")
        elif expected_evidence_provenance:
            _require(False, "guardrail provenance missing from output")
        expected = render_evidence_record(
            query, baseline["decision"], baseline["reference_score"], candidates,
            baseline_provenance=baseline["baseline_provenance"],
            reason_code_predictions=record["reason_code_predictions"], reason_code_evidence=clauses,
            evidence_provenance=evidence_provenance)
        _require(dict(record) == expected, f"output changed frozen decision/score/template/input: {rid}")
        stats["records_n"] += 1
        stats["candidate_records_n" if candidates else "coarse_only_records_n" if clauses else "insufficient_evidence_records_n"] += 1
        stats["any_evidence_records_n"] += bool(candidates or clauses)
        statuses[record["baseline_provenance"]["case_evaluation_status"]] += 1
    _require(seen == set(query_by_id), "missing output cases")
    n = stats["records_n"]
    return {**dict(stats), "inventory_audit": inventory_audit,
            "output_population_matches": True, "decision_unchanged_n": n,
            "reference_score_unchanged_n": n, "source_exact_match_n": stats["citations_n"] + stats["clause_citations_n"],
            "template_conformant_n": n, "inference_input_allowlist_pass_n": n,
            "evaluation_status_counts": dict(statuses),
            "output_coverage": 1.0 if n else None,
            "candidate_coverage": stats["candidate_records_n"] / n if n else None,
            "detailed_candidate_coverage": stats["candidate_records_n"] / n if n else None,
            "coarse_only_fraction": stats["coarse_only_records_n"] / n if n else None,
            "any_evidence_coverage": stats["any_evidence_records_n"] / n if n else None,
            "abstention_fraction": stats["insufficient_evidence_records_n"] / n if n else None,
            "current_body_assertions_in_template_n": 0,
            "legal_applicability_accuracy": None, "expert_acceptance": None,
            "limitation": "Contract/source checks do not establish correct legal applicability or human usefulness."}


def validate_stage_roles(*, fit_ids: Iterable[str], allowed_fit_ids: Iterable[str],
                         selection_ids: Iterable[str], allowed_selection_ids: Iterable[str],
                         threshold_ids: Iterable[str], allowed_threshold_ids: Iterable[str],
                         heldout_ids: Iterable[str], generation_target_ids: Iterable[str] = ()) -> dict[str, Any]:
    """Check actual recorded ID sets; caller obtains them from independent receipts.

    Retrospective output cases can overlap fit IDs.  Only the explicitly held-out
    evaluation population must be excluded from every learning/selection stage.
    """
    heldout = set(heldout_ids)
    sets = {"fit": (set(fit_ids), set(allowed_fit_ids)),
            "selection": (set(selection_ids), set(allowed_selection_ids)),
            "threshold": (set(threshold_ids), set(allowed_threshold_ids))}
    out = {}
    for stage, (used, allowed) in sets.items():
        _require(used <= allowed, f"{stage} used disallowed records")
        _require(not (used & heldout), f"{stage} used heldout records")
        out[stage + "_n"] = len(used)
    _require(not set(generation_target_ids), "generation read query targets")
    return {**out, "heldout_n": len(heldout), "heldout_learning_overlap_n": 0,
            "generation_target_records_n": 0,
            "scope": "Recorded input IDs; combine with generation code and file-read audit."}
