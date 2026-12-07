from __future__ import annotations

import json
import re
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

from .common import INPUT_FIELDS, clean, sha256, write_json, write_jsonl
from .exports import add_table
from .refinement import read_jsonl

METADATA_COLUMNS = dict(zip(INPUT_FIELDS, ("생산부서", "생산연도", "기존보존기간", "만료연도", "제목", "권수")))
EDITABLE = ("검수상태", "검수정책ID", "적용규칙", "확인조건", "검수메모")
FIELDS = ["record_id", *METADATA_COLUMNS.values(), *EDITABLE]
STATUSES = ("미검수", "근거확인", "조건부", "근거부족", "별도준칙필요")
RULES = (None, "RESET_TO_LONGER_POLICY_RETENTION", "EXPIRED_DISPOSAL_CANDIDATE", "EXTERNAL_CONTEXT_REQUIRED")


def export_blind_review(path: Path, records, policies, split):
    wb = Workbook()
    wb.remove(wb.active)
    add_table(wb, "읽어주세요", [{"항목": key, "안내": value} for key, value in (
        ("목적", f"{split} 근거 독립 검수 준비. 입력 메타데이터와 전체 정책 원문만 제공합니다. 검수 결과는 아직 없습니다."),
        ("판단", "제목·부서와 정책 적용 범위로 근거를 선택합니다. 알려진 최종 결정을 정당화하는 정책을 억지로 선택하지 않습니다."),
        ("독립성", "심의회 결정, 기존 사람 의견, 자동 후보·점수는 제공하지 않습니다. 다른 결과 파일을 참고했다면 blind review로 신고하지 않습니다."),
        ("작성", "독립근거검수의 노란 열을 편집합니다. 정책 ID는 세미콜론으로 구분합니다. 미확인 조건·자료 부족은 명시합니다. 메타데이터는 수정하지 않습니다."),
        ("상태", "근거확인: 정책 적용을 확인함. 조건부: 원본 여부·업무 범위 등 미확인. 근거부족/별도준칙필요: 추가 자료 필요."),
        ("규칙", "적용규칙은 선택 항목입니다. RESET_TO_LONGER_POLICY_RETENTION / EXPIRED_DISPOSAL_CANDIDATE / EXTERNAL_CONTEXT_REQUIRED."),
        ("구분", "정책 ID의 관련성 확인과 실제 폐기 가능성 확인은 다릅니다. 미확인 원본 여부·보류 사유·예외를 추정하지 않습니다."),
        ("보존", "별도 이름으로 저장합니다. AI 검토는 독립 전문가 정답으로 취급하지 않습니다. 제출 시 검수자와 검수 유형을 기록합니다."),
        ("평가", "test 검수 결과는 모델·규칙·임계값 조정에 사용하지 않습니다. 같은 family는 이미 하나의 split에만 배정되어 있습니다."),
    )])
    rows = [{"record_id": r["record_id"], **{column: r["metadata"][field] for field, column in METADATA_COLUMNS.items()},
             "검수상태": "미검수", "검수정책ID": "", "적용규칙": "", "확인조건": "", "검수메모": ""} for r in records]
    ws = add_table(wb, "독립근거검수", rows, FIELDS, set(EDITABLE))
    ws.data_validations.dataValidation.clear()
    validation = DataValidation(type="list", formula1='"' + ",".join(STATUSES) + '"', allow_blank=False)
    validation.showErrorMessage = True
    validation.errorStyle = "stop"
    validation.error = "검수 상태 목록에서 선택하세요."
    ws.add_data_validation(validation)
    validation.add(f"H2:H{len(rows)+1}")
    add_table(wb, "전체정책원문", [{"정책ID": p["policy_id"], "업무명": p["task_name"], "보존기간": p["retention"]["label"],
              "업무설명원문": p["original_cells"]["4"], "예시원문": p["original_cells"].get("5", ""), "비고": p["notes"],
              "원문위치": json.dumps(p["source"], ensure_ascii=False), "정책품질플래그": ";".join(p["quality_flags"])} for p in policies])
    wb.save(path)
    wb.close()


def import_independent_review(workbook: Path, run: Path, split: str, output: Path,
                              reviewer: str, reviewer_type: str, attest_blind: bool = False):
    run, output = run.resolve(), output.resolve()
    if split not in ("validation", "test") or reviewer_type not in ("human_expert", "human_reviewer", "ai_assistant") or not reviewer.strip():
        raise ValueError("Specify evaluation split and valid reviewer provenance")
    if output.is_relative_to(run):
        raise ValueError("Keep imported reviews outside the frozen split snapshot")
    if output.exists() or output.with_suffix(".summary.json").exists():
        raise FileExistsError("Review output already exists")
    manifest = json.loads((run / "manifest.json").read_text())
    for name in (f"{split}_inputs.jsonl", "policy_catalog.jsonl"):
        if sha256(run / name) != manifest["outputs_sha256"][name]:
            raise ValueError("Frozen reference artifact changed")
    expected = {r["record_id"]: r for r in read_jsonl(run / f"{split}_inputs.jsonl")}
    policies = {p["policy_id"]: p for p in read_jsonl(run / "policy_catalog.jsonl")}
    wb = load_workbook(workbook, read_only=True, data_only=False)
    seen, imported = set(), []
    workbook_hash = sha256(workbook)
    try:
        stream = wb["독립근거검수"].iter_rows(values_only=True)
        if list(next(stream)) != FIELDS:
            raise ValueError("Independent review headers changed")
        for values in stream:
            row = dict(zip(FIELDS, values))
            rid = clean(row["record_id"])
            if rid not in expected or rid in seen:
                raise ValueError("Unknown or duplicate record ID")
            seen.add(rid)
            for field, column in METADATA_COLUMNS.items():
                if clean(row[column]) != clean(expected[rid]["metadata"][field]):
                    raise ValueError(f"Metadata changed: {rid}: {column}")
            status = clean(row["검수상태"])
            if status not in STATUSES:
                raise ValueError("Unknown independent review status")
            if status == "미검수":
                if any(clean(row[key]) for key in EDITABLE[1:]):
                    raise ValueError("Review fields populated but status is unreviewed")
                continue
            ids = [p.strip() for p in re.split(r"[;,\n]", clean(row["검수정책ID"])) if p.strip()]
            rule = clean(row["적용규칙"]) or None
            condition, note = clean(row["확인조건"]), clean(row["검수메모"])
            if len(ids) != len(set(ids)) or set(ids) - set(policies):
                raise ValueError("Unknown or duplicate policy IDs")
            if rule not in RULES or not note:
                raise ValueError("Valid application rule and nonempty review note required")
            if status in ("근거확인", "조건부") and not ids:
                raise ValueError("Confirmed/conditional review requires policy IDs")
            if status == "조건부" and not condition:
                raise ValueError("Conditional review requires the missing condition")
            imported.append({"record_id": rid, "split": split, "review_status": status, "reviewed_policy_ids": ids,
                "rule_id": rule, "conditions": condition, "note": note,
                "reviewer": reviewer, "reviewer_type_declared": reviewer_type, "blind_review_attested": attest_blind,
                "eligible_for_policy_evaluation": status == "근거확인" and reviewer_type == "human_expert" and attest_blind,
                "eligible_for_training": False, "review_provenance_independently_verified": False,
                "decision_probability": None, "source_review_sha256": workbook_hash,
                "source_split_manifest_sha256": sha256(run / "manifest.json"),
                "policy_evidence": [{"policy_id": pid, "description_quote": policies[pid]["original_cells"]["4"],
                                     "source": policies[pid]["source"]} for pid in ids]})
        if seen != set(expected):
            raise ValueError("Review workbook must retain every split row, including unreviewed ones")
    finally:
        wb.close()
    summary = {"split": split, "expected_records": len(expected), "reviewed_count": len(imported),
               "policy_evaluation_candidates": sum(r["eligible_for_policy_evaluation"] for r in imported),
               "training_candidates": 0,
               "note": "Reviewer type and blindness are submitter attestations, not automatically verified credentials or semantic correctness. Conditional/missing evidence remains unresolved."}
    write_jsonl(output, imported)
    write_json(output.with_suffix(".summary.json"), summary)
    return summary
