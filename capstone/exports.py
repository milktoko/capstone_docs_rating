from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .common import write_csv

STATUS_NAMES = {
    "candidate_supported": "정책 후보 있음 · 미검수",
    "ambiguous": "후보·적용 조건 모호",
    "policy_conflict": "정답과 관련 정책 충돌 후보",
    "insufficient_evidence": "매칭 근거 부족",
    "needs_external_context": "추가 맥락 필요",
    "scope_gap": "별도 준칙 필요",
}
REVIEW_COLUMNS = [
    "record_id", "엑셀행", "심의회정답_수정금지", "제목", "생산부서", "생산연도", "기존보존기간", "만료연도", "권수",
    "근거상태", "제안정책ID", "제안적용규칙", "최상위후보명", "후보보존기간", "매칭점수_확률아님", "후보점수차",
    "정책기간원문", "정책업무설명원문", "후보설명", "검토플래그", "후보수_전체", "후보수_정답제약후",
    "검수상태", "검수정책ID", "검수적용규칙", "검수메모"
]
EDITABLE = {"검수상태", "검수정책ID", "검수적용규칙", "검수메모"}


def review_rows(records: list[dict], annotations: list[dict]) -> list[dict]:
    by_id = {r["record_id"]: r for r in records}
    result = []
    for a in annotations:
        r, m = by_id[a["record_id"]], a["metadata"]
        top = a["candidates"][0] if a["candidates"] else {}
        result.append(dict(zip(REVIEW_COLUMNS, [
            r["record_id"], r["source"]["row"], a["decision_gt"], m["title"], m["department"], m["production_year"],
            m["retention_years"], m["expiry_year"], m["volumes"], STATUS_NAMES[a["evidence_status"]],
            ";".join(a["proposed_policy_ids"]), a["decision_rule_id"], top.get("task_name"), top.get("retention"),
            a["confidence"]["match_score"], a["confidence"]["score_margin"], top.get("retention_quote"),
            top.get("description_quote"), a["rationale"], ";".join(a["flags"]),
            a["candidate_count_before"], a["candidate_count_after"], "미검수", "", "", ""
        ])))
    return result


def add_table(wb: Workbook, name: str, rows: list[dict], fields: list[str] | None = None, editable: set | None = None):
    ws = wb.create_sheet(name)
    fields = fields or (list(rows[0]) if rows else ["결과"])
    ws.append(fields)
    for row in rows:
        ws.append([row.get(key) for key in fields])
    ws.freeze_panes = "D2" if name == "파일럿검수" else "A2"
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 32
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor="17365D")
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for col, field in enumerate(fields, 1):
        width = 19
        if any(word in field for word in ("설명", "원문", "메모", "사유", "제목", "플래그")):
            width = 52
        elif "ID" in field or "규칙" in field:
            width = 34
        ws.column_dimensions[get_column_letter(col)].width = width
    for row in ws.iter_rows(min_row=2):
        ws.row_dimensions[row[0].row].height = 54 if name == "파일럿검수" else 40
        for cell in row:
            # Explicit string type also prevents formula injection in XLSX.
            if isinstance(cell.value, str):
                cell.data_type = "s"
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if editable and fields[cell.column - 1] in editable:
                cell.protection = Protection(locked=False)
                cell.fill = PatternFill("solid", fgColor="FFF2CC")
    if editable:
        ws.protection.sheet = True
        ws.protection.autoFilter = False
        validation = DataValidation(type="list", formula1='"미검수,승인,수정,반려,추가근거필요"', allow_blank=False)
        validation.errorTitle = "검수상태 확인"
        validation.error = "목록에 있는 검수상태를 선택하세요."
        validation.showErrorMessage = True
        validation.errorStyle = "stop"
        ws.add_data_validation(validation)
        column = get_column_letter(fields.index("검수상태") + 1)
        validation.add(f"{column}2:{column}{len(rows) + 1}")
    return ws


def export_review(path: Path, records: list[dict], annotations: list[dict], policies: list[dict], baselines: dict,
                  review_sheet: str = "파일럿검수", extra_tables: dict | None = None) -> None:
    wb = Workbook()
    wb.remove(wb.active)
    add_table(wb, "읽어주세요", [{"항목": k, "안내": v} for k, v in [
        ("목적", f"정답은 심의회 의견으로 고정합니다. {len(annotations):,}건의 정책 근거 후보를 검수하는 표입니다."),
        ("신뢰도", "매칭점수는 어휘 유사도이며 정답 확률이 아닙니다. 모든 후보는 미검증입니다. 모델 학습·확률 보정은 아직 수행하지 않았습니다."),
        ("입력", "모델 입력은 생산부서·생산연도·보존기간·만료연도·제목·권수입니다. I/K열은 기본 라벨러에서 사용하지 않습니다."),
        ("편집", f"{review_sheet} 시트의 노란 검수상태/정책ID/적용규칙/메모 열을 편집합니다. 정답은 변경하지 않습니다. 별도 파일명으로 저장하세요."),
        ("후보", "제안정책ID가 비어 있으면 근거가 미확정입니다. 최상위후보명은 검색 결과일 뿐 정답 라벨이 아닙니다."),
        ("다중 근거", "검수정책ID에 여러 정책을 입력할 때 세미콜론(;)으로 구분합니다. 존재하는 정책 ID만 사용하세요."),
        ("승인", "제안 근거가 타당하면 승인. 정책/규칙을 바꾸면 수정 후 검수정책ID와 검수적용규칙을 기재합니다. 추가근거필요/반려도 가능합니다."),
        ("규칙", "RESET_TO_LONGER_POLICY_RETENTION / EXPIRED_DISPOSAL_CANDIDATE. 보류·동일기간 재책정은 현재 규칙만으로 확정하지 않습니다."),
        ("폐기", "기간 경과는 업무상 불필요성이나 예외 부재를 증명하지 않습니다. 이 표는 실제 폐기 승인서가 아닙니다."),
        ("원문", "정책카탈로그 및 후보상세에 원문·위치가 있습니다. 표의 연번은 법률 조문 번호가 아닙니다."),
        ("기존평가", "별도 시트의 처리과/전문요원 의견은 선택적 검토 자료이며 최종 결정의 사유로 자동 간주하지 않습니다."),
        ("평가 분리", "파일럿에서 검수·튜닝한 기록과 같은 family group은 추후 train에만 배정합니다. 아직 train/val/test 분할을 수행하지 않았습니다."),
    ]])
    rows = review_rows(records, annotations)
    add_table(wb, review_sheet, rows, REVIEW_COLUMNS, EDITABLE)
    for name, extra_rows in (extra_tables or {}).items():
        add_table(wb, name, extra_rows)
    candidate_rows = []
    for a in annotations:
        for category, candidates in (("정답제약후", a["candidates"]), ("전체정책진단", a["unconstrained_audit_candidates"])):
            for rank, c in enumerate(candidates, 1):
                source = c["source"]
                candidate_rows.append({"record_id": a["record_id"], "검색구분": category, "순위": rank,
                                       "정책ID": c["policy_id"], "업무명": c["task_name"], "보존기간": c["retention"],
                                       "점수_확률아님": c["match_score"], "정답조건적합": c["decision_compatible"],
                                       "업무설명원문": c["description_quote"], "정책기간원문": c["retention_quote"],
                                       "원문위치": f"{source['section_xml']} / table0={source['table_index_zero_based']} / row1={source['table_row_one_based']}"})
    add_table(wb, "후보상세", candidate_rows)
    add_table(wb, "정책카탈로그", [{"정책ID": p["policy_id"], "구분": p["scope"], "연번": p["ordinal"],
                                    "소기능": p["function"], "업무명": p["task_name"], "보존기간": p["retention"]["label"],
                                    "업무설명원문": p["original_cells"]["4"], "기록물유형원문": p["original_cells"].get("5", ""),
                                    "비고": p["notes"], "플래그": ";".join(p["quality_flags"])} for p in policies])
    selected = {a["record_id"] for a in annotations}
    add_table(wb, "기존평가_선택참고", [{"record_id": r["record_id"], "처리과의견": r["human_reviews"]["department"]["decision"],
                                      "처리과사유": r["human_reviews"]["department"]["reason"],
                                      "전문요원의견": r["human_reviews"]["specialist"]["decision"],
                                      "전문요원사유": r["human_reviews"]["specialist"]["reason"],
                                      "심의회정답": r["decision_gt"]} for r in records if r["record_id"] in selected])
    add_table(wb, "사람기준성능", [{"평가구분": name, "건수": metric["n"], "Accuracy": metric["accuracy"],
                                   "MacroF1_4클래스": metric["macro_f1"], "비폐기폐기오류건수": metric["dangerous_disposal_count"],
                                   "실제비폐기건수": metric["true_non_disposal_count"], "비폐기폐기오류율": metric["dangerous_disposal_rate"]}
                                  for name, metric in baselines["results"].items()])
    wb.save(path)
    wb.close()
    write_csv(path.with_suffix(".csv"), rows, REVIEW_COLUMNS)


def export_html(path: Path, annotations: list[dict], record_audit: dict, policy_audit: dict, baselines: dict, pilot_manifest: dict) -> None:
    esc = lambda value: html.escape(str(value), quote=True)
    counts = Counter(a["evidence_status"] for a in annotations)
    metrics = "".join(f"<tr><td>{esc(name)}</td><td>{m['n']}</td><td>{m['accuracy']:.2%}</td><td>{m['macro_f1']:.4f}</td><td>{m['dangerous_disposal_count']} / {m['true_non_disposal_count']}</td></tr>" for name, m in baselines["results"].items())
    entries = []
    for a in annotations:
        top = a["candidates"][0] if a["candidates"] else {}
        entries.append(f"<tr data-status='{esc(a['evidence_status'])}'><td>{esc(a['record_id'])}</td><td>{esc(a['decision_gt'])}</td><td>{esc(a['metadata']['title'])}</td><td>{esc(a['metadata']['department'])}</td><td>{esc(STATUS_NAMES[a['evidence_status']])}</td><td>{esc(top.get('policy_id', ''))}<br>{esc(top.get('task_name', ''))}</td><td>{a['confidence']['match_score']:.3f}</td><td><details><summary>근거·조건</summary><p>{esc(a['rationale'])}</p><p>{esc('; '.join(a['flags']))}</p><blockquote>{esc(top.get('description_quote', ''))}</blockquote></details></td></tr>")
    options = "".join(f"<option value='{key}'>{esc(STATUS_NAMES[key])} ({counts[key]})</option>" for key in STATUS_NAMES)
    source = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Capstone 파일럿 검수</title>
<style>body{font-family:system-ui,sans-serif;margin:32px;color:#17283b;background:#f8fafc}h1{font-size:26px}p{line-height:1.7}table{border-collapse:collapse;width:100%;background:white;margin:20px 0}th,td{border:1px solid #dbe2ea;padding:10px;text-align:left;vertical-align:top}th{background:#17365d;color:white;position:sticky;top:0}input,select{padding:10px;margin-right:12px;min-width:220px}.note{padding:16px;background:#fff4ce;border-left:4px solid #b98b00}details{min-width:220px}blockquote{margin:8px;border-left:3px solid #8ca7bc;padding-left:12px}a{color:#075ca8}</style>
<h1>2026 기록물 평가 · 정책 근거 파일럿</h1>
<p>원본 RECORDS건 / 정책 POLICIES개 / 파일럿 PILOT건. 심의회 결정은 고정된 정답입니다.</p>
<p class="note">아직 모델을 학습하지 않았습니다. 아래 점수는 어휘 매칭 점수이며 정답 확률이 아닙니다. 모든 근거는 미검수 상태이고, 후보가 있다는 사실은 정책 적용의 정확성을 보장하지 않습니다.</p>
<p><a href="pilot_review.xlsx">검수용 Excel</a> · <a href="pilot_review.csv">CSV</a> · <a href="baselines.json">성능 원자료</a> · <a href="manifest.json">실행 명세</a></p>
<p>검수는 Excel의 노란 열에서 진행합니다. 이 HTML은 조회용이며 외부 네트워크 요청이나 데이터 업로드를 하지 않습니다.</p>
<p>권수 합계: DETAIL_TOTAL / 현황표: SUMMARY_TOTAL. 정책 요약·상세표 불일치: DISCREPANCIES건. 파일럿 관련 그룹을 제외한 추후 평가 후보: REMAINING.</p>
<h2>사람의 기준 성능</h2><p>4개 최종 라벨 기준입니다. 전체 원본의 기술통계이며 test 성능이 아닙니다. 공정한 비교는 common 행을 이용합니다.</p>
<table><thead><tr><th>평가구분</th><th>건수</th><th>Accuracy</th><th>Macro-F1</th><th>비폐기→폐기 / 실제 비폐기</th></tr></thead><tbody>METRICS</tbody></table>
<h2>파일럿 근거 후보</h2><p>최상위 검색 결과와 제안 라벨은 다릅니다. 확정 가능한 근거가 없는 항목도 원본 정답을 유지합니다.</p>
<input id="search" placeholder="제목·부서·정책 검색" aria-label="검색"><select id="status" aria-label="근거 상태"><option value="">전체 상태</option>OPTIONS</select><span id="count"></span>
<table id="review"><thead><tr><th>ID</th><th>심의회 정답</th><th>제목</th><th>부서</th><th>상태</th><th>최상위 검색 후보</th><th>매칭점수</th><th>설명</th></tr></thead><tbody>ENTRIES</tbody></table>
<script>const rows=[...document.querySelectorAll('#review tbody tr')];function filter(){const q=document.getElementById('search').value.toLowerCase();const s=document.getElementById('status').value;let n=0;for(const r of rows){const show=(!s||r.dataset.status===s)&&r.textContent.toLowerCase().includes(q);r.hidden=!show;n+=show;}document.getElementById('count').textContent=n+'건 표시';}document.getElementById('search').addEventListener('input',filter);document.getElementById('status').addEventListener('change',filter);filter();</script></html>"""
    substitutions = {"RECORDS": str(record_audit["record_count"]), "POLICIES": str(policy_audit["entry_count"]), "PILOT": str(len(annotations)),
                     "DETAIL_TOTAL": str(record_audit["volume_total"]), "SUMMARY_TOTAL": str(record_audit["summary_volume_total"]),
                     "DISCREPANCIES": str(len(policy_audit["summary_detail_discrepancies"])),
                     "REMAINING": esc(json.dumps(pilot_manifest["remaining_nonpilot_family_class_counts"], ensure_ascii=False)),
                     "METRICS": metrics, "OPTIONS": options, "ENTRIES": "".join(entries)}
    for key, value in substitutions.items():
        source = source.replace(key, value)
    path.write_text(source, encoding="utf-8")
