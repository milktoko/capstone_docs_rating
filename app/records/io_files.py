"""Read uploaded record lists and write result workbooks.

Only the six metadata columns are read. Committee and staff opinion columns are never
consumed, so an uploaded 심의서 can be used as-is.
"""
from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field as dc_field
from datetime import date, datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from capstone.inference import canonical_row

FIELD_PREFIXES = [('department', ('생산부서', '부서', 'department')),
                  ('production_year', ('생산연도', 'production_year')),
                  ('retention_years', ('보존기간', 'retention_years')),
                  ('expiry_year', ('보존기간만료', '만료연도', '만료일', 'expiry_year')),
                  ('title', ('제목', 'title')),
                  ('volumes', ('권수', 'volumes'))]
FIELD_LABELS = {'department': '생산부서', 'production_year': '생산연도', 'retention_years': '보존기간',
                'expiry_year': '보존기간만료일', 'title': '제목', 'volumes': '권수'}
PREFERRED_SHEETS = ('통합 목록', '통합목록', '전체목록', '전체 목록')
HEADER_ROWS = 6  # the column headers must be within the first rows of a sheet
# Retention periods of the university's 준칙 for records that can come up for appraisal (영구·준영구 never do).
USUAL_RETENTIONS = (1, 3, 5, 10, 20, 30)


def _norm(value):
    return re.sub(r'\s+', '', str(value or '')).split('(')[0]


def _map_header(cells):
    """Map column index -> field; '보존기간만료일' must not be taken as '보존기간'."""
    mapping = {}
    for idx, cell in enumerate(cells):
        name = _norm(cell)
        if not name:
            continue
        for field, prefixes in FIELD_PREFIXES:
            if field in mapping.values():
                continue
            exact_only = field == 'retention_years'
            if any(name == p or (not exact_only and name.startswith(p)) for p in prefixes):
                mapping[idx] = field
                break
    return mapping


# Opinion/location columns of a 심의서 are copied to the output form only; the model never sees them.
CARRY_GROUPS = {'처리과': ('dept_opinion', 'dept_reason'), '기록물관리전문요원': ('spec_opinion', 'spec_reason')}
CARRY_SINGLE = {'처리의견': 'dept_opinion', '평가의견': 'spec_opinion', '심의회의견': 'committee',
                '서가위치': 'shelf', '비고': 'note'}
CARRY_LABELS = {'dept_opinion': '처리과 처리의견', 'dept_reason': '처리과 사유', 'spec_opinion': '전문요원 평가의견',
                'spec_reason': '전문요원 사유', 'committee': '심의회 의견', 'shelf': '서가위치', 'note': '비고'}


def _carry_columns(top, sub):
    out, group = {}, None
    for idx in range(len(top)):
        t = _norm(top[idx])
        s = _norm(sub[idx]) if sub and idx < len(sub) else ''
        if t:
            group = t
        if group in CARRY_GROUPS:
            opinion, reason = CARRY_GROUPS[group]
            if s in ('처리의견', '평가의견'):
                out[idx] = opinion
            elif s == '사유':
                out[idx] = reason
        elif t in CARRY_SINGLE:
            out[idx] = CARRY_SINGLE[t]
    return out


def _carry(values, columns):
    out = {}
    for idx, field in columns.items():
        v = values[idx] if idx < len(values) else None
        if v not in (None, ''):
            out[field] = v if isinstance(v, (int, float, str)) else str(v)
    return out


def _blank(v):
    return v is None or (isinstance(v, str) and not v.strip())


def _number(field, v, problems):
    """One metadata number, or None after adding a plain-language problem."""
    name = FIELD_LABELS[field]
    is_year = field in ('production_year', 'expiry_year')
    if _blank(v):
        problems.append(f'{name} 칸이 비어 있습니다')
        return None
    if isinstance(v, (datetime, date)) and is_year:  # 생산(접수)등록일자 / 만료일 written as a date
        return v.year
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        problems.append(f"{name}에 숫자가 아닌 값('{v}')이 있습니다")
        return None
    if isinstance(v, str):
        text = re.sub(r'\s', '', v)
        if field == 'retention_years' and text in ('영구', '준영구'):
            problems.append(f"보존기간이 '{text}'인 기록은 평가 대상이 아닙니다")
            return None
        # 2019.03.02 / 2019-03 / 2009.1(학기) -> the year
        hit = re.fullmatch(r'((?:18|19|20|21|22|23|24)\d{2})(?:[.\-/]\d{1,2}){1,2}\.?', text) if is_year else None
        if hit:
            return int(hit.group(1))
        text = text.removesuffix('년').removesuffix('권').replace(',', '')
        try:
            v = float(text)
        except ValueError:
            problems.append(f"{name}에 숫자가 아닌 값('{v}')이 있습니다")
            return None
    if not float(v).is_integer():
        if is_year and 1800 < v < 2500:  # older lists write the semester after the year: 2009.1 = 2009년 1학기
            v = int(v)
        elif field == 'volumes' and v > 0:
            v = max(1, round(v))
        else:
            problems.append(f"{name}에 정수가 아닌 값({v:g})이 있습니다")
            return None
    v = int(v)
    if is_year and not 1800 <= v <= (2200 if field == 'production_year' else 2500):
        problems.append(f'{name}에 연도로 볼 수 없는 값({v})이 있습니다. 네 자리 연도로 적어 주세요')
        return None
    if not is_year and v <= 0:
        problems.append(f'{name}에 0 이하인 값({v})이 있습니다')
        return None
    return v


def _row(values, mapping, record_id):
    """(canonical row, None) or (None, every problem of the row joined)."""
    raw = {f: values[idx] if idx < len(values) else None for idx, f in mapping.items()}
    data, problems = {}, []
    for f in ('department', 'title'):
        if _blank(raw[f]):
            problems.append(f'{FIELD_LABELS[f]} 칸이 비어 있습니다')
        data[f] = raw[f]
    for f in ('production_year', 'retention_years', 'volumes'):
        data[f] = _number(f, raw[f], problems)
    expiry = raw['expiry_year']
    if _blank(expiry) or (isinstance(expiry, str) and expiry.startswith('=')):
        # Formula cells (=C4+D4) have no cached value when the file was produced by a script.
        p, r = data['production_year'], data['retention_years']
        data['expiry_year'] = p + r if p and r else None
        if data['expiry_year'] is None and not problems:
            problems.append('보존기간만료일 칸이 비어 있습니다')
    else:
        data['expiry_year'] = _number('expiry_year', expiry, problems)
    if problems:
        return None, ' · '.join(problems)
    try:
        return canonical_row(data, record_id), None
    except (ValueError, TypeError, KeyError) as e:
        return None, f'읽을 수 없는 값이 있습니다 ({e})'


@dataclass
class Upload:
    rows: list
    info: list
    errors: list
    source: str = ''
    columns: dict = dc_field(default_factory=dict)  # field -> header text in the file
    carry: list = dc_field(default_factory=list)  # copied columns found (CARRY_LABELS keys)
    sheets: list = dc_field(default_factory=list)
    title_year: int | None = None  # the year in the list's own title (A1) or file name


def _title_year(texts):
    for t in texts:
        hit = re.search(r'((?:19|20)\d{2})\s*년', str(t or ''))
        if hit:
            return int(hit.group(1))
    return None


def _missing_header(found):
    """found: the field set of the best header candidate."""
    missing = [FIELD_LABELS[f] for f, _ in FIELD_PREFIXES if f not in found]
    have = [FIELD_LABELS[f] for f, _ in FIELD_PREFIXES if f in found]
    return ValueError(f"열 머리글을 찾지 못했습니다: {', '.join(missing)}. "
                      + (f"(찾은 머리글: {', '.join(have)}) " if have else '')
                      + f'표 위쪽 {HEADER_ROWS}줄 안에 생산부서·생산연도·보존기간·보존기간만료일·제목·권수 머리글이 '
                        '모두 있어야 합니다. 화면의 "올릴 파일 양식"을 확인해 주세요.')


def read_file(path: Path, name=None) -> Upload:
    """name: the file name the user uploaded, when `path` is a stored copy."""
    suffix = path.suffix.lower()
    name = name or path.name
    up = Upload([], [], [])

    def add(rownum, serial, values, mapping, carry_columns, sheet=None):
        if all(_blank(values[i]) for i in mapping if i < len(values)):
            return  # blank or only a serial number / opinion
        title_idx = next(i for i, f in mapping.items() if f == 'title')
        title = values[title_idx] if title_idx < len(values) else None
        row, problem = _row(values, mapping, f'{sheet}-row-{rownum:06d}' if sheet else f'row-{rownum:06d}')
        if problem:
            up.errors.append({'row': rownum, 'sheet': sheet, 'error': problem, 'title': None if _blank(title) else str(title)})
            return
        meta = {'row': rownum, 'serial': serial, 'carry': _carry(values, carry_columns)}
        if sheet:
            meta['sheet'] = sheet
        up.rows.append(row)
        up.info.append(meta)

    def note_columns(cells, mapping, carry_columns):
        if not up.columns:
            up.columns = {f: re.sub(r'\s+', ' ', str(cells[i])).strip() for i, f in mapping.items()}
        up.carry = sorted(set(up.carry) | set(carry_columns.values()), key=list(CARRY_LABELS).index)

    if suffix in ('.xlsx', '.xlsm'):
        try:
            wb = load_workbook(path, read_only=True, data_only=True)
        except Exception:
            raise ValueError('엑셀 파일을 열지 못했습니다. 파일이 손상되었거나 암호가 걸려 있지 않은지, '
                             '확장자만 .xlsx로 바꾼 다른 형식(.xls·.hwp 등)이 아닌지 확인해 주세요.')
        try:
            def header(sheet):
                head = list(wb[sheet].iter_rows(min_row=1, max_row=HEADER_ROWS, values_only=True))
                maps = [_map_header(r) for r in head]
                hit = next((i for i, m in enumerate(maps) if len(set(m.values())) == 6), None)
                best = max((set(m.values()) for m in maps), key=len, default=set())
                return (head, hit, maps[hit]) if hit is not None else best

            def read(sheet, found, tag):
                head, header_row, mapping = found
                serial_idx = next((i for i, c in enumerate(head[header_row]) if _norm(c) in ('연번', '번호', 'No', 'no')), None)
                sub = head[header_row + 1] if header_row + 1 < len(head) else None
                carry_columns = _carry_columns(head[header_row], sub)
                note_columns(head[header_row], mapping, carry_columns)
                up.title_year = up.title_year or _title_year(c for r in head[:header_row] for c in r)
                up.sheets.append(sheet)
                for n, values in enumerate(wb[sheet].iter_rows(min_row=header_row + 2, values_only=True), header_row + 2):
                    serial = values[serial_idx] if serial_idx is not None and serial_idx < len(values) else None
                    add(n, serial, values, mapping, carry_columns, tag)

            # A combined sheet (통합 목록/전체목록) holds every row; otherwise the list is split into one sheet per department.
            for sheet in [s for s in PREFERRED_SHEETS if s in wb.sheetnames]:
                found = header(sheet)
                if isinstance(found, tuple):
                    read(sheet, found, None)
                    up.source = f'{name} / 시트 "{sheet}"'
                    break
            else:
                found = {s: header(s) for s in wb.sheetnames}
                sheets = [(s, f) for s, f in found.items() if isinstance(f, tuple)]
                if not sheets:
                    raise _missing_header(max(found.values(), key=len, default=set()))
                for sheet, f in sheets:
                    read(sheet, f, sheet if len(sheets) > 1 else None)
                up.source = f'{name} / 시트 "{sheets[0][0]}"' if len(sheets) == 1 else f'{name} / 부서별 시트 {len(sheets)}개'
        finally:
            wb.close()
    elif suffix == '.csv':
        data = path.read_bytes()
        for encoding in ('utf-8-sig', 'cp949'):
            try:
                decoded = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError('CSV 글자 인코딩을 알 수 없습니다. UTF-8 또는 엑셀의 "CSV(쉼표로 분리)"로 저장해 주세요.')
        reader = csv.reader(io.StringIO(decoded))
        header = next(reader, [])
        mapping = _map_header(header)
        if len(set(mapping.values())) != 6:
            raise _missing_header(set(mapping.values()))
        carry_columns = _carry_columns(header, None)
        note_columns(header, mapping, carry_columns)
        for n, values in enumerate(reader, 2):
            add(n, None, values, mapping, carry_columns)
        up.source = name
    else:
        raise ValueError('엑셀(.xlsx) 또는 CSV 파일만 지원합니다.')
    up.title_year = up.title_year or _title_year([name])
    return up


def read_upload(path: Path):
    """Return (rows, row_info, errors, source_description)."""
    up = read_file(path)
    return up.rows, up.info, up.errors, up.source


WARNINGS = {'not_expired': '아직 보존기간이 끝나지 않음',
            'future': '생산연도가 평가연도보다 늦음',
            'expiry': '만료연도가 생산연도+보존기간과 다름',
            'retention': '드문 보존기간'}


def check_rows(rows, info, year):
    """Rows that were read but look wrong for a list appraised in `year`. They are still judged; the user decides.

    Older lists (2015~2017) write the expiry one year later (생산연도+보존기간+1), so that is not flagged.
    """
    out = []
    for r, i in zip(rows, info):
        m = r['metadata']
        p, n, e = m['production_year'], m['retention_years'], m['expiry_year']
        found = []
        if e >= year:
            found.append(('not_expired', f'만료 {e}년 ≥ 평가연도 {year}년'))
        if p > year:
            found.append(('future', f'생산 {p}년 > 평가연도 {year}년'))
        if e not in (p + n, p + n + 1):
            found.append(('expiry', f'{p} + {n}년 = {p + n}인데 만료연도는 {e}'))
        if n not in USUAL_RETENTIONS:
            found.append(('retention', f'보존기간 {n}년'))
        for kind, text in found:
            out.append({'row': i['row'], 'sheet': i.get('sheet'), 'title': m['title'], 'kind': kind, 'text': text})
    return out


def inspection(up: Upload, year=None):
    """What a user should see about a file before it is judged or registered."""
    warnings = check_rows(up.rows, up.info, year) if year else []
    kinds = Counter(w['kind'] for w in warnings)
    return {'source': up.source, 'n': len(up.rows), 'sheets': up.sheets, 'title_year': up.title_year,
            'columns': [{'field': FIELD_LABELS[f], 'header': up.columns.get(f)} for f, _ in FIELD_PREFIXES],
            'carry': [CARRY_LABELS[c] for c in up.carry], 'has_committee': 'committee' in up.carry,
            'n_errors': len(up.errors), 'errors': up.errors[:200],
            'warnings': [{'kind': k, 'label': WARNINGS[k], 'n': kinds[k],
                          'rows': [w for w in warnings if w['kind'] == k][:100]} for k in WARNINGS if kinds[k]]}


def _safe(v):
    if isinstance(v, (dict, list)):
        v = json.dumps(v, ensure_ascii=False)
    if isinstance(v, str) and v.startswith('='):  # openpyxl writes only '='-strings as formulas
        return "'" + v
    return v


RESULT_COLUMNS = ['행', '연번', '생산부서', '생산연도', '보존기간', '만료연도', '제목', '권수',
                  '최종 결정', '확인 상태', '사용자 선택 준칙', '확인 메모', '검토자', '확인 시각',
                  'AI 결정', '결정 점수', '보존 필요 점수', '검토 필요', '검토 사유',
                  '준칙 상태', '참고 준칙 항목', '준칙 보존기간', '준칙만 따를 때', '준칙 업무설명',
                  '비슷한 과거 기록 1', '비슷한 과거 기록 2', '비슷한 과거 기록 3']
REVIEW_TEXT = {'confirmed': '확정', 'changed': '변경'}


def result_rows(results, reviews):
    for idx, r in enumerate(results):
        m, p = r['metadata'], r['policy'] or {}
        rv = reviews.get(str(idx), {})
        final = rv.get('decision') if rv.get('status') == 'changed' else r['decision_text'] if rv else None
        nb = [f"{n['committee']} ← {n['title']} ({n['department']}, {n['production_year']}, 유사도 {n['similarity']:.2f})" for n in r['neighbors']]
        yield [f"{r['sheet']} {r['row']}" if r.get('sheet') else r['row'], r['serial'], m['department'], m['production_year'], m['retention_years'], m['expiry_year'],
               m['title'], m['volumes'], final, REVIEW_TEXT.get(rv.get('status'), '미확인') + (' (일괄)' if rv.get('batch') else ''), rv.get('policy'), rv.get('memo'),
               rv.get('reviewer'), rv.get('time'),
               r['decision_text'], r['decision_score'], r['non_disposal_score'],
               '예' if r['review_required'] else '', ' / '.join(r['review_reasons']),
               r['policy_status_label'], p.get('name'), p.get('retention'), p.get('policy_only'), p.get('description')] + nb + [''] * (3 - len(nb))


def write_workbook(path: Path, results, errors, meta, reviews=None, warnings=()):
    reviews = reviews or {}
    wb = Workbook()
    ws = wb.active
    ws.title = 'AI 판정 결과'
    ws.append(RESULT_COLUMNS)
    for c in ws[1]:
        c.font = Font(bold=True, color='FFFFFF')
        c.fill = PatternFill('solid', fgColor='2F4858')
        c.alignment = Alignment(vertical='center', wrap_text=True)
    review_fill = PatternFill('solid', fgColor='FFF2CC')
    done_fill = {'확정': PatternFill('solid', fgColor='E2F0D9'), '변경': PatternFill('solid', fgColor='DDEBF7')}
    flag = RESULT_COLUMNS.index('검토 필요')
    # Address cells directly: ws.max_row / ws[row] scan every cell and made big exports quadratic.
    for rownum, values in enumerate(result_rows(results, reviews), 2):
        ws.append([_safe(v) for v in values])
        if values[flag]:
            for col in range(flag - 2, flag + 3):
                ws.cell(rownum, col).fill = review_fill
        if values[9] in done_fill:
            for col in (9, 10):
                ws.cell(rownum, col).fill = done_fill[values[9]]
    widths = [6, 6, 14, 8, 8, 8, 40, 6, 12, 9, 22, 30, 10, 17, 12, 9, 9, 8, 40, 14, 18, 10, 30, 40, 50, 50, 50]
    for i, w in enumerate(widths):
        ws.column_dimensions[ws.cell(1, i + 1).column_letter].width = w
    ws.freeze_panes = 'H2'
    ws.auto_filter.ref = ws.dimensions
    if errors:
        we = wb.create_sheet('읽지 못한 행')
        we.append(['시트', '행', '제목', '문제'])
        for e in errors:
            we.append([_safe(e.get('sheet')), e['row'], _safe(e.get('title')), _safe(e['error'])])
    if warnings:
        ww = wb.create_sheet('확인할 점')
        ww.append(['시트', '행', '제목', '확인할 점', '내용'])
        for w in warnings:
            ww.append([_safe(w.get('sheet')), w['row'], _safe(w['title']), WARNINGS[w['kind']], _safe(w['text'])])
    notes = wb.create_sheet('읽는 법')
    done = sum(1 for v in reviews.values() if v.get('status'))
    memory, policy = meta.get('memory') or {}, meta.get('policy_version') or {}
    used = ', '.join(f'{y}년 {n:,}건' for y, n in (memory.get('years') or {}).items())
    for line in [f"원본 파일: {meta['source']}", f"평가연도: {meta['year']}", f"모델: {meta['model_version']}",
                 f"참고 사례: {used or '-'}", f"적용 준칙: {policy.get('title', '-')} ({policy.get('effective_date', '-')} 시행)",
                 f"사용자 확인: {done:,} / {len(results):,}건", '',
                 '최종 결정은 사용자가 확정하면 AI 결정, 변경하면 사용자가 고른 결정입니다. 미확인 행은 비워 둡니다.',
                 'AI 결정은 평가연도보다 앞선 해의 심의회 결정 중 비슷한 사례로 예측한 값입니다. 최종 결정은 반드시 사람이 내립니다.',
                 '검토 필요(노란색)는 AI가 확신하지 못하거나, AI는 폐기인데 준칙상 더 오래 보존해야 할 수 있는 기록입니다. 정답 클래스 "보류"와는 다릅니다.',
                 '결정 점수·보존 필요 점수는 확률이 아닌 모델 점수입니다. 0.99가 "99% 정답"을 뜻하지 않습니다.',
                 '비슷한 과거 기록 1~3은 AI가 실제로 투표에 사용한 과거 심의 사례와 그 심의회 결정입니다.',
                 '참고 준칙은 AI 결정과 별도로 제목·부서로 찾은 보조 정보이며 전문가가 확인한 근거가 아닙니다.',
                 '"준칙만 따를 때"는 찾은 준칙 항목의 보존기간만으로 계산한 참고값입니다.']:
        notes.append([line])
    notes.column_dimensions['A'].width = 110
    wb.save(path)


FORM_TEMPLATE = Path(__file__).resolve().parents[2] / 'data/form_template.xlsx'
FORM_DECISION = {'폐기': '폐기', '재책정 10년': '보존기간 재책정(10년)', '재책정 30년': '보존기간 재책정(30년)', '보류': '보류'}
SUMMARY_RETENTIONS = (10, 5, 3, 1)
DISPOSE_REASON = '보존기간 경과 및 향후 행정업무상 불필요'  # the usual 폐기 사유 in data/2024.xlsx


def final_decision(r, rv):
    if not rv:
        return None
    return rv['decision'] if rv.get('status') == 'changed' else r['decision_text']


def form_reason(r, rv):
    """K열 사유. Scores and similar cases stay in the detail export.

    AI 확정: 폐기는 표준 문구, 그 외는 AI가 찾은 준칙.
    변경: 고른 준칙(폐기면 "준칙 … 기준 + 표준 문구")과 메모; rv['reason']이 policy(기본)/both/memo 중 무엇을 쓸지 정함.
    """
    final = final_decision(r, rv)
    if rv.get('status') != 'changed':
        if final == '폐기':
            return DISPOSE_REASON
        return f"준칙: {r['policy']['name']} ({r['policy']['retention']})" if r.get('policy') else None
    if rv.get('policy'):
        policy = f"준칙 {rv['policy']} 기준 {DISPOSE_REASON}" if final == '폐기' else f"준칙: {rv['policy']}"
    else:
        policy = DISPOSE_REASON if final == '폐기' else None
    memo = rv.get('memo')
    chosen = {'both': [policy, memo], 'memo': [memo]}.get(rv.get('reason'), [policy])  # 준칙만 by default
    return ' / '.join(p for p in chosen if p) or policy or memo


def _volumes(m):
    try:
        return max(1, int(float(m.get('volumes') or 1)))
    except (TypeError, ValueError):
        return 1


def _opinion_kind(v):
    """폐기 / 보류 / 재책정 from a 심의서 opinion cell ('보존기간 재책정(10년)' → 재책정)."""
    s = re.sub(r'\s+', '', str(v or ''))
    return '재책정' if '재책정' in s else '폐기' if s.startswith('폐기') else '보류' if s.startswith('보류') else None


def write_form_workbook(path: Path, results, meta, reviews=None):
    """Same layout as data/2024.xlsx (2024년도 기록물 평가 심의서(최종)): 현황표 + 전체목록.
    J/K(전문요원 평가의견·사유) carry the reviewed decision. 현황표 counts 권수 like the original: 1차 예비심사 =
    처리과 처리의견(H), 2차 예비심사 = 기록물관리전문요원 평가의견(J, i.e. what 전체목록 shows)."""
    from copy import copy
    from openpyxl.worksheet.datavalidation import DataValidation
    reviews = reviews or {}
    wb = load_workbook(FORM_TEMPLATE)
    year = meta['year']

    ws = wb['전체목록']
    ws['A1'] = f'{year}년 기록물평가심의서'
    ncol = ws.max_column
    proto = {c: copy(ws.cell(4, c)._style) for c in range(1, ncol + 1)}
    for k, r in enumerate(results):
        rv = reviews.get(str(k))
        carry = r.get('carry') or {}
        m = r['metadata']
        final = final_decision(r, rv)
        # Lists split into department sheets number rows per sheet; the combined form numbers them anew.
        serial = r['serial'] if r.get('serial') is not None and not r.get('sheet') else k + 1
        row = 4 + k
        expiry = m['expiry_year']
        if isinstance(m['production_year'], int) and isinstance(m['retention_years'], int) and expiry == m['production_year'] + m['retention_years']:
            expiry = f'=C{row}+D{row}'  # the 심의서 computes 보존기간만료일
        values = [serial, m['department'], m['production_year'],
                  m['retention_years'], expiry, m['title'], m['volumes'],
                  carry.get('dept_opinion'), carry.get('dept_reason'),
                  FORM_DECISION[final] if final else carry.get('spec_opinion'),
                  form_reason(r, rv) if final else carry.get('spec_reason'),
                  carry.get('committee'), carry.get('shelf'), carry.get('note')]
        for c in range(1, ncol + 1):
            v = values[c - 1] if c <= len(values) else None
            cell = ws.cell(4 + k, c, v if isinstance(v, str) and v.startswith('=C') else _safe(v))
            cell._style = copy(proto[c])
    if results:  # same 보존기간 list as the 심의서
        dv = DataValidation(type='list', formula1='"영구, 준영구, 30, 10, 5, 3, 1"', allow_blank=True)
        dv.add(f'D4:D{3 + len(results)}')
        ws.add_data_validation(dv)

    hs = wb['현황표']
    hs['A1'] = f'{year}년도 평가대상 기록물 현황표'
    hs['I1'] = f'{year}년도 1,2차 평가심의 결과표'
    row_style = {c: copy(hs.cell(4, c)._style) for c in range(1, 17)}
    total_style = {c: copy(hs.cell(5, c)._style) for c in range(1, 17)}
    hs.delete_rows(4, 2)
    depts = {}
    for k, r in enumerate(results):
        m, carry = r['metadata'], r.get('carry') or {}
        n = _volumes(m)  # the 현황표 counts 권수
        d = depts.setdefault(m['department'], {'ret': Counter(), 'n': 0, 'first': Counter(), 'second': Counter()})
        d['n'] += n
        d['ret'][m['retention_years']] += n
        first = _opinion_kind(carry.get('dept_opinion'))                     # 1차 = 처리과 처리의견
        final = final_decision(r, reviews.get(str(k)))
        second = _opinion_kind(FORM_DECISION[final] if final else carry.get('spec_opinion'))  # 2차 = 전문요원 평가의견
        if first:
            d['first'][first] += n
        if second:
            d['second'][second] += n
    blank = lambda v: v or None
    for k, (name, d) in enumerate(depts.items()):
        row = 4 + k
        fits = sum(d['ret'].get(y, 0) for y in SUMMARY_RETENTIONS) == d['n']
        values = {1: k + 1, 2: name, 3: f'=SUM(D{row}:G{row})' if fits else d['n'],
                  **{4 + i: blank(d['ret'].get(y, 0)) for i, y in enumerate(SUMMARY_RETENTIONS)},
                  9: k + 1, 10: name,
                  **{11 + i: blank(d['first'][x]) for i, x in enumerate(('폐기', '보류', '재책정'))},
                  **{14 + i: blank(d['second'][x]) for i, x in enumerate(('폐기', '보류', '재책정'))}}
        for c in range(1, 17):
            cell = hs.cell(row, c, values.get(c))
            cell._style = copy(row_style[c])
    last, total = 3 + len(depts), 4 + len(depts)
    values = {2: '합  계', 10: '합  계',
              **{c: f'=SUM({col}4:{col}{last})' for c, col in zip((3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16), 'CDEFGKLMNOP')}}
    for c in range(1, 17):
        cell = hs.cell(total, c, values.get(c))
        cell._style = copy(total_style[c])
    wb.save(path)


# What each column of the input list must hold; shown on screen and in the blank template's 작성 방법 sheet.
FORM_RULES = [('A', '연번', '선택', '1, 2, 3 …', '비워도 됩니다.'),
              ('B', '생산부서', '필수', '교무과', '부서 이름(글자).'),
              ('C', '생산연도', '필수', '2019', '네 자리 연도. 2019.03.02 같은 날짜도 연도만 읽습니다.'),
              ('D', '보존기간', '필수', '5', '1·3·5·10·20·30 중 숫자(\'5년\'도 됨). 영구·준영구는 평가 대상이 아닙니다.'),
              ('E', '보존기간만료일', '필수', '2024', '생산연도 + 보존기간. 비워 두면 계산해서 채웁니다.'),
              ('F', '제목', '필수', '2019학년도 출석부', '기록물철 제목.'),
              ('G', '권수', '필수', '1', '1 이상의 정수.'),
              ('H~I', '처리과 처리의견·사유', '선택', '폐기', '결과 심의서에 그대로 옮겨 적습니다.'),
              ('J~K', '전문요원 평가의견·사유', '선택', '', '확정·변경하면 이 앱이 채웁니다.'),
              ('L', '심의회 의견', '선택', '', '심의회가 끝난 뒤 채우면 사례 저장소에 등록할 수 있습니다.'),
              ('M~N', '서가위치·비고', '선택', '', '그대로 옮겨 적습니다.')]
FORM_DECISIONS = '"폐기,보류,보존기간 재책정(10년),보존기간 재책정(30년)"'


def write_input_template(path: Path, year, rows=500):
    """A blank 전체목록 in the 심의서 layout (data/form_template.xlsx), with Excel input rules on each column."""
    from copy import copy
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = load_workbook(FORM_TEMPLATE)
    del wb['현황표']
    ws = wb['전체목록']
    ws['A1'] = f'{year}년 기록물평가심의서'
    proto = {c: copy(ws.cell(4, c)._style) for c in range(1, ws.max_column + 1)}
    for r in range(5, 4 + rows):
        for c, style in proto.items():
            ws.cell(r, c)._style = copy(style)
    last = 3 + rows

    def rule(cols, error, **kw):
        dv = DataValidation(allow_blank=True, showErrorMessage=True, errorTitle='양식에 맞지 않는 값', error=error, **kw)
        for col in cols:
            dv.add(f'{col}4:{col}{last}')
        ws.add_data_validation(dv)

    rule('C', '생산연도는 네 자리 연도(예: 2019)로 넣어 주세요.', type='whole', operator='between', formula1='1900', formula2=str(year))
    rule('D', '보존기간은 1, 3, 5, 10, 20, 30 중에서 골라 주세요.', type='list', formula1='"1,3,5,10,20,30"')
    rule('E', '보존기간만료일은 네 자리 연도(생산연도 + 보존기간)로 넣어 주세요.', type='whole', operator='between',
         formula1='1900', formula2='2500')
    rule('G', '권수는 1 이상의 정수로 넣어 주세요.', type='whole', operator='greaterThanOrEqual', formula1='1')
    rule('BF', '생산부서와 제목은 비울 수 없습니다.', type='textLength', operator='greaterThan', formula1='0')
    rule('HJL', '폐기, 보류, 보존기간 재책정(10년), 보존기간 재책정(30년) 중에서 골라 주세요.', type='list', formula1=FORM_DECISIONS)
    ws.freeze_panes = 'A4'

    guide = wb.create_sheet('작성 방법')
    guide.append(['열', '항목', '필수', '예시', '적는 법'])
    for line in FORM_RULES:
        guide.append(list(line))
    guide.append([])
    for line in ['· "전체목록" 시트의 4행부터 한 줄에 기록물철 하나씩 적습니다. 1~3행 머리글은 지우거나 옮기지 마세요.',
                 '· 부서별로 시트를 나눠도 됩니다. 이때 각 시트의 머리글도 위와 같아야 합니다.',
                 '· AI는 B~G 여섯 칸만 봅니다. 나머지 칸은 결과 심의서에 그대로 옮겨 적기만 합니다.',
                 f'· 평가연도 {year}년 목록이라면 보존기간만료일이 {year - 1}년 이전인 기록만 올립니다.']:
        guide.append([line])
    for c in guide[1]:
        c.font = Font(bold=True, color='FFFFFF')
        c.fill = PatternFill('solid', fgColor='2F4858')
    for col, w in zip('ABCDE', (7, 20, 7, 18, 70)):
        guide.column_dimensions[col].width = w
    wb.save(path)
