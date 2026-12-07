"""Read 공개 재분류 files.

read_original      the list to judge: the 기록물관리시스템 '조건별검색(기록물건)' export as it comes out of the system
                   (e.g. "2016년 생산 비전자기록물 목록(원본).xls", 11 columns). Nothing else is accepted for 판정.
read_opinion_file  a finished 의견서·심의서 (2017~2024 layouts, 부서별 시트 포함) for the 과거 기록 저장소.

Only four columns are model inputs: 제목(건제목), 기록물철(철제목), 생산부서, 전자여부. 건등록번호·생산일자·순번 are kept
for display, de-duplication and the 심의서(최종) download. Opinion and label columns are read only from opinion files.
"""
import csv
import io
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .text import clean

MAX_ROWS = 30000
HEAD_ROWS = 12  # a header must be in the first 12 rows

# ---- the 원본 목록 (판정에 쓰는 유일한 양식)
ORIGINAL = (('serial', '순번'), ('folder_no', '철분류번호'), ('folder_title', '철제목'), ('doc_no', '건등록번호'),
            ('title', '건제목'), ('department', '생산부서'), ('production_date', '생산일자'), ('kind', '유형구분'),
            ('disclosure', '공개여부'), ('electronic_status', '전자여부'), ('system', '생산시스템'))
ORIGINAL_NAMES = [n for _, n in ORIGINAL]
ORIGINAL_SHEET = '조건별검색(기록물건)'
NOT_TARGET = {  # why a row of the 원본 is left out of 판정 and of the 심의서 (kind -> 설명)
    'no_title': '건제목 빈칸',
    'no_doc_no': '건등록번호 빈칸',
    'duplicate': '건등록번호 중복',
    'not_nonpublic': "공개여부가 '비공개'가 아님",
    'no_department': '생산부서 빈칸',
}

# ---- 의견서·심의서 (과거 기록 저장소)
ALIASES = {
    'title': ('제목', '건제목', '기록물제목'),
    'folder_title': ('기록물철', '철제목', '철명', '기록물철제목'),
    'department': ('생산부서', '부서', '처리과', '생산부서명'),
    'electronic_status': ('전자여부', '전자기록여부', '전자/비전자'),
    'doc_no': ('문서번호', '건등록번호', '등록번호', '문서등록번호'),
    'production_date': ('생산일자', '생산일'),
}
REQUIRED = ('title', 'folder_title', 'department')
LABELS = {'title': '제목', 'folder_title': '기록물철(철제목)', 'department': '생산부서', 'electronic_status': '전자여부',
          'doc_no': '문서번호', 'production_date': '생산일자'}
PREFERRED_SHEETS = ('전체', '최종목록', '목록전체', '전체목록')
# Opinion groups of the 의견서/심의서 layout: a group label on the header row, its fields on the row below.
GROUPS = {'처리부서의견': 'department', '전문요원의견': 'specialist', '심의위원의견': 'committee'}
DECISION_CODES = {'1': '공개', '2': '부분공개', '3': '비공개', '공개': '공개', '부분공개': '부분공개', '비공개': '비공개'}


def _key(value):
    return ''.join(unicodedata.normalize('NFC', str(value or '')).split())


def _cell(value):
    if value is None:
        return ''
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if hasattr(value, 'strftime'):
        return value.strftime('%Y-%m-%d')
    return clean(str(value))


def _text(value):
    """A cell as the text written in the file (spaces kept), for the 심의서(최종) that copies the 원본 칸 as they are."""
    if value is None:
        return ''
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if hasattr(value, 'strftime'):
        return value.strftime('%Y-%m-%d')
    return str(value)


def read_sheets(data, suffix):
    """(sheet name, rows as lists) of an .xlsx/.xlsm/.xls/.csv file. The file's own bytes decide xlsx or xls."""
    if suffix == '.csv':
        text = data.decode('utf-8-sig', errors='replace')
        yield 'CSV', list(csv.reader(io.StringIO(text)))
        return
    if data[:4] == b'\xd0\xcf\x11\xe0':  # 예전 엑셀(.xls, BIFF)
        yield from _xls_sheets(data)
        return
    if data[:2] != b'PK':
        if data.lstrip()[:1] == b'<':
            raise ValueError('엑셀 파일이 아니라 웹 문서(HTML)를 엑셀 이름으로 저장한 파일입니다. 엑셀에서 열어 '
                             '"다른 이름으로 저장 → Excel 통합 문서(.xlsx)"로 바꿔 올려 주세요.')
        raise ValueError('엑셀 파일을 읽지 못했습니다. 파일이 손상되지 않았는지 확인해 주세요.')
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        for ws in wb.worksheets:
            yield ws.title, [list(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()


def _xls_sheets(data):
    import xlrd
    try:
        book = xlrd.open_workbook(file_contents=data)
    except xlrd.XLRDError as e:
        raise ValueError(f'예전 엑셀(.xls) 파일을 읽지 못했습니다: {e}')
    try:
        for sh in book.sheets():
            rows = []
            for r in range(sh.nrows):
                vals = []
                for c in sh.row(r):
                    if c.ctype == xlrd.XL_CELL_DATE:
                        try:
                            vals.append(xlrd.xldate_as_datetime(c.value, book.datemode))
                        except (ValueError, OverflowError):
                            vals.append(c.value)
                    elif c.ctype in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
                        vals.append(None)
                    else:
                        vals.append(c.value)
                rows.append(vals)
            yield sh.name, rows
    finally:
        book.release_resources()


def _check_suffix(suffix):
    if suffix not in ('.xlsx', '.xlsm', '.xls', '.csv'):
        raise ValueError('엑셀(.xls, .xlsx) 또는 CSV 파일만 올릴 수 있습니다.')


def _year_of(text):
    m = re.match(r'\s*((?:19|20)\d\d)(?:[-./년]|$)', text or '')
    return int(m.group(1)) if m else None


def _name_production_year(name):
    """'2016년 생산 비전자기록물 목록(원본).xls' -> 2016."""
    m = re.search(r'((?:19|20)\d\d)\s*년\s*생산', name or '')
    return int(m.group(1)) if m else None


# ---------- 원본 목록 ----------
def _original_header(row):
    keys = [_key(v) for v in row]
    return {f: keys.index(n) for f, n in ORIGINAL if n in keys}


def read_original(data, suffix, name=''):
    """-> (rows, info). rows: [{'row_id', 'sheet', 'row', 'serial', 'doc_no', 'production_date', 'metadata': {4 fields}}].

    Rows that are not 재분류 대상 (see NOT_TARGET) are left out and listed in info['errors'] with the reason.
    """
    suffix = suffix.lower()
    _check_suffix(suffix)
    found, best, other_layout = [], (0, None), False
    for sheet, rows in read_sheets(data, suffix):
        for h in range(min(HEAD_ROWS, len(rows))):
            cols = _original_header(rows[h])
            if len(cols) == len(ORIGINAL):
                found.append((sheet, h, cols, rows))
                break
            if len(cols) > best[0]:
                best = (len(cols), cols)
            other_layout = other_layout or _header(rows[h]) is not None
    if not found:
        if best[0] >= 6:
            missing = [n for f, n in ORIGINAL if f not in best[1]]
            raise ValueError(f"원본 목록의 머리글 중 {', '.join(missing)} 칸이 없습니다. 기록물관리시스템에서 내려받은 "
                             f"목록을 칸을 지우거나 바꾸지 말고 그대로 올려 주세요. (머리글 11칸: {' · '.join(ORIGINAL_NAMES)})")
        if other_layout:
            raise ValueError("공개재분류 대상목록·의견서·심의서는 판정에 쓰지 않습니다. 기록물관리시스템의 "
                             f"'{ORIGINAL_SHEET}'에서 내려받은 원본 목록(예: 2016년 생산 비전자기록물 목록(원본).xls)을 "
                             "그대로 올려 주세요. 재분류가 끝난 최종 심의서는 '과거 기록 저장소'에서 등록합니다.")
        raise ValueError(f"원본 목록의 머리글을 찾지 못했습니다. 앞쪽 {HEAD_ROWS}행 안에 {' · '.join(ORIGINAL_NAMES)} "
                         "11칸이 있어야 합니다.")
    out, errors, kinds = [], [], Counter()
    seen = {}
    dates, years, bad_date, bad_elec = 0, Counter(), 0, 0
    for sheet, h, cols, rows in found:
        for i in range(h + 1, len(rows)):
            raw = rows[i]
            v = {f: _cell(raw[c]) if c < len(raw) else '' for f, c in cols.items()}  # for the checks
            t = {f: _text(raw[c]) if c < len(raw) else '' for f, c in cols.items()}  # kept as written
            if not any(v[f] for f in ('title', 'folder_title', 'doc_no')):
                continue  # empty or decoration row
            kind = ('no_title' if not v['title'] else 'no_doc_no' if not v['doc_no'] else
                    'duplicate' if v['doc_no'] in seen else
                    'not_nonpublic' if _key(v['disclosure']) != '비공개' else
                    'no_department' if not v['department'] else None)
            if kind:
                kinds[kind] += 1
                reason = NOT_TARGET[kind]
                if kind == 'duplicate':
                    reason += f' (같은 번호가 {seen[v["doc_no"]]}행에 있음)'
                elif kind == 'not_nonpublic' and v['disclosure']:
                    reason += f" (적힌 값: {v['disclosure']})"
                errors.append({'sheet': sheet, 'row': i + 1, 'reason': reason})
                continue
            seen[v['doc_no']] = i + 1
            y = _year_of(v['production_date'])
            if y:
                years[y] += 1
            else:
                bad_date += 1
            bad_elec += v['electronic_status'] not in ('전자', '비전자')
            # metadata keeps the text as written; the models see text.model_metadata() of it (cleaned), as before
            out.append({'row_id': f'{sheet}!{i + 1}', 'sheet': sheet, 'row': i + 1, 'serial': v['serial'], 'doc_no': t['doc_no'],
                        'production_date': t['production_date'],
                        'metadata': {f: t[f] for f in ('folder_title', 'title', 'department', 'electronic_status')}})
            if len(out) > MAX_ROWS:
                raise ValueError(f'한 번에 {MAX_ROWS:,}건까지 판정할 수 있습니다. 파일을 나눠 올려 주세요.')
    production_year = _name_production_year(name) or (years.most_common(1)[0][0] if years else None)
    warnings = []
    other_year = sum(n for y, n in years.items() if y != production_year)
    if production_year and other_year:
        warnings.append(f'생산일자가 {production_year}년이 아닌 기록 {other_year:,}건: 판정은 하지만 생산연도를 확인해 주세요.')
    if bad_date:
        warnings.append(f'생산일자가 비어 있거나 날짜가 아닌 기록 {bad_date:,}건.')
    if bad_elec:
        warnings.append(f"전자여부가 '전자'·'비전자'가 아닌 기록 {bad_elec:,}건: 판정은 하지만 값을 확인해 주세요.")
    info = {'source': name, 'n': len(out), 'sheets': [x[0] for x in found], 'header_rows': {x[0]: x[1] + 1 for x in found},
            'errors': errors[:200], 'n_errors': len(errors),
            'error_kinds': [[NOT_TARGET[k], n] for k, n in kinds.most_common()], 'warnings': warnings,
            'production_year': production_year, 'production_years': dict(sorted(years.items()))}
    return out, info


# ---------- 의견서·심의서 (과거 기록 저장소) ----------
def _header(row):
    """Column index per field when this row is a header row of an opinion file, else None."""
    keys = [_key(v) for v in row]
    cols = {}
    for field, names in ALIASES.items():
        for i, k in enumerate(keys):
            if k in names:
                cols[field] = i
                break
    return cols if all(f in cols for f in REQUIRED) else None


def _groups(rows, h):
    """Columns of each opinion group: {'specialist': {'decision': c, 'codes': c, 'limit': c, 'opinion': c}, ...}."""
    head = [_key(v) for v in rows[h]]
    sub = [_key(v) for v in rows[h + 1]] if h + 1 < len(rows) else []
    starts = sorted((i, GROUPS[k]) for i, k in enumerate(head) if k in GROUPS)
    out = {}
    for n, (start, name) in enumerate(starts):
        end = next((i for i in range(start + 1, max(len(head), len(sub))) if i < len(head) and head[i]), max(len(head), len(sub)))
        if n + 1 < len(starts):
            end = min(end, starts[n + 1][0])
        cols = {}
        for c in range(start, min(end, len(sub))):
            k = sub[c]
            if not k:
                continue
            if '(1:' in k or k.startswith('공개여부') or k == '공개구분':
                cols.setdefault('decision', c)
            elif k.startswith('비공개호수'):
                cols.setdefault('codes', c)
            elif k.startswith('공개제한부분'):
                cols.setdefault('limit', c)
            elif k.endswith('의견') or k.startswith('처리부서재분류의견') or k.startswith('전문요원의견') or k.startswith('심의위원의견'):
                cols.setdefault('opinion', c)
            elif k.startswith('기록물상세내용'):
                cols.setdefault('description', c)
        if cols:
            out[name] = cols
    return out


def parse_decision(value):
    v = _key(value).replace('.0', '')
    return DECISION_CODES.get(v[:1] if v[:1] in '123' and len(v) <= 3 else v)


def parse_codes(value):
    return sorted({int(c) for c in re.findall(r'(?<!\d)([1-8])(?!\d)', str(value or ''))})


def read_opinion_file(data, suffix, name=''):
    """-> (rows, info). rows: [{'row_id', 'sheet', 'row', 'doc_no', 'production_date', 'metadata', 'opinions'}]."""
    suffix = suffix.lower()
    _check_suffix(suffix)
    found = []
    for sheet, rows in read_sheets(data, suffix):
        for h in range(min(HEAD_ROWS, len(rows))):
            cols = _header(rows[h])
            if cols:
                found.append((sheet, h, cols, rows))
                break
    if not found:
        need = ', '.join(LABELS[f] for f in REQUIRED)
        raise ValueError(f'머리글을 찾지 못했습니다. 앞쪽 {HEAD_ROWS}행 안에 {need} 열이 있어야 합니다.')
    preferred = [x for x in found if any(p in _key(x[0]) for p in PREFERRED_SHEETS)]
    used = preferred or found
    layout = {sheet: {'header_row': h + 1, 'ncols': max((len(r) for r in rows[:h + 2]), default=0), 'groups': _groups(rows, h)}
              for sheet, h, cols, rows in used}
    out, errors, seen = [], [], set()
    for sheet, h, cols, rows in used:
        for i in range(h + 1, len(rows)):
            raw = rows[i]
            get = lambda f: _cell(raw[cols[f]]) if f in cols and cols[f] < len(raw) else ''
            values = {f: get(f) for f in ALIASES}
            if not any(values[f] for f in ('title', 'folder_title', 'doc_no')):
                continue  # empty or decoration row
            if not values['title']:
                errors.append({'sheet': sheet, 'row': i + 1, 'reason': '제목 칸이 비어 있습니다'})
                continue
            if values['doc_no']:
                if values['doc_no'] in seen:
                    continue
                seen.add(values['doc_no'])
            out.append({'row_id': f'{sheet}!{i + 1}', 'sheet': sheet, 'row': i + 1, 'doc_no': values['doc_no'],
                        'production_date': values['production_date'],
                        'metadata': {f: values[f] for f in ('folder_title', 'title', 'department', 'electronic_status')},
                        'opinions': {g: {k: _cell(raw[c]) if c < len(raw) else '' for k, c in gc.items()}
                                     for g, gc in layout[sheet]['groups'].items()}})
            if len(out) > MAX_ROWS:
                raise ValueError(f'한 번에 {MAX_ROWS:,}건까지 등록할 수 있습니다. 파일을 나눠 올려 주세요.')
    info = {'source': name, 'n': len(out), 'sheets': [x[0] for x in used], 'errors': errors[:200], 'n_errors': len(errors),
            'layout': layout, 'title_year': title_year(name, used[0][3][:used[0][1]] if used else [])}
    return out, info


def title_year(name, top_rows):
    """The year written in the file title (A1 like "2024년도 비공개 기록물 공개재분류 심의서") or the file name."""
    texts = [str(v) for r in top_rows for v in r if v] + [name or '']
    for s in texts:
        m = re.search(r'(20\d\d)\s*년', s) or re.search(r'(?<!\d)(20\d\d)(?!\d)', s)
        if m:
            return int(m.group(1))
    return None


def suffix_of(filename):
    return Path(filename or '').suffix.lower()
