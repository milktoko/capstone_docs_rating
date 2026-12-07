"""연습용 샘플 for the 공개 재분류 screen, made on each server from its own 과거 기록 저장소 (so every server that has the
store shows them; nothing here needs the research folder). The files hold real titles: var/disclosure/samples/, not git.

  sample_original_60.xlsx  a 원본 목록 ('조건별검색(기록물건)', 11 columns) of 60 records of the latest stored year plus
                           2 copies with a blank 생산부서 (they show how the check leaves rows out)
  sample_final_60.xlsx     the same 60 records as this app's 심의서(최종), with their final 공개구분 (the answers)
  samples.json             counts and years shown next to the download links
The 60 are a fixed, hash-ordered mix of the final 공개 9 · 부분공개 4 · 비공개 47 (as many as the year has).
"""
import hashlib
import json
import threading
from collections import Counter

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from . import review
from .io import ORIGINAL_NAMES, ORIGINAL_SHEET, parse_codes

FILES = ('sample_original_60.xlsx', 'sample_final_60.xlsx')
MIX = {'비공개': 47, '공개': 9, '부분공개': 4}
BLANK_DEPT = 2
_lock = threading.Lock()


def download_names(about):
    prod, year = about.get('production_year') or '', about.get('year') or ''
    return {FILES[0]: f"연습용 {prod}년 생산 비전자기록물 목록(원본) {about.get('rows', '')}건.xlsx",
            FILES[1]: f"연습용 {year}년도 비공개 기록물 공개재분류 심의서(최종) {about.get('records', '')}건.xlsx"}


def about(folder):
    p = folder / 'samples.json'
    return json.loads(p.read_text()) if p.exists() else {}


def ensure(folder, store):
    """Make the samples when they are missing and the store has a year with enough records. -> about (or {})."""
    with _lock:
        if all((folder / n).exists() for n in FILES):
            return about(folder)
        return build(folder, store)


def build(folder, store):
    years = [y for y, n in store.year_sizes().items() if n >= sum(MIX.values()) + BLANK_DEPT]
    if not years:
        return {}
    year = max(years)
    recs = store.year_records(year)
    h = lambda r: hashlib.sha256(r['key'].encode()).hexdigest()
    recs.sort(key=h)
    pick = []
    for d, n in MIX.items():
        pick += [r for r in recs if r['decision'] == d][:n]
    rest = [r for r in recs if r not in pick]
    pick += rest[:sum(MIX.values()) - len(pick)]  # a year short of 공개·부분공개: top up from the rest
    blank = [dict(r, department='') for r in rest[len(pick):][:BLANK_DEPT]]
    rows = sorted(pick + blank, key=lambda r: (r['production_date'] or '', h(r)))
    prod = Counter((r['production_date'] or '')[:4] for r in rows if (r['production_date'] or '')[:4].isdigit()).most_common(1)
    production_year = int(prod[0][0]) if prod else None
    for n, r in enumerate(rows, 1):
        r['serial'], r['doc_no'] = n, r['doc_no'] or f'연습-{year}-{n:04d}'  # the research import kept no 문서번호
    folder.mkdir(parents=True, exist_ok=True)
    # 1) the 원본 목록 to upload: the system export's sheet name, title row and 11 headers
    wb = Workbook()
    ws = wb.active
    ws.title = ORIGINAL_SHEET
    ws.append([ORIGINAL_SHEET])
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(ORIGINAL_NAMES))
    ws.append(ORIGINAL_NAMES)
    for c in ws[2]:
        c.font = Font(bold=True)
        c.fill = PatternFill('solid', fgColor='DDE6F1')
    for r in rows:
        ws.append([r['serial'], '', r['folder_title'], r['doc_no'], r['title'], r['department'], r['production_date'],
                   '결재·접수문서', '비공개', r['electronic_status'], '전자문서'])
    for col, w in zip('ABCDEFGHIJK', [6, 18, 24, 24, 50, 22, 12, 14, 9, 9, 11]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = 'A3'
    wb.save(folder / FILES[0])
    # 2) the answers: this app's 심의서(최종) of the 60 records with their final 공개구분
    items, reviews = [], {}
    for i, r in enumerate(r for r in rows if r['department']):
        items.append({'i': i, 'serial': r['serial'], 'doc_no': r['doc_no'], 'date': r['production_date'], 'folder_title': r['folder_title'],
                      'title': r['title'], 'department': r['department'], 'electronic_status': r['electronic_status']})
        reviews[str(i)] = {'decision': r['decision'], 'codes': parse_codes(r['codes']) if r['decision'] != '공개' else [],
                           'limit': r['limit_text'] if r['decision'] == '부분공개' else ''}
    body, rep = review.write(items, reviews, review.DEFAULT_SHEETS)
    (folder / FILES[1]).write_bytes(body)
    info = {'rows': len(rows), 'records': len(items), 'blank_department': len(blank), 'production_year': production_year,
            'year': year, 'sheets': rep['sheets'], 'truth': dict(Counter(r['decision'] for r in reviews.values())),
            'made_from': '과거 기록 저장소'}
    (folder / 'samples.json').write_text(json.dumps(info, ensure_ascii=False, indent=1))
    return info
