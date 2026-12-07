"""공개재분류 심의서(최종) 내려받기 — '2024년도 비공개 기록물 공개재분류 심의서(최종).xlsx'와 같은 모양으로 만든다.

  총괄 시트      부서 시트마다 건수·공개·부분공개·비공개 (사람이 아직 확인하지 않은 기록이 있으면 '미확인' 칸을 덧붙임)
  부서별 시트    제목 줄 + 두 줄 머리글(처리부서·전문요원·심의위원 의견 묶음) + 기록 25칸

칸 채우기: 일련번호~전자여부는 원본 목록 그대로, 처리부서·심의위원 의견은 비움, 전문요원 의견은 사람이 확정·변경한 기록만
(공개여부 1·2·3, 비공개호수, 공개제한 부분, 확인 날짜). AI 판단은 이 파일에 쓰지 않는다(AI 상세 분석 엑셀에만 있음).

어느 생산부서를 어느 시트에 넣을지는 '부서 시트 묶기' 표로 정한다. 기본 표는 2024년 심의서(최종)의 시트 43개와
그 안의 생산부서 87개(2016년 조직 이름)이고, 화면에서 고치면 var/disclosure/review_sheets.json 에 저장되어 모든 작업에 쓰인다.
표에 없는 부서는 '○○ 행정실' → '○○', 마지막 낱말이 같은 시트로 넣고, 그래도 없으면 그 부서 이름으로 새 시트를 만든다.
"""
import io
import json
import re
import unicodedata
from collections import Counter
from copy import copy
from datetime import datetime

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.styles.colors import Color

SUMMARY = '총괄'
DECISION_CODE = {'공개': 1, '부분공개': 2, '비공개': 3}
DEFAULT_SHEETS = [{'name': n, 'departments': d} for n, d in [
    ('교무과', ['교무처 교무과']),
    ('학사지원과', ['교무처 학사관리과']),
    ('학생지원과', ['학생취업지원처 학생과']),
    ('기획조정과', ['기획조정본부 기획과', '기획조정본부 평가지원과']),
    ('총무과', ['사무국 총무과', '총장실']),
    ('재무과', ['사무국 재무과']),
    ('시설과', ['사무국 시설관리과']),
    ('국제협력부', ['대외협력본부 국제협력부']),
    ('언어교육부', ['국제협력본부 언어교육부', '대외협력본부 언어교육부']),
    ('홍보실', ['소통복지본부 홍보실', '홍보실']),
    ('발전지원부', ['대외협력본부 발전지원부', '소통복지본부 발전지원부']),
    ('산학협력실', ['산학연구처 산학협력과']),
    ('연구지원실', ['산학연구처 연구지원과']),
    ('교육혁신부', ['기초교양교육원', '큰사람교육개발원 교양교수학습부']),
    ('취업진로지원과', ['학생취업지원처 취업지원과']),
    ('정보혁신부', ['정보전산원']),
    ('캠퍼스디자인실', ['아트그린캠퍼스조성추진단']),
    ('입학과', ['입학본부 입학관리과', '입학본부 입학전형실']),
    ('간호대학', ['간호대학 행정실']),
    ('공과대학', ['공과대학', '공과대학 행정실', '유연인쇄전자전문대학원행정실']),
    ('농업생명과학대학', ['농업생명과학대학', '농업생명과학대학 행정실', '생명자원과학대학원']),
    ('법학전문대학원', ['법무대학원', '법학연구소', '법학전문대학원', '법학전문대학원행정실']),
    ('사범대학', ['교육대학원', '사범대학', '사범대학 행정실', '전북대학교사범대학교육연수원']),
    ('사회과학대학', ['사회과학대학', '사회과학대학 행정실', '행정대학원']),
    ('상과대학', ['상과대학', '상과대학 행정실']),
    ('생활과학대학', ['생활과학대학', '생활과학대학 행정실']),
    ('수의과대학', ['수의과대학', '수의과대학 행정실']),
    ('예술대학', ['예술대학', '예술대학 행정실']),
    ('의과대학', ['의학전문대학원', '의학전문대학원행정실']),
    ('인문대학', ['인문대학', '인문대학 행정실']),
    ('자연과학대학', ['자연과학대학', '자연과학대학 행정실']),
    ('치과대학', ['치의학전문대학원행정실']),
    ('환경생명자원대학', ['환경생명자원대학', '환경생명자원대학행정실']),
    ('중앙도서관', ['중앙도서관 정보운영과', '중앙도서관 정보지원과']),
    ('창업지원단', ['창업지원단']),
    ('평생교육원', ['평생교육원']),
    ('사대부고', ['사범대학부설고등학교']),
    ('박물관', ['박물관']),
    ('생활관', ['생활관']),
    ('보건소', ['보건진료소']),
    ('공동실험실습관', ['공동실험실습관']),
    ('인수공통전염병연구소', ['인수공통전염병연구소']),
    ('개별연구소 등', ['공학교육혁신센터', '과학문화연구센터', '국제문제연구소', '농업과학기술연구소', '대학신문방송사', '대학원',
                  '물환경연구센터', '반도체물성연구소', '방사선안전관리소', '보육교사교육원', '산학연구처 연구윤리감사실',
                  '삼성문화회관', '순수및응용수학연구소', '실험동물센터', '융합과학연구소', '전북대학교', '환경자원분석인증센터']),
]]


def _k(s):
    return ''.join(unicodedata.normalize('NFC', str(s or '')).split())


def sheet_name(name):
    """A name Excel accepts for a sheet: no []:*?/\\, at most 31 characters, not the 총괄 sheet."""
    name = re.sub(r'[\[\]:*?/\\]', ' ', re.sub(r'\s+', ' ', str(name or ''))).strip()[:31].strip()
    return name if name and name != SUMMARY else f'{name or "부서"} 부서'[:31]


class SheetStore:
    def __init__(self, path):
        self.path = path

    def get(self):
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {'sheets': DEFAULT_SHEETS, 'default': True, 'updated': None}

    def save(self, sheets):
        clean, names, owner = [], set(), {}
        for s in sheets:
            name = re.sub(r'\s+', ' ', s['name']).strip()
            if not name:
                raise ValueError('시트 이름이 비어 있습니다.')
            if name != sheet_name(name):
                raise ValueError(f"시트 이름 '{name}'은 쓸 수 없습니다. 31자 이하로, [ ] : * ? / \\ 없이, '{SUMMARY}'가 아닌 이름으로 넣어 주세요.")
            if name in names:
                raise ValueError(f"시트 이름 '{name}'이 두 번 있습니다.")
            names.add(name)
            deps = []
            for d in s['departments']:
                d = re.sub(r'\s+', ' ', d).strip()
                if not d or d in deps:
                    continue
                if _k(d) in owner:
                    raise ValueError(f"생산부서 '{d}'가 '{owner[_k(d)]}'와 '{name}' 두 시트에 있습니다.")
                owner[_k(d)] = name
                deps.append(d)
            clean.append({'name': name, 'departments': deps})
        if not clean:
            raise ValueError('시트가 하나 이상 있어야 합니다.')
        data = {'sheets': clean, 'default': False, 'updated': datetime.now().strftime('%Y-%m-%d %H:%M')}
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1))
        return data

    def reset(self):
        self.path.unlink(missing_ok=True)
        return self.get()


def placer(sheets):
    """department -> (sheet name, listed in the table?)."""
    exact = {_k(d): s['name'] for s in sheets for d in s['departments']}
    by_key = {_k(s['name']): s['name'] for s in sheets}

    def place(dept):
        k = _k(dept)
        if k in exact:
            return exact[k], True
        base = re.sub(r'행정실$', '', k)
        if base in by_key:
            return by_key[base], False
        words = str(dept or '').split()
        if words and _k(words[-1]) in by_key:
            return by_key[_k(words[-1])], False
        return sheet_name(words[-1] if words else dept), False
    return place


def plan(rows, sheets):
    """Which rows go to which sheet, in the table's order (new sheets after it, in the order first met)."""
    place = placer(sheets)
    order = {s['name']: n for n, s in enumerate(sheets)}
    groups, unlisted, cache = {}, Counter(), {}
    for r in rows:
        d = r['department']
        if d not in cache:
            cache[d] = place(d)
        name, listed = cache[d]
        groups.setdefault(name, []).append(r)
        if not listed:
            unlisted[(d, name)] += 1
    names = sorted(groups, key=lambda n: (order.get(n, len(order)), n not in order))
    return ([(n, groups[n]) for n in names],
            [{'department': d, 'sheet': s, 'n': n, 'new_sheet': s not in order} for (d, s), n in unlisted.most_common()])


# ---------- 엑셀 모양 (2024년 심의서(최종)에서 읽은 글꼴·색·칸 너비) ----------
THIN, MEDIUM = Side(style='thin'), Side(style='medium')
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal='center', vertical='center', wrap_text=True)
TITLE = '비공개기록물 공개재분류심의서'
HEAD = ['일련\n번호', '기록물철', '문서번호', '제목', '생산부서', '생산일자', '공개구분', '전자여부']
GROUP_HEAD = [('I', 'M', '처리부서의견', Color(theme=3, tint=0.7999816888943144)),
              ('N', 'S', '전문요원의견', Color(theme=6, tint=0.7999816888943144)),
              ('T', 'X', '심의위원의견', None)]
SUB_HEAD = ['비공개\n호수\n(ex : 1,2,6,8)', '기록물 상세내용 설명\n(공개제한내용 포함)', '처리부서\n재분류 의견\n(1:공개,\n2:부분공개,\n3:비공개)',
            '처리부서재분류 의견', '의견제출일자\n(yyyy.MM.dd)',
            '비공개호수\n(ex : 1,2,7,8)', '공개제한\n부분', '공개여부\n(1:공개,2:부분공개,3:비공개)', '전문요원 의견',
            '심의회 \n상정여부 \n(비상정:0, \n상정 : 1)', '의견등록일자\n(yyyy.MM.dd)',
            '공개여부\n(1:공개,2:부분공개,3:비공개)', '비공개호수\n(ex : 1,2,7,8)', '공개제한\n부분', '심의위원\n의견', '의견등록일자\n(yyyy.MM.dd)']
WIDTHS = [6.86, 16.29, 25.43, 60.43, 14, 13, 13, 13, 16.29, 26.86, 11.86, 9.14, 13, 15, 26.71, 13, 13, 9.14, 13, 13, 13, 13, 13, 13]
COLS = 'ABCDEFGHIJKLMNOPQRSTUVWX'
NCOL = len(COLS)
F_HEAD = Font(name='맑은 고딕', size=10, bold=True)
F_RECORD = Font(name='굴림', size=10)           # A~H (원본 칸)
F_CODE = Font(name='Arial', size=10)             # 숫자 칸
F_TEXT = Font(name='맑은 고딕', size=10)         # 의견 글 칸
TEXT_COLS = set('JLOQW')
CENTER_COLS = set('AGHIKNPRTU')
YELLOW = PatternFill('solid', fgColor='FFFFFF00')
NUMBER = '_-* #,##0_-;\\-* #,##0_-;_-* "-"_-;_-@_-'


def _int(text):
    return int(text) if str(text).isdigit() else text


def _codes(codes):
    if not codes:
        return None
    return codes[0] if len(codes) == 1 else ','.join(map(str, codes))


def _date(time_text):
    """'2026-06-16 14:05' -> 20260616 (the 2024 심의서 wrote 의견등록일자 as a number)."""
    d = re.sub(r'\D', '', str(time_text or ''))[:8]
    return int(d) if len(d) == 8 else None


def specialist(rv):
    """전문요원 의견 N~S of one human review (None when the record was not reviewed)."""
    if not rv or rv.get('decision') not in DECISION_CODE:
        return [None] * 6
    return [_codes(rv.get('codes') or []), rv.get('limit') or None, DECISION_CODE[rv['decision']], rv['decision'], 0,
            _date(rv.get('time'))]


class _Cells:
    """Styled cells of a write-only sheet. Each look is made once; later cells copy its style ids (fast for 20,000 rows)."""

    def __init__(self):
        self.ids = {}

    def style(self, ws, font=None, fill=None, border=None, align=None, number=None):
        key = (font, fill, border, align, number)
        if key not in self.ids:
            c = WriteOnlyCell(ws)
            for attr, v in (('font', font), ('fill', fill), ('border', border), ('alignment', align), ('number_format', number)):
                if v is not None:
                    setattr(c, attr, v)
            self.ids[key] = c._style
        return self.ids[key]

    @staticmethod
    def with_style(ws, value, style):
        c = WriteOnlyCell(ws, value)
        c._style = copy(style)
        return c

    def __call__(self, ws, value, *look, **named):
        return self.with_style(ws, value, self.style(ws, *look, **named))


def _record_looks():
    out = []
    for c in COLS:
        font = F_RECORD if c in 'ABCDEFGH' else F_TEXT if c in TEXT_COLS else F_CODE
        al = Alignment(horizontal='center' if c in CENTER_COLS else None, vertical='top' if c in 'ABCDEFGH' else 'center')
        out.append((font, al))
    return out


def _department_sheet(ws, rows, reviews, cell):
    for c, w in zip(COLS, WIDTHS):
        ws.column_dimensions[c].width = w
    ws.row_dimensions[1].height = 71.25
    ws.row_dimensions[4].height = 67.5
    ws.append([cell(ws, TITLE, Font(name='맑은 고딕', size=20, bold=True), align=Alignment(horizontal='center', vertical='center'))])
    ws.merged_cells.add(f'A1:{COLS[-1]}1')
    ws.append([])
    fills = [YELLOW] * len(HEAD) + [None] * (NCOL - len(HEAD))
    for a, b, _, color in GROUP_HEAD:
        for k in range(COLS.index(a), COLS.index(b) + 1):
            fills[k] = PatternFill('solid', fgColor=color) if color is not None else None
    groups = {COLS.index(a): label for a, _, label, _ in GROUP_HEAD}
    top = HEAD + [groups.get(k) for k in range(len(HEAD), NCOL)]
    sub = [None] * len(HEAD) + SUB_HEAD
    for values in (top, sub):
        ws.append([cell(ws, v, F_HEAD, fills[k], BOX, CENTER) for k, v in enumerate(values)])
    for c in COLS[:len(HEAD)]:
        ws.merged_cells.add(f'{c}3:{c}4')
    for a, b, _, _ in GROUP_HEAD:
        ws.merged_cells.add(f'{a}3:{b}3')
    looks = [cell.style(ws, font, None, BOX, al) for font, al in _record_looks()]
    put = cell.with_style
    for r in rows:
        values = ([_int(r.get('serial')) or r['i'] + 1, r['folder_title'], r['doc_no'], r['title'], r['department'], r['date'],
                   '비공개', r['electronic_status']] + [None] * 5 + specialist(reviews.get(str(r['i']))) + [None] * 5)
        ws.append([put(ws, v, look) for v, look in zip(values, looks)])


def _summary_sheet(ws, counts, with_open, cell):
    head = ['부서명', '건수', '공개', '부분공개', '비공개'] + (['미확인'] if with_open else [])
    last = len(head)
    ws.column_dimensions['A'].width = 36.29
    for c in 'BCDEF'[:last - 1]:
        ws.column_dimensions[c].width = 14
    ws.row_dimensions[1].height = 36.75
    ws.append([cell(ws, '비공개 기록물 공개재분류 현황', Font(name='맑은 고딕', size=18, bold=True),
                    align=Alignment(horizontal='center', vertical='center'))])
    ws.merged_cells.add(f'A1:{"ABCDEF"[last - 1]}1')
    fill = PatternFill('solid', fgColor=Color(theme=7, tint=0.7999816888943144))
    total = Counter()
    body = [head]
    for name, c in counts:
        total.update(c)
        body.append([name, c['n'], c['공개'], c['부분공개'], c['비공개']] + ([c['open']] if with_open else []))
    body.append(['합계', total['n'], total['공개'], total['부분공개'], total['비공개']] + ([total['open']] if with_open else []))
    end = len(body) - 1
    for r, values in enumerate(body):
        out = []
        for k, v in enumerate(values):
            border = Border(left=MEDIUM if k == 0 else THIN, right=MEDIUM if k == last - 1 else THIN,
                            top=MEDIUM if r == 0 else THIN, bottom=MEDIUM if r == end else THIN)
            out.append(cell(ws, v or None, Font(name='맑은 고딕', size=12, bold=r in (0, end)), fill if r == 0 else None, border,
                            Alignment(horizontal='center', vertical='center') if r == 0 else None,
                            NUMBER if r and k else None))
        ws.append(out)


def write(rows, reviews, sheets):
    """-> (xlsx bytes, report). rows: results.json items (i, serial, folder_title, doc_no, title, department, date, electronic_status)."""
    groups, unlisted = plan(rows, sheets)
    counts, n_open = [], 0
    for name, part in groups:
        c = Counter(n=len(part))
        for r in part:
            rv = reviews.get(str(r['i']))
            d = rv.get('decision') if rv else None
            c[d if d in DECISION_CODE else 'open'] += 1
        n_open += c['open']
        counts.append((name, c))
    wb = Workbook(write_only=True)
    cell = _Cells()
    _summary_sheet(wb.create_sheet(SUMMARY), counts, n_open > 0, cell)
    for name, part in groups:
        _department_sheet(wb.create_sheet(name), part, reviews, cell)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue(), {'sheets': len(groups), 'unreviewed': n_open, 'unlisted': unlisted}


def file_name(year):
    return f'{year}년도 비공개 기록물 공개재분류 심의서(최종).xlsx'
