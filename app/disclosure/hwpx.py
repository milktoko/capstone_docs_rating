"""공개재분류 기준서를 실제 기준서 한글 파일을 틀로 삼아 만든다 — rhwp-python 사용.

틀: 기록관이 쓰던 'YYYY년도 비공개기록물 재분류 기준서.hwp'. scripts/disclosure_build_standard_template.py 가 rhwp로 그 파일을
HWPX로 바꾸고, 유형 표 하나와 제목 띠만 남긴 뒤 내용 칸을 모두 비워 models/disclosure/standard/template.hwpx 로 둔다
(원본의 기록 내용은 남기지 않음). 글꼴·글자 모양·표 테두리·칸 너비는 원본 그대로다.

채우기: 제목 띠 → 유형마다 'N. 유형' 문단 + 표(■ 묶음 줄, 항목|내용 줄, 기록물 상세내용은 '❏ 철명' 줄과 설명 줄 한 쌍씩,
맨 아래 비공개 대상정보 줄) → 붙임 비공개대상정보(적용 세부기준 판의 호). 추진계획(안)의 기준서 서식에 있는 '개요' 줄도 넣는다.
마지막에 rhwp로 다시 읽어 검사하고 rhwp의 HWPX 저장으로 내보낸다(읽지 못하면 오류).
"""
import copy
import ctypes
import io
import re
import zipfile
import xml.etree.ElementTree as ET

HP = 'http://www.hancom.co.kr/hwpml/2011/paragraph'
Q = lambda tag: f'{{{HP}}}{tag}'
BAD = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]')
LABELS = ('기록물 유형', '생산기관 및 처리부서', '기록물 제목', '생산년도', '수량', '기록물 상세내용', '기존 공개이력',
          '재분류 검토의견', '비공개 대상정보')
_rhwp = None


def rhwp():
    """rhwp-python 0.8.1 wheel bundles an old FreeType without FT_Palette_Data_Get; load the system one first."""
    global _rhwp
    if _rhwp is None:
        try:
            ctypes.CDLL('libfreetype.so.6', mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
        import rhwp as mod
        _rhwp = mod
    return _rhwp


# ---------- small XML helpers ----------
def _key(s):
    return re.sub(r'\s+', '', s or '')


def text_of(el):
    return ''.join(t.text or '' for t in el.iter(Q('t')))


def direct_text(p):
    """Text of the paragraph itself (not of tables inside it)."""
    return ''.join(t.text or '' for r in p.findall(Q('run')) for t in r.findall(Q('t')))


def _cells(tr):
    return tr.findall(Q('tc'))


def _cell_paras(tc):
    return tc.find(Q('subList')).findall(Q('p'))


def set_lines(tc, lines):
    """Replace the cell text with one paragraph per line, keeping the first paragraph's 문단·글자 모양."""
    sub = tc.find(Q('subList'))
    paras = sub.findall(Q('p'))
    first = paras[0]
    run0 = first.find(Q('run'))
    char = run0.get('charPrIDRef') if run0 is not None else '0'
    for p in paras:
        sub.remove(p)
    for line in (lines or ['']):
        p = ET.SubElement(sub, Q('p'), {k: v for k, v in first.attrib.items()})
        r = ET.SubElement(p, Q('run'), {'charPrIDRef': char})
        t = ET.SubElement(r, Q('t'))
        t.text = BAD.sub('', str(line))


def set_text(p, text):
    """Paragraph text → one run with the paragraph's first text run 글자 모양 (controls such as tables are kept)."""
    runs = p.findall(Q('run'))
    char = next((r.get('charPrIDRef') for r in runs if r.find(Q('t')) is not None), runs[0].get('charPrIDRef') if runs else '0')
    for r in runs:
        for t in r.findall(Q('t')):
            r.remove(t)
        if not len(r):
            p.remove(r)
    r = ET.SubElement(p, Q('run'), {'charPrIDRef': char})
    t = ET.SubElement(r, Q('t'))
    t.text = BAD.sub('', str(text))
    for lsa in p.findall(Q('linesegarray')):  # must stay last
        p.remove(lsa)


def _drop_linesegs(root):
    for parent in root.iter():
        for lsa in parent.findall(Q('linesegarray')):
            parent.remove(lsa)


def _register_ns(data):
    ns = {}
    for _, (prefix, uri) in ET.iterparse(io.BytesIO(data), events=['start-ns']):
        if prefix not in ns:
            ns[prefix] = uri
            ET.register_namespace(prefix, uri)
    return ns


def _zip_read(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return {i.filename: z.read(i.filename) for i in z.infolist()}


def _zip_write(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr(zipfile.ZipInfo('mimetype'), files.get('mimetype', b'application/hwp+zip'), compress_type=zipfile.ZIP_STORED)
        for name, body in files.items():
            if name != 'mimetype':
                z.writestr(name, body, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


# ---------- template ----------
def _role(tr):
    """Row role in a 기준서 table: 'group', a LABELS name, 'pair_name' (❏ 철명 cell only) or 'pair_desc'."""
    cells = _cells(tr)
    if len(cells) == 1:
        span = int(cells[0].find(Q('cellSpan')).get('colSpan'))
        txt = text_of(cells[0]).strip()
        if span > 1 or txt.startswith('■'):
            return 'group'
        return 'pair_name' if txt.startswith('❏') else 'pair_desc'
    k = _key(text_of(cells[0]))
    return next((name for name in LABELS if _key(name) == k), 'other')


def make_template(hwp_path):
    """Blank 기준서 template (HWPX bytes) from a real 기준서 HWP/HWPX: title band + one type table, every content cell emptied."""
    data = rhwp().parse(str(hwp_path)).to_hwpx_bytes()
    files = _zip_read(data)
    _register_ns(files['Contents/section0.xml'])
    root = ET.fromstring(files['Contents/section0.xml'])
    paras = root.findall(Q('p'))
    first = paras[0]
    title_tbl = first.find(f"{Q('run')}/{Q('tbl')}")
    if first.find(f"{Q('run')}/{Q('secPr')}") is None or title_tbl is None:
        raise ValueError('첫 문단에 쪽 설정과 제목 표가 없습니다. 기준서 한글 파일을 넣어 주세요.')
    # the first table with a 기록물 상세내용 row and a 비공개 대상정보 row is the type table
    pick = None
    for i, p in enumerate(paras[1:], 1):
        for tbl in p.iter(Q('tbl')):
            roles = [_role(tr) for tr in tbl.findall(Q('tr'))]
            if '기록물 상세내용' in roles and '비공개 대상정보' in roles:
                pick = (i, p, tbl)
                break
        if pick:
            break
    if not pick:
        raise ValueError("'기록물 상세내용'과 '비공개 대상정보' 줄이 있는 유형 표를 찾지 못했습니다.")
    i, tbl_p, tbl = pick
    # heading: text in the same paragraph as the table, or the closest earlier paragraph with 'N.' text
    if re.match(r'\s*\d+\s*\.', direct_text(tbl_p)):
        head = copy.deepcopy(tbl_p)
        for r in head.findall(Q('run')):
            for t in r.findall(Q('tbl')):
                r.remove(t)
    else:
        head = copy.deepcopy(next(p for p in reversed(paras[1:i]) if re.match(r'\s*\d+\s*\.', direct_text(p))))
    set_text(head, '')
    body = copy.deepcopy(tbl_p)
    for r in body.findall(Q('run')):
        for t in r.findall(Q('t')):
            r.remove(t)
    tbl = body.find(f"{Q('run')}/{Q('tbl')}")
    tbl.find(Q('pos')).set('vertOffset', '0')
    # keep one row of each kind (first group row, a later group row, label rows, one 철명/설명 pair)
    keep, seen = [], set()
    for tr in tbl.findall(Q('tr')):
        role = _role(tr)
        if role == 'group':
            role = 'group' if 'group' not in seen else 'group2'
        if role in seen:
            continue
        seen.add(role)
        keep.append(tr)
        for n, tc in enumerate(_cells(tr)):
            label = n == 0 and len(_cells(tr)) == 2
            if role in ('group', 'group2') or label:
                continue
            set_lines(tc, ['❏' if role in ('pair_name', '기록물 상세내용') else ''])  # ❏ marks a 철명 cell
    for tr in tbl.findall(Q('tr')):
        tbl.remove(tr)
    for r, tr in enumerate(keep):
        tbl.append(tr)
        for tc in _cells(tr):
            tc.find(Q('cellAddr')).set('rowAddr', str(r))
            sz = tc.find(Q('cellSz'))  # the original rows were stretched by hand for their text; let our text set the height
            sz.set('height', str(min(int(sz.get('height')), 2600)))
    roles = [_role(tr) for tr in keep]
    if not {'기록물 상세내용', 'pair_desc', 'pair_name'} <= set(roles):
        raise ValueError('유형 표에서 철명 줄과 설명 줄을 찾지 못했습니다.')
    _cells(keep[roles.index('기록물 상세내용')])[0].find(Q('cellSpan')).set('rowSpan', '3')  # 철명, 설명, 철명
    tbl.set('rowCnt', str(len(keep)))
    set_text(title_tbl.find(f".//{Q('subList')}/{Q('p')}"), '')
    root[:] = [first, head, body]
    _drop_linesegs(root)
    files['Contents/section0.xml'] = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    for name in [n for n in files if n.startswith('Preview/')]:
        files.pop(name)
    out = _zip_write(files)
    rhwp().Document.from_bytes(out)  # must stay readable
    return out


# ---------- fill ----------
def _detail_rows(details):
    """'❏ 철명 : …' blocks → [(name line or None, [description lines])]."""
    blocks, pre, tail = [], [], []
    for line in (details or '').split('\n'):
        if line.strip().startswith('❏'):
            blocks.append([line.strip(), []])
        elif line.strip().startswith('그 밖에') or not blocks:
            (tail if blocks else pre).append(line)
        else:
            blocks[-1][1].append(line)
    rows = [(None, pre)] if any(x.strip() for x in pre) else []
    rows += [(name, desc) for name, desc in blocks]
    if any(x.strip() for x in tail):
        rows.append((None, tail))
    return rows or [(None, [''])]


class _Table:
    def __init__(self, tbl):
        self.tbl = tbl
        self.rows = {}
        for tr in tbl.findall(Q('tr')):
            self.rows.setdefault(_role(tr) if _role(tr) != 'group' or 'group' not in self.rows else 'group2', tr)
        self.out = []

    def row(self, role, *values, group=None):
        tr = copy.deepcopy(self.rows[role])
        cells = _cells(tr)
        if group is not None:
            set_lines(cells[0], [group])
        elif len(cells) == 2:
            if values[0] is not None:
                set_lines(cells[0], [values[0]])
            set_lines(cells[1], str(values[1]).split('\n'))
        else:
            set_lines(cells[0], str(values[0]).split('\n'))
        self.out.append(tr)
        return tr

    def finish(self, tbl_id):
        for tr in self.tbl.findall(Q('tr')):
            self.tbl.remove(tr)
        height = 0
        for r, tr in enumerate(self.out):
            self.tbl.append(tr)
            hs = []
            for tc in _cells(tr):
                tc.find(Q('cellAddr')).set('rowAddr', str(r))
                sz = tc.find(Q('cellSz'))
                if tc.find(Q('cellSpan')).get('rowSpan') == '1':
                    hs.append(int(sz.get('height')))
            height += max(hs or [0])
        self.tbl.set('rowCnt', str(len(self.out)))
        self.tbl.set('id', str(tbl_id))
        self.tbl.find(Q('sz')).set('height', str(height))


def fill(template, std, doc):
    """HWPX bytes of the 기준서 from the blank template, the 기준서 data (standard.make) and the 세부기준 판."""
    files = _zip_read(template)
    _register_ns(files['Contents/section0.xml'])
    root = ET.fromstring(files['Contents/section0.xml'])
    first, head_t, body_t = root.findall(Q('p'))[:3]
    title = std['title'] or std['title_draft']
    title_tbl = first.find(f"{Q('run')}/{Q('tbl')}")
    set_text(title_tbl.find(f".//{Q('subList')}/{Q('p')}"), title)
    out = [first]
    tbl_id = 1900000000

    def section(heading, page_break):
        nonlocal tbl_id
        h = copy.deepcopy(head_t)
        set_text(h, heading)
        h.set('pageBreak', '1' if page_break else '0')
        b = copy.deepcopy(body_t)
        out.extend([h, b])
        tbl_id += 1
        return _Table(b.find(f"{Q('run')}/{Q('tbl')}")), tbl_id

    for k, s in enumerate(std['sections'], 1):
        v = {**s['draft'], **s['saved']}
        t, tid = section(f"{k}. {s['name']}", k > 1)
        t.row('group', group=' ■ 대상 기록물')
        t.row('기록물 유형', None, ' '.join(('■' if n == s['name'] else '□') + n for n in std['types']))
        for label, f in (('생산기관 및 처리부서', 'dept'), ('기록물 제목', 'titles'), ('생산년도', 'years'), ('수량', 'count')):
            t.row(label, None, v[f])
        t.row('group2', group=' ■ 기록물 내용')
        t.row('생산년도', '개요', v['overview'])
        pairs = _detail_rows(v['details'])
        label_tr, n_rows = None, 0
        for name, desc in pairs:
            if name is not None:
                tr = t.row('기록물 상세내용', None, name) if label_tr is None else t.row('pair_name', name)
                label_tr = label_tr if label_tr is not None else tr
                t.row('pair_desc', '\n'.join(desc) or ' ')
                n_rows += 2
            else:
                if label_tr is None:  # a description row cannot carry the label cell: start with an empty 철명 row's look
                    tr = t.row('기록물 상세내용', None, '\n'.join(desc))
                    label_tr = tr
                else:
                    t.row('pair_desc', '\n'.join(desc))
                n_rows += 1
        label_cell = _cells(label_tr)[0]
        label_cell.find(Q('cellSpan')).set('rowSpan', str(n_rows))
        t.row('group2', group=' ■ 재분류 결과')
        t.row('기존 공개이력', None, v['history'])
        t.row('재분류 검토의견', None, v['opinion'])
        t.row('비공개 대상정보', None, v['info'])
        t.finish(tid)
    law = doc['document'].get('law') or '공공기관의 정보공개에 관한 법률 제9조제1항'
    t, tid = section(f'【붙임】비공개대상정보 ({law})', True)
    t.row('group', group=f" ■ 적용 세부기준: {std['criteria']}")
    for c in doc['clauses']:
        t.row('생산년도', f"제{c['code']}호", c['text'])
    t.finish(tid)
    root[:] = out
    for n, p in enumerate(root.iter(Q('p'))):
        p.set('id', str(n))
    _drop_linesegs(root)
    files['Contents/section0.xml'] = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    return finish(_zip_write(files))[0]


def finish(raw):
    """rhwp로 다시 읽어 검사하고 rhwp의 HWPX 저장으로 내보낸다. (bytes, rhwp Document)"""
    d = rhwp().Document.from_bytes(raw, source_uri='standard.hwpx')
    if d.page_count < 1:
        raise ValueError('한글 문서를 만들지 못했습니다 (rhwp가 읽은 쪽이 없음).')
    return d.to_hwpx_bytes(), d
