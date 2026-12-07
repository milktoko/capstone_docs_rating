"""비공개 대상정보 세부기준 판(version) 관리 — 법 개정·기준 개정에 대비.

The research criteria (HWP 「비공개 대상정보 세부기준」, 정보공개법 제9조제1항 각 호) are the original version and stay
read-only. A specialist edits a version (총칙 문구, 조항 표기, 호 번호, 세부항목 추가·삭제·문구) and saves it as a new
version with its own 시행일; versions are never edited in place. A list judged for evaluation year Y uses the latest
version in effect by the end of Y.

How versions meet the frozen AI:
- 총칙(호) carries `model_code`: which 호 score of the AI reason model feeds it. After a law renumbering, the clause
  keeps model_code and changes `code` (the 호 number shown and written to the 심의서).
- 세부항목 keep their id across versions. The topic rules of the AI point at the original ids 6-1~6-5; when such an
  item is deleted in a version the AI candidate is dropped, and when its wording changed the candidate is marked
  "문구가 바뀜, 규칙은 이전 문구 기준".
"""
from __future__ import annotations

import copy
import json
import re
import threading
from datetime import date, datetime
from pathlib import Path

ORIGINAL = 'v-original'
SHORT = {
    'JBNU-9-1-1': '법령상 비밀', 'JBNU-9-1-2': '국가안보·국방·외교', 'JBNU-9-1-3': '생명·신체·재산 보호',
    'JBNU-9-1-4': '재판·수사·형 집행', 'JBNU-9-1-5': '감사·시험·인사·의사결정 과정',
    'JBNU-9-1-6': '개인 사생활 정보', 'JBNU-9-1-7': '법인·단체 영업비밀', 'JBNU-9-1-8': '부동산 투기 등 특정인 이익',
    'JBNU-9-1-6-1': '민원인 개인정보', 'JBNU-9-1-6-2': '교직원 주소·학력 등', 'JBNU-9-1-6-3': '인사관리 과정의 공무원 개인정보',
    'JBNU-9-1-6-4': '포상·대부·보상금 등의 인적사항', 'JBNU-9-1-6-5': '수험생 성적·주소', 'JBNU-9-1-6-6': '기타 개인정보(포괄)',
}
RULE_ITEMS = ('JBNU-9-1-6-1', 'JBNU-9-1-6-2', 'JBNU-9-1-6-3', 'JBNU-9-1-6-4', 'JBNU-9-1-6-5')
FIELD_NAMES = {'code': '호 번호', 'law_ref': '조항 표기', 'short': '짧은 이름', 'text': '원문', 'model_code': 'AI 호 점수 연결',
               'label': '번호', 'exceptions': '예외(다만)', 'clause': '속한 호'}


def _clean(q):
    return re.sub(r'[ \t]+', ' ', q or '').strip()


def from_inventory(inv):
    """Editable criteria document from the research inventory (the original version)."""
    clauses = [{'id': c['clause_id'], 'code': c['reason_code'], 'model_code': c['reason_code'],
                'law_ref': c.get('article_reference_as_written') or f"(제9조제1항{c['reason_code']}호)",
                'short': SHORT.get(c['clause_id'], c.get('researcher_label') or ''), 'text': _clean(c['exact_quote']),
                'checklist': c.get('researcher_checklist') or []} for c in inv['clauses']]
    items = []
    for x in inv['criteria']:
        parts = x['criterion_id'].split('-')
        label = parts[4] + ('-' + {'ga': '가', 'na': '나', 'da': '다'}.get(parts[5], parts[5]) if len(parts) > 5 else '')
        items.append({'id': x['criterion_id'], 'clause': x['clause_id'], 'label': label, 'parent': x['parent_id'],
                      'short': SHORT.get(x['criterion_id'], ''), 'text': _clean(x.get('own_exact_quote') or x['exact_quote']),
                      'exceptions': [_clean(e['exact_quote']) for e in x.get('exceptions') or []],
                      'checklist': x.get('researcher_checklist') or [],
                      'excluded': x['criterion_id'] == 'JBNU-9-1-6-6'})
    return {'document': {'title': '비공개 대상정보 세부기준', 'effective_date': '2000-01-01',
                         'law': '공공기관의 정보공개에 관한 법률 제9조제1항',
                         'source': inv.get('source_document_name', '비공개 대상정보 세부기준.hwp'),
                         'note': '연구에 쓴 원본. 시행일이 적혀 있지 않은 문서라 가장 앞선 판으로 둡니다.'},
            'clauses': clauses, 'items': items}


def _content_clause(c):
    return {k: c.get(k) for k in ('code', 'law_ref', 'short', 'text', 'model_code')}


def _content_item(x):
    return {'label': x.get('label'), 'short': x.get('short'), 'text': x.get('text'), 'exceptions': list(x.get('exceptions') or []),
            'clause': x.get('clause')}


def diff(base, new):
    show = lambda v: ', '.join(map(str, v)) if isinstance(v, list) else ('' if v is None else str(v))
    out = {'clauses_added': [], 'clauses_removed': [], 'clauses_changed': [], 'added': [], 'removed': [], 'changed': []}
    oc, nc = {c['id']: c for c in base['clauses']}, {c['id']: c for c in new['clauses']}
    for cid, c in nc.items():
        if cid not in oc:
            out['clauses_added'].append({'id': cid, 'name': f"{c['code']}호 {c['short']}"})
        else:
            a, b = _content_clause(oc[cid]), _content_clause(c)
            f = {FIELD_NAMES[k]: [show(a[k]), show(b[k])] for k in a if a[k] != b[k]}
            if f:
                out['clauses_changed'].append({'id': cid, 'name': f"{c['code']}호 {c['short']}", 'fields': f})
    out['clauses_removed'] = [{'id': cid, 'name': f"{c['code']}호 {c['short']}"} for cid, c in oc.items() if cid not in nc]
    oi, ni = {x['id']: x for x in base['items']}, {x['id']: x for x in new['items']}
    name = lambda x, doc: f"{clause_code(doc, x['clause'])}-{x['label']} {x.get('short') or ''}".strip()
    for iid, x in ni.items():
        if iid not in oi:
            out['added'].append({'id': iid, 'name': name(x, new)})
        else:
            a, b = _content_item(oi[iid]), _content_item(x)
            f = {FIELD_NAMES[k]: [show(a[k]), show(b[k])] for k in a if a[k] != b[k]}
            if f:
                out['changed'].append({'id': iid, 'name': name(x, new), 'fields': f})
    out['removed'] = [{'id': iid, 'name': name(x, base)} for iid, x in oi.items() if iid not in ni]
    return out


def clause_code(doc, clause_id):
    c = next((c for c in doc['clauses'] if c['id'] == clause_id), None)
    return c['code'] if c else '?'


class CriteriaStore:
    def __init__(self, folder: Path, inventory: Path):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache = {}
        first = self.folder / f'{ORIGINAL}.json'
        if not first.exists() and inventory.exists():
            doc = from_inventory(json.loads(inventory.read_text()))
            doc['version'] = {'id': ORIGINAL, 'effective_date': doc['document']['effective_date'], 'title': doc['document']['title'],
                              'author': '원본 (연구에 쓴 HWP 세부기준)', 'note': '', 'base': None, 'original': True,
                              'created': datetime.now().strftime('%Y-%m-%d %H:%M')}
            first.write_text(json.dumps(doc, ensure_ascii=False))

    def get(self, vid):
        if vid not in self._cache:
            path = self.folder / f'{vid}.json'
            if not re.fullmatch(r'v[\w-]+', vid or '') or not path.exists():
                raise KeyError(vid)
            self._cache[vid] = json.loads(path.read_text())
        return self._cache[vid]

    def versions(self):
        out = [self.get(p.stem)['version'] for p in sorted(self.folder.glob('v*.json'))]
        return sorted(out, key=lambda v: (not v.get('original'), v['effective_date'], v['created']))

    def original(self):
        return self.get(ORIGINAL)

    def for_year(self, year):
        versions = self.versions()
        usable = [v for v in versions if v['effective_date'] <= f'{year}-12-31']
        return self.get((usable or versions[:1])[-1]['id'])

    def build(self, base_id, draft, title, effective_date, author, note):
        """draft: {document: {law?}, clauses: [...], items: [...]} -> (doc, changes). Raises ValueError for the user."""
        base = self.get(base_id)
        try:
            if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', effective_date or ''):
                raise ValueError
            date.fromisoformat(effective_date)
        except ValueError:
            raise ValueError('시행일을 2027-01-01 형식으로 넣어 주세요.')
        if not (title or '').strip():
            raise ValueError('세부기준 제목을 넣어 주세요.')
        clauses, codes, ids = [], set(), set()
        known_clause = {c['id'] for v in self.versions() for c in self.get(v['id'])['clauses']}
        for c in draft.get('clauses') or []:
            code = c.get('code')
            if not isinstance(code, int) or not 1 <= code <= 30:
                raise ValueError('호 번호는 1~30 사이 숫자여야 합니다.')
            if code in codes:
                raise ValueError(f'{code}호가 두 번 있습니다.')
            codes.add(code)
            if not (c.get('text') or '').strip():
                raise ValueError(f'{code}호 총칙 원문이 비어 있습니다.')
            mc = c.get('model_code')
            if mc is not None and (not isinstance(mc, int) or not 1 <= mc <= 8):
                raise ValueError(f'{code}호의 AI 호 점수 연결은 1~8호 중 하나이거나 비워야 합니다.')
            cid = c.get('id') if c.get('id') in known_clause else f'C-{code}-{effective_date}'
            clauses.append({'id': cid, 'code': code, 'model_code': mc, 'law_ref': (c.get('law_ref') or '').strip(),
                            'short': (c.get('short') or '').strip(), 'text': c['text'].strip(),
                            'checklist': [x.strip() for x in c.get('checklist') or [] if x and x.strip()]})
        if not clauses:
            raise ValueError('호(총칙)가 하나도 없습니다.')
        mcs = [c['model_code'] for c in clauses if c['model_code'] is not None]
        if len(mcs) != len(set(mcs)):
            raise ValueError('AI 호 점수 하나를 두 호에 연결할 수 없습니다.')
        clause_ids = {c['id'] for c in clauses}
        old_items = {x['id'] for v in self.versions() for x in self.get(v['id'])['items']}
        seq = (f'X-{effective_date}-{n}' for n in range(1, 100000))
        items = []
        for x in draft.get('items') or []:
            if x.get('clause') not in clause_ids:
                raise ValueError(f"세부항목 '{x.get('label')}'이 속한 호가 없습니다.")
            if not (x.get('text') or '').strip():
                raise ValueError(f"세부항목 '{x.get('label')}'의 원문이 비어 있습니다.")
            iid = x.get('id') if x.get('id') in old_items and x.get('id') not in ids else next(seq)
            ids.add(iid)
            items.append({'id': iid, 'clause': x['clause'], 'label': (x.get('label') or '').strip(), 'parent': x.get('parent'),
                          'short': (x.get('short') or '').strip(), 'text': x['text'].strip(),
                          'exceptions': [e.strip() for e in x.get('exceptions') or [] if e and e.strip()],
                          'checklist': [e.strip() for e in x.get('checklist') or [] if e and e.strip()],
                          'excluded': bool(x.get('excluded'))})
        doc = {'document': dict(copy.deepcopy(base['document']), title=title.strip(), effective_date=effective_date,
                                law=((draft.get('document') or {}).get('law') or base['document'].get('law') or '').strip(),
                                note=''),
               'clauses': sorted(clauses, key=lambda c: c['code']), 'items': items}
        changes = diff(base, doc)
        doc['version'] = {'effective_date': effective_date, 'title': title.strip(), 'author': (author or '').strip(),
                          'note': (note or '').strip(), 'base': base_id, 'original': False, 'changes': changes}
        return doc, changes

    def save(self, doc):
        with self._lock:
            vid, n = f"v{doc['version']['effective_date']}", 1
            while (self.folder / f'{vid}.json').exists():
                n += 1
                vid = f"v{doc['version']['effective_date']}-{n}"
            doc['version'].update(id=vid, created=datetime.now().strftime('%Y-%m-%d %H:%M'))
            tmp = self.folder / f'{vid}.json.tmp'
            tmp.write_text(json.dumps(doc, ensure_ascii=False))
            tmp.replace(self.folder / f'{vid}.json')
            self._cache[vid] = doc
        return doc['version']

    def delete(self, vid):
        if self.get(vid)['version'].get('original'):
            raise ValueError('원본 세부기준은 지울 수 없습니다.')
        with self._lock:
            (self.folder / f'{vid}.json').unlink()
            self._cache.pop(vid, None)


def apply_version(ev, doc, original):
    """Map the AI evidence (written against the original criteria) onto a criteria version.

    ev: flattened evidence of one record (codes = AI 호 numbers as model codes, items = original item ids).
    Adds ev['shown_codes'] (호 numbers of this version), ev['shown_items'] and ev['version_notes'].
    """
    by_model = {c['model_code']: c for c in doc['clauses'] if c.get('model_code') is not None}
    items = {x['id']: x for x in doc['items']}
    orig_items = {x['id']: x for x in original['items']}
    notes, shown_codes, shown_items = [], [], []
    for mc in ev['codes']:
        c = by_model.get(mc)
        if c is None:
            notes.append(f'AI가 찾은 {mc}호 후보는 이 세부기준 판에 연결된 호가 없어 빼었습니다.')
        else:
            shown_codes.append(c['code'])  # a renumbering is reported once per job (mapping_notes), not per record
    for iid in ev['items']:
        x = items.get(iid)
        if x is None:
            notes.append(f"AI가 찾은 세부항목 {iid.replace('JBNU-9-1-', '')}은 이 판에서 삭제되어 빼었습니다.")
            continue
        if not any(c['id'] == x['clause'] and c.get('model_code') in ev['codes'] for c in doc['clauses']):
            notes.append(f"세부항목 {clause_code(doc, x['clause'])}-{x['label']}이 속한 호가 AI 호 후보와 연결되지 않아 빼었습니다.")
            continue
        shown_items.append(iid)
        o = orig_items.get(iid)
        if o and (o['text'] != x['text'] or o['exceptions'] != x['exceptions']):
            notes.append(f"세부항목 {clause_code(doc, x['clause'])}-{x['label']}의 문구가 바뀌었습니다. AI 업무맥락 규칙은 이전 문구로 만들어졌으니 원문을 직접 확인해 주세요.")
    ev['shown_codes'], ev['shown_items'], ev['version_notes'] = shown_codes, shown_items, notes
    return ev


def mapping_notes(doc):
    """Job-level notes on how the AI's 호 scores meet this version (renumbered or unlinked clauses)."""
    notes = []
    for c in doc['clauses']:
        mc = c.get('model_code')
        if mc is not None and mc != c['code']:
            notes.append(f"이 판에서는 AI의 예전 {mc}호 점수가 {c['code']}호({c['short']})로 연결됩니다.")
    linked = {c.get('model_code') for c in doc['clauses']}
    if 6 not in linked:
        notes.append('이 판에는 AI의 6호(개인 사생활) 점수가 연결된 호가 없어 근거 후보를 내지 않습니다.')
    return notes
