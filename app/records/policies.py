"""보존기간 준칙 판(version) 관리.

data/policy.json (2024-01-01 시행, PDF에서 변환) is the first version and stays read-only. A records specialist edits a
version in the app and saves the result as a new version with its own 시행일; versions are never edited in place, so
past results stay explainable. A list judged for evaluation year Y uses the latest version in effect by the end of Y.

Unit tasks keep their id across versions, so the business rules that point at a task survive a rename. A task whose
content is unchanged keeps its link to the page of the original PDF; edited or new tasks have none.
"""
from __future__ import annotations

import copy
import json
import re
import threading
from datetime import date, datetime
from pathlib import Path

RETENTIONS = {'1년': ('fixed_years', 1), '3년': ('fixed_years', 3), '5년': ('fixed_years', 5), '10년': ('fixed_years', 10),
              '30년': ('fixed_years', 30), '준영구': ('semi_permanent', None), '영구': ('permanent', None),
              '개별 적용': ('case_specific', None)}
FIELD_NAMES = {'name': '이름', 'retention': '보존기간', 'description': '업무 설명', 'record_types': '기록물 예시',
               'remarks': '비고', 'group': '소기능'}


def compact(s):
    return re.sub(r'\s', '', s or '')


def flatten(policy):
    return [dict(t, sub_function=s['name']) for s in policy['hierarchy']['sub_functions'] for t in s['unit_tasks']]


def _content(t):
    return {'name': t['name'], 'retention': t['retention']['label'], 'description': t.get('description') or '',
            'record_types': list(t.get('record_types') or []), 'remarks': t.get('remarks') or ''}


def diff(base, new):
    """What changed from base to new, by task id."""
    old = {t['id']: t for t in flatten(base)}
    cur = {t['id']: t for t in flatten(new)}
    show = lambda v: ', '.join(v) if isinstance(v, list) else v
    changed = []
    for tid, t in cur.items():
        if tid not in old:
            continue
        a, b = dict(_content(old[tid]), group=old[tid]['sub_function']), dict(_content(t), group=t['sub_function'])
        fields = {FIELD_NAMES[k]: [show(a[k]), show(b[k])] for k in a if a[k] != b[k]}
        if fields:
            changed.append({'id': tid, 'name': t['name'], 'fields': fields})
    brief = lambda t: {'id': t['id'], 'name': t['name'], 'group': t['sub_function'], 'retention': t['retention']['label']}
    old_groups = [s['name'] for s in base['hierarchy']['sub_functions']]
    new_groups = [s['name'] for s in new['hierarchy']['sub_functions']]
    return {'added': [brief(t) for tid, t in cur.items() if tid not in old],
            'removed': [brief(t) for tid, t in old.items() if tid not in cur],
            'changed': changed,
            'groups_added': [g for g in new_groups if g not in old_groups],
            'groups_removed': [g for g in old_groups if g not in new_groups]}


def _text(v):
    return v.strip() if isinstance(v, str) else ('' if v is None else str(v))


def groups_from_json(uploaded, base):
    """Edited groups (the format PolicyStore.build takes) from a policy.json-shaped file. A task keeps its id when
    the file has a known id, otherwise when its name matches an existing task. Retention may be given as the
    {label: ...} object of policy.json or as a plain label such as "10년"."""
    known = {t['id'] for t in flatten(base)}
    by_name = {compact(t['name']): t['id'] for t in flatten(base)}
    groups, claimed = [], set()
    for s in uploaded['hierarchy']['sub_functions']:
        tasks = []
        for t in s['unit_tasks']:
            ret = t.get('retention')
            label = re.sub(r'\s', '', _text(ret.get('label') if isinstance(ret, dict) else ret))
            label = '개별 적용' if label == '개별적용' else label
            name = _text(t.get('name'))
            tid = t.get('id') if t.get('id') in known else by_name.get(compact(name))
            if tid in claimed:  # a copied task or one matched both by id and by name: treat as new
                tid = None
            claimed.add(tid)
            types = t.get('record_types') or []
            tasks.append({'id': tid, 'name': name, 'retention': label, 'description': _text(t.get('description')),
                          'record_types': [_text(x) for x in ([types] if isinstance(types, str) else types)],
                          'remarks': _text(t.get('remarks')) or None})
        groups.append({'name': _text(s['name']), 'tasks': tasks})
    return groups


class PolicyStore:
    def __init__(self, folder: Path, original: Path):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        first = self.folder / 'v2024-01-01.json'
        if not first.exists():
            policy = json.loads(original.read_text())
            policy['version'] = {'id': 'v2024-01-01', 'effective_date': policy['document']['effective_date'],
                                 'title': policy['document']['title'], 'author': '원본 (준칙 PDF 변환)', 'note': '',
                                 'created': datetime.now().strftime('%Y-%m-%d %H:%M'), 'base': None, 'original': True}
            first.write_text(json.dumps(policy, ensure_ascii=False))
        self._cache = {}

    def get(self, vid):
        if vid not in self._cache:
            path = self.folder / f'{vid}.json'
            if not re.fullmatch(r'v[\d-]+', vid) or not path.exists():
                raise KeyError(vid)
            self._cache[vid] = json.loads(path.read_text())
        return self._cache[vid]

    def versions(self):
        out = [self.get(p.stem)['version'] for p in sorted(self.folder.glob('v*.json'))]
        return sorted(out, key=lambda v: (v['effective_date'], v['created']))

    def original(self):
        return self.get('v2024-01-01')

    def for_year(self, year):
        """The latest version in effect by the end of `year` (the earliest version if none is)."""
        versions = self.versions()
        usable = [v for v in versions if v['effective_date'] <= f'{year}-12-31']
        return self.get((usable or versions[:1])[-1]['id'])

    def build(self, base_id, groups, title, effective_date, author, note):
        """New version from edited groups: [{name, tasks: [{id?, name, retention, description, record_types, remarks}]}].
        Returns (policy, changes); raises ValueError with a message for the user."""
        base = self.get(base_id)
        # The date becomes the version id and is compared as text, so only YYYY-MM-DD is accepted.
        try:
            if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', effective_date or ''):
                raise ValueError
            date.fromisoformat(effective_date)
        except ValueError:
            raise ValueError('시행일을 2027-01-01 형식으로 넣어 주세요.')
        if not (title or '').strip():
            raise ValueError('준칙 제목을 넣어 주세요.')
        old = {t['id']: t for t in flatten(base)}
        # New tasks get numbers past every id any version has used, so a new task never inherits the business
        # rules of a deleted one.
        top = max((int(m.group(1)) for v in self.versions() for t in flatten(self.get(v['id']))
                   if (m := re.fullmatch(r'task-(\d+)', t['id']))), default=0)
        new_id = (f'task-{n:03d}' for n in range(top + 1, top + 100000))
        assigned, seen_names, seen_groups, subs, serial = set(), set(), set(), [], 0
        for g in groups:
            gname = (g.get('name') or '').strip()
            if not gname:
                raise ValueError('이름이 빈 소기능이 있습니다.')
            # Exact names: the original policy has '정보공개제 도운영' and '정보공개제도운영' as separate groups.
            if gname in seen_groups:
                raise ValueError(f"소기능 이름 '{gname}'이(가) 두 번 있습니다.")
            seen_groups.add(gname)
            tasks = []
            for t in g.get('tasks') or []:
                name = (t.get('name') or '').strip()
                if not name:
                    raise ValueError(f"'{gname}'에 이름이 빈 단위과제가 있습니다.")
                if compact(name) in seen_names:
                    raise ValueError(f"단위과제 이름 '{name}'이(가) 두 번 있습니다.")
                seen_names.add(compact(name))
                if t.get('retention') not in RETENTIONS:
                    raise ValueError(f"'{name}'의 보존기간을 골라 주세요.")
                kind, years = RETENTIONS[t['retention']]
                serial += 1
                tid = t.get('id') if t.get('id') in old and t.get('id') not in assigned else next(new_id)
                assigned.add(tid)
                task = {'id': tid, 'serial_number': serial, 'name': name, 'name_compact': compact(name),
                        'retention': {'label': t['retention'], 'type': kind, 'years': years},
                        'description': (t.get('description') or '').strip(),
                        'record_types': [x.strip() for x in t.get('record_types') or [] if x and x.strip()],
                        'remarks': (t.get('remarks') or '').strip() or None}
                if tid in old and _content(old[tid]) == _content(task) and old[tid].get('source_check'):
                    task['source_check'] = old[tid]['source_check']
                tasks.append(task)
            if tasks:
                subs.append({'name': gname, 'name_compact': compact(gname), 'unit_tasks': tasks})
        if not subs:
            raise ValueError('단위과제가 하나도 없습니다.')
        policy = copy.deepcopy({k: v for k, v in base.items() if k not in ('hierarchy', 'validation', 'version')})
        policy['document'].update(title=title.strip(), effective_date=effective_date)
        policy['hierarchy'] = {'sub_functions': subs}
        counts = {}
        for t in flatten(policy):
            counts[t['retention']['label']] = counts.get(t['retention']['label'], 0) + 1
        policy['validation'] = {'total_sub_functions': len(subs), 'total_unit_tasks': serial, 'retention_distribution': counts}
        changes = diff(base, policy)
        policy['version'] = {'effective_date': effective_date, 'title': title.strip(), 'author': (author or '').strip(),
                             'note': (note or '').strip(), 'base': base_id, 'original': False, 'changes': changes}
        return policy, changes

    def save(self, policy):
        with self._lock:
            vid, n = f"v{policy['version']['effective_date']}", 1
            while (self.folder / f'{vid}.json').exists():
                n += 1
                vid = f"v{policy['version']['effective_date']}-{n}"
            policy['version'].update(id=vid, created=datetime.now().strftime('%Y-%m-%d %H:%M'))
            tmp = self.folder / f'{vid}.json.tmp'  # a crash mid-write must not leave a broken version file
            tmp.write_text(json.dumps(policy, ensure_ascii=False))
            tmp.replace(self.folder / f'{vid}.json')
            self._cache[vid] = policy
        return policy['version']

    def delete(self, vid):
        policy = self.get(vid)
        if policy['version'].get('original'):
            raise ValueError('원본 준칙은 지울 수 없습니다.')
        with self._lock:
            (self.folder / f'{vid}.json').unlink()
            self._cache.pop(vid, None)
