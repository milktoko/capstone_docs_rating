"""기록물 유형 — 과거 담당자가 나눈 유형을 배워서 자동 제안하기.

과거 유형: 해마다 담당자가 만든 '대상목록(유형별 분류)' 파일(시트 이름 = 유형)을 사례 저장소의 기록마다 적어 둔다
(cases.rtype; scripts/disclosure_import_types.py). 심의 결과 올리기(④) 때는 그 작업에서 확정한 유형이 같이 들어간다.
이름은 해마다 조금씩 달라서(계약 회계 지출 / 계약 회계 …) LABELS 의 이름 하나로 맞춰 적는다.

분류기: 평가연도보다 앞선 해의 과거 유형으로 배운 로지스틱 회귀(BGE-M3 문장 벡터, 판정 때 비슷한 과거 기록을 찾는 그
벡터). 5만 건에 10초쯤이라 과거 유형이 바뀌면 바로 다시 배운다. 판정할 때 기록마다 과거 유형 확률(상위 5개)을 결과에
저장하고, 화면에서는 지금 유형표(유형 나누기 설정)의 '과거 이름' 연결로 확률을 모아 제안한다. 그래서 유형표를 바꾸거나
합치거나 이름을 고쳐도 다시 판정하지 않고 바로 따른다.

정확도(앞선 해로 배우고 다음 해로 시험, scripts/eval_type_association.py · 2026-11-26): 2024년 방식 유형표로 맞춰 2022년
81.4% · 2024년 76.2%(낱말 규칙만은 74.7% · 73.2%). 낱말 규칙과 분류기가 같은 유형을 낸 건은 89~90%가 맞았다. 담당자
스스로도 같은 철을 해마다 63~80%만 같은 유형으로 나눠서, 자동만으로는 이 정도가 한계다. 그래서 둘이 엇갈린 건은
'유형 확인 필요'로 보여 준다.
"""
from __future__ import annotations

import re
import threading

import numpy as np

STRONG = 0.7  # the learner's suggestion wins over the keyword rule from this probability up
TOP = 5


def _sq(s):
    return re.sub(r'\s+', '', str(s or ''))


def canon(sheet):
    """담당자의 유형별 목록 시트 이름 -> 해마다 같은 이름 (2024년에 감사·민원·소송을 합쳤다)."""
    s = _sq(sheet)
    if '감사' in s and ('민원' in s or '소송' in s):
        return '감사·민원·소송'
    for key, name in (('감사', '감사'), ('계약', '계약·회계'), ('회계', '계약·회계'), ('인사', '인사·상훈'), ('기탁', '기탁서'),
                      ('보안', '보안·개인정보보호'), ('개인정보', '보안·개인정보보호'), ('민원', '민원·소송'), ('소송', '민원·소송'),
                      ('학사', '학사·장학'), ('장학', '학사·장학'), ('학생', '학사·장학'), ('총무', '총무'), ('입시', '입시·고시'),
                      ('입학', '입시·고시'), ('시설', '시설·공사'), ('연구', '연구·사업'), ('기타', '기타')):
        if key in s:
            return name
    return re.sub(r'\s+', ' ', str(sheet)).strip()


def day(v):
    if isinstance(v, float):
        import xlrd
        return xlrd.xldate_as_datetime(v, 0).strftime('%Y-%m-%d')
    m = re.search(r'(\d{4})\D?(\d{1,2})\D?(\d{1,2})', str(v or ''))
    return f'{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}' if m else ''


def read_type_list(path):
    """[(유형, 기록물철, 건 제목, 생산부서, 생산일자)] from a 대상목록(유형별 분류) file: every sheet with a 제목 header."""
    path = str(path)
    if path.endswith('.xls'):
        import xlrd
        wb = xlrd.open_workbook(path)
        sheets = [(sh.name, [sh.row_values(i) for i in range(sh.nrows)]) for sh in wb.sheets()]
    else:
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True)
        sheets = [(ws.title, list(ws.iter_rows(values_only=True))) for ws in wb.worksheets]
    out = []
    for name, data in sheets:
        head = next(((i, [_sq(x) for x in r]) for i, r in enumerate(data[:8]) if {'제목', '건제목'} & {_sq(x) for x in r}), None)
        if not head:
            continue
        i, cells = head
        ti = cells.index('건제목') if '건제목' in cells else cells.index('제목')
        fi = next((j for j, x in enumerate(cells) if x in ('철제목', '기록물철')), None)
        di, dt = cells.index('생산부서'), cells.index('생산일자')
        for r in data[i + 1:]:
            if len(r) > ti and _sq(r[ti]):
                out.append((canon(name), str(r[fi] or '') if fi is not None else '', str(r[ti]), str(r[di] or ''), day(r[dt])))
    return out


def match_key(title, department, date):
    return (_sq(title), _sq(department), day(date))


class TypeLearner:
    """Past 유형 → logistic regression per evaluation year (only years before it), retrained when the labels change."""

    def __init__(self, store):
        self.store = store
        self._lock = threading.Lock()
        self._models = {}

    def model(self, year):
        sig = self.store.type_signature(year)
        if not sig:
            return None
        key = (year, sig)
        with self._lock:
            if key not in self._models:
                labels, mat = self.store.type_training(year)
                if len(set(labels)) < 2:
                    return None
                from sklearn.linear_model import LogisticRegression
                m = LogisticRegression(max_iter=3000, C=4.0).fit(mat, labels)
                self._models = {k: v for k, v in self._models.items() if k[0] != year}
                self._models[key] = (m.coef_.astype(np.float32), m.intercept_.astype(np.float32), [str(c) for c in m.classes_])
            return self._models[key]

    def predict(self, vectors, year):
        """[[유형, 확률], …] (상위 TOP개) per row, or None when there are no past 유형 yet."""
        mdl = self.model(year)
        if mdl is None:
            return None
        W, b, classes = mdl
        z = vectors @ W.T + b
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        top = np.argsort(-p, axis=1)[:, :TOP]
        return [[[classes[j], round(float(row[j]), 4)] for j in ix if row[j] >= 0.005] for row, ix in zip(p, top)]


def label_map(types, other):
    """과거 유형 이름 -> 지금 유형표의 유형 (이름이 같거나 그 유형의 '과거 이름'에 있으면)."""
    m = {other: other}
    for t in types:
        m[t['name']] = t['name']
    for t in types:
        for x in t.get('from') or []:
            m.setdefault(x, t['name'])
    return m


def suggest(items, types, other, keyword_cls):
    """(자동 제안 유형, 확인 필요 여부) per row. keyword_cls: standard.classifier(types).
    The learner's type (its probabilities summed over the 과거 이름 of each type) wins when it is sure (>= STRONG);
    otherwise the keyword rule's. 확인 필요 = the two disagree. Rows judged before the learner existed have no
    probabilities: the keyword rule alone, 확인 필요 None (unknown)."""
    m = label_map(types, other)
    auto, check = [], []
    for r in items:
        kw = keyword_cls(r['folder_title'], r['title'])
        tp = r.get('type_p')
        if not tp:
            auto.append(kw)
            check.append(None)
            continue
        agg = {}
        for label, p in tp:
            name = m.get(label)
            if name:
                agg[name] = agg.get(name, 0.0) + p
        if not agg:
            auto.append(kw)
            check.append(True)
            continue
        lt, lp = max(agg.items(), key=lambda x: x[1])
        auto.append(lt if lp >= STRONG else kw)
        check.append(lt != kw)
    return auto, check
