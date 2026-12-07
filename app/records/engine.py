"""Decision-first kNN wrapped for the web service.

Only the settings of the research model (k, class multipliers, temperature, review threshold) are kept, in
data/records_model.json; it holds no records. Everything learned from labelled records is built per evaluation year
from the case store (app/cases.py) using only cases decided before that year:
- the kNN memory and its feature vocabulary/scaling,
- the linear baseline that feeds the non-disposal (review) score.
It also adds the 3 cases the kNN actually voted with and policy.json context, kept as auxiliary information.
"""
from __future__ import annotations

import json
import re
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
from scipy import sparse
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

import capstone.decision_models as dm
from capstone.common import GT_LABELS
from capstone.decision_delivery import make_outputs, temperature
from capstone.decision_finalize import risk_values
from capstone.decision_selection import adjusted
from capstone.modeling import metadata_text, validate_input

from ..common import VAR
from .policies import flatten
from .policy_search import PolicySearch

ROOT = Path(__file__).resolve().parents[2]
MEMORY_DIR = VAR / 'memory'
SETTINGS = ROOT / 'data/records_model.json'
# The research model's policy explainer is not used (its output never reached the screen); make_outputs only needs
# these two keys of it.
NO_SIDECAR = {'policy_conflict': False, 'evidence_status': 'not_used'}

# The original feature code reads the evaluation year from a literal 2026.
# Inference and memory building are serialized by Engine._lock, so a module-level value is safe.
_YEAR = {'value': 2026}
_numeric_features = dm.numeric_features


def _numeric(rows, year=None):
    return _numeric_features(rows, _YEAR['value'] if year is None else year)


def _categoricals(rows):
    result = []
    for r in rows:
        m = validate_input(r)['metadata']
        age = _YEAR['value'] - m['expiry_year']
        recent = 'recent' if age <= 1 else 'middle' if age <= 4 else 'old'
        result.append({'department': m['department'], 'retention': str(m['retention_years']),
                       'department_retention': m['department'] + '/' + str(m['retention_years']),
                       'department_recency': m['department'] + '/' + recent})
    return result


dm.numeric_features = _numeric
dm.categoricals = _categoricals

DECISION_TEXT = {'폐기': '폐기', '보존기간재책정(10년)': '재책정 10년',
                 '보존기간재책정(30년)': '재책정 30년', '보류': '보류'}

POLICY_STATUS = {
    'agree': ('준칙과 일치', '찾은 준칙 항목의 보존기간으로 계산한 결과가 AI 결정과 같은 방향입니다.'),
    'conflict': ('준칙과 불일치', '찾은 준칙 항목의 보존기간으로 계산한 결과가 AI 결정과 다릅니다. 준칙 원문을 확인해 주세요.'),
    'weak': ('준칙 불확실', '제목만으로는 맞는 준칙 항목을 확신하기 어렵습니다. 아래 후보 중에서 확인해 주세요.'),
    'hold': ('준칙 외 사유 필요', '보류의 실제 사유는 준칙만으로 확인할 수 없습니다.'),
    'none': ('판단 불가', '준칙 항목의 보존기간이 개별 적용이라 계산할 수 없습니다.'),
}
# A top candidate without an exact phrase or rule hit and below this score is shown as 준칙 불확실.
WEAK_SCORE = 0.40
SCHOOL_DEPARTMENTS = ('사대부고', '부설고', '부설중', '부설초')


def _compact(s):
    return re.sub(r'[\s·/()（）,]', '', s)


class NoCases(ValueError):
    def __init__(self, year):
        super().__init__(f'평가연도 {year}년보다 앞선 심의 사례가 없어 판정할 수 없습니다. '
                         '사례 저장소에 이전 연도 심의 결과를 먼저 등록해 주세요.')


def _row(case):
    return {'record_id': case['key'], 'metadata': case['metadata']}


def build_memory(cases, emb, k, say=lambda text: None, risk=None):
    """Fit the original hybrid feature recipe and kNN on past cases. Each case's age features use its own year,
    i.e. how old the record was when it was judged. `risk` is a baseline already fit on the same cases."""
    rows = [_row(c) for c in cases]
    say(f'사례 {len(cases):,}건으로 비교 기준 만드는 중 (약 30초)')
    groups = {}
    for i, c in enumerate(cases):
        groups.setdefault(c['year'], []).append(i)
    builder = dm.FeatureBuilder('hybrid')
    builder.svd = None
    builder.vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), max_features=60000, sublinear_tf=True)
    builder.vectorizer.fit([dm.title_text(r) for r in rows])
    cats, nums = [], []
    for year, idx in groups.items():
        _YEAR['value'] = year
        sub = [rows[i] for i in idx]
        cats += dm.categoricals(sub)
        nums.append(dm.numeric_features(sub))
    builder.dictvec = DictVectorizer().fit(cats)
    builder.scaler = StandardScaler().fit(np.vstack(nums))
    parts, order = [], []
    for year, idx in groups.items():
        _YEAR['value'] = year
        parts.append(builder.transform([rows[i] for i in idx], emb[idx]))
        order += idx
    x = sparse.vstack(parts, format='csr')[np.argsort(order)]
    labels = [c['label'] for c in cases]
    # The research kNN (capstone.decision_models.Neighbor) multiplies sparse matrices whose last columns are the
    # dense 1024-d embedding, which is very slow for tens of thousands of cases. Keep the normalised memory split
    # into its sparse part and a dense embedding block instead; the similarities are the same.
    xn = normalize(x).tocsr()
    dim = emb.shape[1]
    knn = SimpleNamespace(k=k, y=np.array([GT_LABELS.index(l) for l in labels]), dim=dim,
                          sparse_t=xn[:, :-dim].T.tocsr(), dense=xn[:, -dim:].toarray().astype(np.float32))
    del xn
    # Same recipe as the research model's risk_baseline, fit on the same past cases.
    if risk is None and '폐기' in labels and len(set(labels)) > 1:
        say(f'사례 {len(cases):,}건으로 보존 필요 점수 분류기 학습 중 (1~2분, 사례가 바뀐 뒤 한 번만)')
        risk = make_pipeline(TfidfVectorizer(analyzer='char', ngram_range=(2, 5), max_features=60000, sublinear_tf=True),
                             LogisticRegression(C=4.0, class_weight='balanced', max_iter=1200, random_state=20261005))
        risk.fit([metadata_text(r) for r in rows], labels)
    counts = Counter(c['year'] for c in cases)
    info = {'n': len(cases), 'years': {str(y): counts[y] for y in sorted(counts)},
            'labels': {DECISION_TEXT[l]: n for l, n in Counter(labels).items()},
            'built': datetime.now().strftime('%Y-%m-%d %H:%M')}
    return SimpleNamespace(builder=builder, knn=knn, risk=risk, cases=cases, info=info)


def knn_similarities(knn, x):
    q = normalize(x).tocsr()
    return (q[:, :-knn.dim] @ knn.sparse_t).toarray() + q[:, -knn.dim:].toarray().astype(np.float32) @ knn.dense.T


def knn_vote(knn, sims):
    """Neighbor.predict_proba on precomputed similarities: softmax(20·sim) vote of the k most similar cases."""
    k = min(knn.k, sims.shape[1])
    part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(sims, part, axis=1)
    order = np.lexsort((part, -vals), axis=1)  # most similar first, lower case index on ties
    ids = np.take_along_axis(part, order, axis=1)
    w = softmax(np.take_along_axis(sims, ids, axis=1) * 20, axis=1)
    p = np.column_stack([(w * (knn.y[ids] == c)).sum(1) for c in range(4)])
    p = np.maximum(p, 1e-12)
    return p / p.sum(1, keepdims=True), ids


def rule_task_ids(original_tasks, policy_task_names):
    """Business rules with the ids of the tasks they point at. semantic_rules_v5 name U2024-ORG-* policies
    (policy_task_names: U2024-ORG-* -> 업무명) and app_rules name tasks; both are resolved against the original
    policy, whose task ids later versions keep."""
    by_name = {_compact(t['name']): t['id'] for t in original_tasks}
    id_of = {pid: by_name[_compact(name)] for pid, name in policy_task_names.items()}
    rules = json.loads((ROOT / 'data/semantic_rules_v5.json').read_text())['rules']
    out = [dict(r, task_ids=[id_of[pid] for pid in r['policy_ids'] if pid in id_of]) for r in rules]
    for r in json.loads((ROOT / 'data/app_rules.json').read_text())['rules']:
        out.append(dict(r, task_ids=[by_name[_compact(n)] for n in r['task_names']]))
    return out


def load_rules(tasks, rules):
    """Rules for one policy version; a rule pointing only at deleted tasks drops out."""
    pos = {t['id']: i for i, t in enumerate(tasks)}
    out = [dict(r, task_indices=[pos[t] for t in r['task_ids'] if t in pos]) for r in rules]
    return [r for r in out if r['task_indices']]


def policy_implication(m, retention, year):
    """What the 2024 rule table alone implies for this record: (code, years, text).

    Expiry is checked before the longer-period case: an old record whose policy period has also passed is
    disposable even when the policy period is longer than its current one (app/static/index.html policyOutcome).
    """
    years = retention.get('years')
    if retention.get('type') in ('permanent', 'semi_permanent'):
        return 'extend', None, f"준칙상 {retention['label']} 보존 업무 → 보존기간 연장 대상"
    if years is None:
        return 'unknown', None, '준칙상 개별 적용'
    end = m['production_year'] + years
    if end < year:
        return 'dispose', years, f'준칙 기간({years}년) 적용 시 {end}년 만료 → 이미 경과, 폐기 대상'
    if years > m['retention_years']:
        return 'reset', years, f'준칙 기간({years}년) 적용 시 {end}년 만료 → 재책정 {years}년 대상'
    return 'keep', years, f'준칙 기간({years}년) 아직 경과 전'


def compare_with_policy(decision_label, code, years):
    if decision_label == '보류':
        return 'hold'
    if code == 'unknown':
        return 'none'
    if decision_label == '폐기':
        return 'agree' if code == 'dispose' else 'conflict'
    target = int(decision_label.split('(')[1].rstrip('년)'))
    if (code == 'reset' and years == target) or (code == 'extend' and target == 30):
        return 'agree'
    return 'conflict'


class Engine:
    def __init__(self, cases, policies, device='cpu'):
        self.settings = json.loads(SETTINGS.read_text(encoding='utf-8'))
        if self.settings['class_order'] != list(GT_LABELS):
            raise RuntimeError('data/records_model.json class_order differs from capstone.common.GT_LABELS')
        self.k = self.settings['k']
        self.cases = cases
        self._memories = {}  # (evaluation year, recent) -> (case store state, memory), least recently used first
        self.policies = policies
        self._rules = rule_task_ids(flatten(policies.original()), self.settings['policy_task_names'])
        self._searches = {}  # policy version id -> SimpleNamespace(version, tasks, search)
        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer(str(ROOT / 'models/bge-m3'), device=device, local_files_only=True)
        self.encoder.max_seq_length = 512
        self.device = device
        self._lock = threading.Lock()

    def _memory(self, year, recent=None, say=lambda text: None):
        """Memory from cases before `year` (only the `recent` latest case years when given), rebuilt only when those
        cases change. Call with self._lock held. The slow part, the risk baseline, is also kept on disk so a
        restart does not refit it."""
        years = self.cases.years(year, recent)
        state = self.cases.state(year, years)
        key = (year, recent)
        hit = self._memories.pop(key, None)
        if hit and hit[0] == state:
            self._memories[key] = hit
            return hit[1]
        say('참고할 과거 심의 사례 불러오는 중')
        cases, emb = self.cases.load(years)
        if not cases:
            raise NoCases(year)
        missing = [i for i, e in enumerate(emb) if e is None]
        for start in range(0, len(missing), 2048):
            say(f'새로 들어온 사례 읽는 중 {start:,} / {len(missing):,}건')
            part = missing[start:start + 2048]
            new = self.encoder.encode([metadata_text(_row(cases[i])) for i in part], batch_size=32,
                                      normalize_embeddings=True, show_progress_bar=False)
            self.cases.save_embeddings([cases[i]['key'] for i in part], new)
            for i, e in zip(part, new):
                emb[i] = e
        saved = MEMORY_DIR / f"risk_{year}_{recent or 'all'}.joblib"
        risk = None
        if saved.exists():
            stored = joblib.load(saved)
            risk = stored['risk'] if stored['state'] == state else None
        memory = build_memory(cases, np.vstack(emb).astype(np.float32), self.k, say, risk)
        if risk is None and memory.risk is not None:
            MEMORY_DIR.mkdir(parents=True, exist_ok=True)
            tmp = saved.with_suffix('.tmp')
            joblib.dump({'state': state, 'risk': memory.risk}, tmp)
            tmp.replace(saved)
        if len(self._memories) >= 3:  # each memory holds its case matrix (up to several hundred MB)
            self._memories.pop(next(iter(self._memories)))
        self._memories[key] = (state, memory)
        return memory

    def policy_for(self, year, vid=None):
        """Policy version `vid`, or the one in effect for `year`, with its search index. Versions never change once
        saved."""
        try:
            policy = self.policies.get(vid) if vid else self.policies.for_year(year)
        except KeyError:
            raise ValueError('선택한 준칙 판이 지워져 판정할 수 없습니다. 다른 판을 골라 다시 판정해 주세요.')
        vid = policy['version']['id']
        if vid not in self._searches:
            tasks = flatten(policy)
            self._searches[vid] = SimpleNamespace(version=policy['version'], tasks=tasks,
                                                  search=PolicySearch(tasks, self.encoder, load_rules(tasks, self._rules)))
        return self._searches[vid]

    def memory_info(self, year, recent=None, say=lambda text: None):
        with self._lock:
            return self._memory(year, recent, say).info

    def prepared(self):
        """Memories in RAM, with what they were built from and whether they are still current."""
        items = sorted(list(self._memories.items()), key=lambda kv: (kv[0][0], kv[0][1] or 0))  # snapshot: a job may be adding one
        return [dict(memory.info, year=year, recent=recent,
                     current=self.cases.state(year, self.cases.years(year, recent)) == state)
                for (year, recent), (state, memory) in items]

    def predict(self, rows, year, progress=None, chunk=256, say=lambda text: None, recent=None, policy=None):
        """recent: use only the latest `recent` case years before `year` (None: all). policy: policy version id
        (None: the version in effect for `year`)."""
        # The memory is resolved once, so cases registered meanwhile do not mix into one job; memories are never
        # changed in place. Lock per chunk so other work is not stuck behind a long batch job.
        if self._lock.locked():
            say('AI가 과거 심의 사례로 비교 기준을 만드는 중 (서버 시작이나 사례 변경 뒤 한 번, 2~3분)')
        with self._lock:
            memory = self._memory(year, recent, say)
        out = []
        for start in range(0, len(rows), chunk):
            with self._lock:
                _YEAR['value'] = year
                out += self._predict_chunk(rows[start:start + chunk], year, memory, self.policy_for(year, policy))
            if progress:
                progress(min(start + chunk, len(rows)), len(rows))
        return out, memory.info

    def _predict_chunk(self, rows, year, memory, policy):
        emb = self.encoder.encode([metadata_text(r) for r in rows], batch_size=32,
                                  normalize_embeddings=True, show_progress_bar=False)
        x = memory.builder.transform(rows, emb)
        sims = knn_similarities(memory.knn, x)
        votes, top = knn_vote(memory.knn, sims)
        raw = adjusted(votes, self.settings['multipliers'])
        p = temperature(raw, self.settings['calibration']['temperature'])
        risk = risk_values({'risk_baseline': memory.risk}, rows, raw) if memory.risk is not None else None
        outputs = make_outputs(rows, p, [NO_SIDECAR] * len(rows), self.settings, risk)
        found = policy.search.search([r['metadata']['title'] for r in rows], [r['metadata']['department'] for r in rows], k=3)
        return [self._present(o, sims[i, top[i]], top[i], year, found[i], memory.cases, policy) for i, o in enumerate(outputs)]

    def _task_view(self, c, m, year, tasks):
        t = tasks[c['index']]
        code, years, text = policy_implication(m, t['retention'], year)
        why = ('제목에 준칙 단어 포함' if c['exact'] else '업무 규칙 일치' if c['rule']
               else '부서 기본 업무' if c['department_default'] else '내용 유사')
        return {'task_id': t['id'], 'name': t['name'], 'sub_function': t['sub_function'], 'retention': t['retention']['label'],
                'description': t['description'], 'record_types': t['record_types'],
                'page': (t.get('source_check') or {}).get('detailed_page'),
                'score': round(c['score'], 3), 'why': why, 'strong': c['exact'] or c['rule'],
                'department_default': c['department_default'], 'policy_only': text, '_code': code, '_years': years}

    def _present(self, o, sims, ids, year, found, cases, policy_version):
        m = o['metadata']
        conf = o['confidence']
        weights = np.exp(20 * (sims - sims.max()))
        weights /= weights.sum()
        neighbors = [{**cases[int(j)]['metadata'], 'committee': DECISION_TEXT[cases[int(j)]['label']], 'year': cases[int(j)]['year'],
                      'similarity': round(float(s), 3), 'vote_weight': round(float(w), 3)}
                     for j, s, w in zip(ids, sims, weights)]
        reasons = []
        for r in o['review_reasons']:
            if r == 'classification_confidence_below_operating_point':
                if o['decision_label'] == '폐기':
                    reasons.append(f"폐기로 예측했지만 보존해야 할 가능성 점수({conf['non_disposal_score']:.2f})가 기준 {self.settings['risk_threshold']}보다 높습니다.")
                else:
                    reasons.append(f"결정 점수({conf['decision_score']:.2f})가 0.5보다 낮아 판단이 불확실합니다.")
            # 'reference_policy_conflict' came from the old policy matcher and is no longer used.
        views = [self._task_view(c, m, year, policy_version.tasks) for c in found]
        policy = views[0]
        school = any(x in m['department'] for x in SCHOOL_DEPARTMENTS)
        policy['weak'] = school or (not policy['strong'] and not policy['department_default'] and policy['score'] < WEAK_SCORE)
        policy['note'] = '부설학교 기록은 대학 공통업무 준칙이 아닌 별도 준칙 적용 대상일 수 있습니다.' if school else None
        agreement = compare_with_policy(o['decision_label'], policy['_code'], policy['_years'])
        kind = 'weak' if policy['weak'] and agreement in ('agree', 'conflict') else agreement
        status_label, status_text = POLICY_STATUS[kind]
        policy['agreement'] = agreement
        policy['retain_warning'] = (f"AI는 폐기로 예측했지만 준칙 '{policy['name']}'({policy['retention']})에 따르면 더 오래 보존해야 할 수 있습니다."
                                    if o['decision_label'] == '폐기' and policy['_code'] in ('reset', 'extend') and not policy['weak'] else None)
        # A review trigger: judged with only earlier cases (2026 list, 2024 cases) it caught 110 of 165 dangerous
        # disposals for 15% of rows, against 4 for model confidence alone (scripts/eval_policy_review.py).
        if policy['retain_warning']:
            reasons.append(policy['retain_warning'])
        for v in views:
            v.pop('_code'), v.pop('_years')
        policy['candidates'] = [{k: v[k] for k in ('task_id', 'name', 'retention', 'score', 'why', 'policy_only')} for v in views]
        policy['version'] = {k: policy_version.version[k] for k in ('id', 'title', 'effective_date')}
        return {
            'record_id': o['record_id'], 'metadata': m,
            'decision': o['decision_label'], 'decision_text': DECISION_TEXT[o['decision_label']],
            'decision_score': round(conf['decision_score'], 4),
            'non_disposal_score': round(conf['non_disposal_score'], 4),
            'class_scores': {DECISION_TEXT[k]: round(v, 4) for k, v in conf['class_scores'].items()},
            'review_required': bool(reasons), 'review_reasons': reasons,
            'policy_status': kind, 'policy_status_label': status_label, 'policy_status_text': status_text,
            'policy': policy, 'neighbors': neighbors,
        }
