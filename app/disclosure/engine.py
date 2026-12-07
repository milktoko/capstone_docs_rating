"""Judge an uploaded 공개 재분류 list: decision, evidence, explanations and similar past records.

Output per record (results.json 'rows'): AI 판단은 '비공개 추천' 또는 '검토 필요'뿐이다. 공개·부분공개는 사람만 정한다.
"""
import hashlib
from pathlib import Path

import numpy as np

from .decision import NONPUBLIC, DisclosureModels
from .vendor.phase2_rules import DEFAULT_PHASE2_RULES
from .text import model_metadata
from .vendor.evidence_contract import make_clause_candidate, render_evidence_record
from .vendor.guardrail import selected_codes
from .vendor.refiner import STATUS_KO, Phase2Refiner

MODEL_ID = 'v10.main.bge_reason_C1'
CODE_SCORE_MEANING = ('과거 사유 라벨이 사용 가능한 비공개·부분공개 기록에서 학습한 호수 연관 점수; '
                      '본문 정보 존재·법적 적용·세부항목 정확도의 확률이 아님')
ACTION_TEXT = {NONPUBLIC: '비공개 추천', 1: '검토 필요'}
# path of each record through the decision (shown as "판단 과정")
PATHS = ['문장 모델이 공개 쪽으로 봐서 검토', '위험 점수가 기준보다 높아 검토', '부서 보정으로 검토로 바뀜',
         '위험 점수가 기준 이하라 비공개 추천', '부서 보정으로 비공개 추천이 됨']


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DisclosureEngine:
    def __init__(self, root, device='cpu', say=print):
        self.root = Path(root)
        self.models = DisclosureModels(root, device, say)
        say('공개 재분류: 근거 규칙 읽는 중')
        self.refiner = Phase2Refiner()
        self.inventory = self.refiner.inventory
        if not self.models.trained:
            return
        d = self.models.dir
        # model_id names the decision recipe (the evidence contract accepts only it); which trained files were used is
        # in the hashes.
        self.baseline_provenance = {'model_id': 'v8.anchor_department', 'seed': self.models.config.get('seed', 20261116),
                                    'prediction_artifact_sha256': _sha(d / 'decision/config.json'),
                                    'case_evaluation_status': 'web_upload'}
        self.evidence_provenance = {'status': 'posthoc_guardrail_after_test_inspection',
                                    'protocol_addendum_sha256': _sha(DEFAULT_PHASE2_RULES),
                                    'reason_model_sha256': _sha(d / 'evidence/reason_heads.joblib'),
                                    'reason_selection_sha256': _sha(d / 'evidence/reason_thresholds.json')}

    @property
    def ready(self):
        return self.models.ready

    def status(self):
        return {'ready': self.ready, 'error': self.models.roberta_error, 'device': self.models.device,
                'model': self.models.config.get('model_id'), 'threshold': self.models.config.get('threshold'),
                'departments': len(self.models.known_departments)}

    # ---- evidence (v10 호 gate + v11.2 topic rules), verbatim research logic
    def evidence(self, items, actions, reference, reason):
        thresholds = self.models.reason_thresholds
        queries = [{'record_id': it['row_id'], 'metadata': it['model']} for it in items]
        lexical = self.refiner.lexical_scores(queries)
        out = []
        for i, q in enumerate(queries):
            codes = selected_codes(reason[i], thresholds)
            cp = [{'reason_code': c, 'score': float(reason[i][c - 1]), 'score_meaning': CODE_SCORE_MEANING,
                   'supervision_kind': 'historical_reason_code'} for c in codes]
            clauses = [make_clause_candidate(c, self.inventory, score=float(reason[i][c - 1]),
                                             threshold=thresholds[str(c)], model_id=MODEL_ID) for c in codes]
            old = render_evidence_record(q, int(actions[i]), float(reference[i]), [],
                                         baseline_provenance=self.baseline_provenance, reason_code_predictions=cp,
                                         reason_code_evidence=clauses, evidence_provenance=self.evidence_provenance)
            preds, assess = self.refiner.methods(q, lexical[i], bool(cp), None)
            rec = self.refiner.render(old, q, lexical[i], preds, assess)
            out.append(self._flatten(rec, assess))
        return out

    @staticmethod
    def _flatten(rec, assess):
        contexts, states, exceptions = [], [], []
        for flag in rec['context_check_flags']:
            for cue in flag['negative_cues'] + flag['exception_cues']:
                text = flag['criterion_id'] + ': ' + cue['text']
                if text not in contexts:
                    contexts.append(text)
            for kind, state in flag.get('condition_states', {}).items():
                if state.get('metadata_state') == 'not_mentioned':
                    continue
                name = {'public_consent': '동의 관련 언급', 'deidentification': '비식별·통계 관련 언급'}.get(kind, '조건 관련 언급')
                cues = list(dict.fromkeys(c['text'] for c in state.get('observed_cues', [])))
                text = name + ': ' + state.get('display_label', state.get('metadata_state', '확인 필요'))
                if cues:
                    text += ' — ' + ', '.join(cues)
                if text not in states:
                    states.append(text)
        for clause in rec['reason_code_evidence']:
            for ctx in clause['citation']['same_code_exception_contexts']:
                for exc in ctx['exceptions']:
                    text = ctx['criterion_id'] + ': ' + exc['exact_quote']
                    if text not in exceptions:
                        exceptions.append(text)
        gate = {}
        for cid, a in assess.items():
            pos = list(dict.fromkeys(c['text'] for c in a.get('positive_cues', [])))
            neg = list(dict.fromkeys(c['text'] for c in a.get('negative_cues', []) + a.get('exception_cues', [])))
            gate[cid] = {'supported': bool(a['topic_supported']), 'blocked': bool(a['blocked']),
                         'missing': a.get('missing_roles', []), 'pos': pos, 'neg': neg}
        return {
            'status': STATUS_KO[rec['evidence_status']], 'status_key': rec['evidence_status'], 'reason': rec['reason'],
            'codes': [x['reason_code'] for x in rec['reason_code_predictions']],
            'items': [x['criterion_id'] for x in rec['criteria_evidence']],
            'cues': ['%s: %s' % (x['criterion_id'], ', '.join(c['text'] for c in x['observed_metadata_cues'])) for x in rec['case_explanations']],
            'cond': [x['reason'] for x in rec['case_explanations']],
            'contexts': contexts, 'consent': states, 'exceptions': exceptions,
            'checks': rec['expert_checks'], 'gate': gate,
        }

    # ---- whole batch
    def predict(self, items, year, cases, criteria, original, progress=lambda stage, done=0: None, chunk=2048, types=None):
        """cases: DisclosureCaseStore (similar past records of years < year); criteria: the 세부기준 version used;
        types: typelearn.TypeLearner (과거 유형 확률 per record for the 유형 자동 제안), optional."""
        from .criteria import apply_version
        for it in items:
            it['model'] = model_metadata(it['metadata'])
        results, past = [], {}
        for s in range(0, len(items), chunk):
            part = items[s:s + chunk]
            ms = [it['model'] for it in part]
            sc = self.models.score(ms, lambda stage, _d: progress(stage, s))
            progress('근거 후보 찾기', s)
            ev = [apply_version(e, criteria, original) for e in self.evidence(part, sc['action'], 1 - sc['risk'], sc['reason'])]
            progress('비슷한 과거 기록 찾기', s)
            near, details = cases.neighbors(sc['vectors'], year)
            past.update(details)
            tp = types.predict(sc['vectors'], year) if types is not None else None
            for j, it in enumerate(part):
                a = int(sc['action'][j])
                path = (0 if not sc['eligible'][j] else
                        4 if a == NONPUBLIC and not sc['alone']['v7'][j] else 3 if a == NONPUBLIC
                        else 2 if sc['alone']['v7'][j] else 1)
                results.append({
                    'i': s + j, 'row_id': it['row_id'], 'sheet': it['sheet'], 'row': it['row'], 'serial': it.get('serial', ''),
                    'doc_no': it['doc_no'], 'date': it['production_date'], **it['metadata'],
                    'action': a, 'ai': ACTION_TEXT[a], 'score': round(float(1 - sc['risk'][j]), 4),
                    'risk': float(sc['risk'][j]), 'risk7': float(sc['risk7'][j]),
                    'p': [round(float(x), 4) for x in sc['p'][j]],  # sigmoid of RoBERTa, LR, BGE (public direction)
                    'logits': [float(sc['r'][j]), float(sc['l'][j]), float(sc['b'][j])],
                    'eligible': bool(sc['eligible'][j]), 'path': path,
                    'dept_known': it['model']['department'].strip() in self.models.known_departments,
                    'alone': [bool(sc['alone'][k][j]) for k in ('lr', 'bge', 'roberta', 'v7')],
                    'disagreement': round(float(sc['disagreement'][j]), 4), 'queue_score': float(sc['queue_score'][j]),
                    'ho': [None if np.isnan(x) else round(float(x), 4) for x in sc['reason'][j]],
                    'evidence': ev[j], 'near': near[j], 'type_p': tp[j] if tp else None,
                })
            progress('판정 중', s + len(part))
        review = [r for r in results if r['action'] != NONPUBLIC]
        for rank, r in enumerate(sorted(review, key=lambda r: -r['queue_score']), 1):
            r['rank'] = rank
        return results, past
