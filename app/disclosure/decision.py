"""Disclosure decision model (research recipe v8.anchor_department) without research code.

base logits r (RoBERTa), l (TF-IDF+LR), b (BGE-M3+linear)  -- public-direction logits
  -> 7 disagreement features -> selector (StandardScaler+LR) -> sigmoid calibrator
  -> department calibrator (LR on risk logit + department one-hot) = branch risk
  -> action 2 (비공개 추천) iff r <= 0 and risk <= threshold, otherwise 1 (검토 필요).
The model never outputs 공개 or 부분공개. A threshold of None (no safe point found while training) sends every record
to 검토 필요. The files in models/disclosure/ come from scripts/disclosure_train.py (app/disclosure/train.py), or on
the original server from the research export (scripts/disclosure_build_models.py).
"""
import json
import threading
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit, logit
from sklearn.preprocessing import normalize

from .text import categories, lexical_text, roberta_text

NONPUBLIC, REVIEW = 2, 1
BGE = {'max_seq_length': 256, 'batch_size': 64}  # also before any model is trained (past records are stored with it)
NOT_TRAINED = ('공개 재분류 모델을 아직 학습하지 않았습니다. 과거 기록 저장소에 최종 심의서를 등록한 뒤 서버에서 '
               'scripts/disclosure_train.py 로 학습하고 앱을 다시 시작해 주세요(README).')


def selector_features(r, l, b):
    pp = expit(np.column_stack([r, l, b]))
    return np.column_stack([r, np.abs(r), l, b, np.ptp(pp, axis=1), pp.std(1), pp.mean(1)])


def department_score(department, risk, ms):
    dep = [[m['department'].strip() or '<missing>'] for m in ms]
    x = sparse.hstack([department['scaler'].transform(np.asarray(risk).reshape(-1, 1)),
                       department['encoder'].transform(dep)], format='csr')
    return department['model'].predict_proba(x)[:, 1]


def chain(r, l, b, ms, selector, config, department):
    r, l, b = (np.asarray(x, dtype=np.float64) for x in (r, l, b))
    cal = config['selector_calibrator']
    risk7 = expit(float(cal['slope']) * selector.decision_function(selector_features(r, l, b)) + float(cal['intercept']))
    risk = department_score(department, logit(np.clip(risk7, 1e-9, 1 - 1e-9)), ms)
    eligible = r <= 0
    action = np.full(len(r), REVIEW, dtype=int)
    if config['threshold'] is not None:
        action[eligible & (risk <= config['threshold'])] = NONPUBLIC
    assert set(np.unique(action)) <= {REVIEW, NONPUBLIC}
    return {'risk7': risk7, 'risk': risk, 'eligible': eligible, 'action': action}


def explain(r, l, b, chain_out, config, anchors):
    """Single-model decisions, disagreement and review-queue score (all pure functions of r, l, b)."""
    alone = {}
    for key, x in (('lr', l), ('bge', b), ('roberta', r)):
        c = config['alone'][key]
        alone[key] = (expit(c['slope'] * np.asarray(x) + c['intercept']) <= c['threshold'] if c['threshold'] is not None
                      else np.zeros(len(x), bool))
    alone['v7'] = (chain_out['eligible'] & (chain_out['risk7'] <= config['v7_threshold']) if config['v7_threshold'] is not None
                   else np.zeros(len(r), bool))
    pp = expit(np.column_stack([r, l, b]))
    queue = np.column_stack([np.searchsorted(anchors[k], x, side='right') / len(anchors[k])
                             for k, x in (('roberta', r), ('lr', l), ('bge', b))]) @ np.asarray(config['queue_weights'])
    return {'alone': alone, 'p': pp, 'disagreement': np.ptp(pp, axis=1), 'queue_score': queue}


class DisclosureModels:
    """Loads every model file once; BGE-M3 and RoBERTa run on the given device. Without trained files (a new server)
    only BGE-M3 is loaded, so past records can be registered (and then trained on); judging stays off."""

    def __init__(self, root, device='cpu', say=print):
        self.dir = Path(root) / 'models/disclosure'
        self.trained = (self.dir / 'decision/config.json').exists()
        self.config = json.loads((self.dir / 'decision/config.json').read_text()) if self.trained else {'bge': BGE}
        if self.trained:
            self.lexical = joblib.load(self.dir / 'decision/lexical.joblib')
            self.bge_head = joblib.load(self.dir / 'decision/bge_head.joblib')['classifier']
            self.selector = joblib.load(self.dir / 'decision/selector.joblib')
            self.department = joblib.load(self.dir / 'decision/department.joblib')
            self.reason_heads = joblib.load(self.dir / 'evidence/reason_heads.joblib')
            self.reason_thresholds = json.loads((self.dir / 'evidence/reason_thresholds.json').read_text())
            with np.load(self.dir / 'explain/queue_anchors.npz') as z:
                self.anchors = {k: z[k].copy() for k in z.files}
        self.known_departments = set(self.config.get('departments', []))
        self.device = device
        self.lock = threading.Lock()
        import torch
        from sentence_transformers import SentenceTransformer
        self.torch = torch
        say('공개 재분류: BGE-M3 읽는 중')
        self.bge = SentenceTransformer(str(Path(root) / 'models/bge-m3'), device=device, local_files_only=True)
        self.bge.max_seq_length = self.config['bge']['max_seq_length']
        if device.startswith('cuda'):
            self.bge.to(dtype=torch.bfloat16)  # the research cache was encoded with a bf16 copy on GPU
        self.bge.eval()
        weights = self.dir / 'decision/roberta/model.safetensors'
        self.roberta = self.tokenizer = None
        self.roberta_error = None
        if not self.trained:
            self.roberta_error = NOT_TRAINED
        elif weights.exists():
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            say('공개 재분류: RoBERTa 읽는 중')
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.dir / 'decision/roberta'), local_files_only=True)
            self.roberta = AutoModelForSequenceClassification.from_pretrained(
                str(self.dir / 'decision/roberta'), num_labels=2, local_files_only=True, dtype=torch.float32).to(device).eval()
        else:
            self.roberta_error = 'RoBERTa 모델 파일(models/disclosure/decision/roberta/model.safetensors)이 없습니다.'

    @property
    def ready(self):
        return self.roberta is not None

    # ---- base models
    def embed(self, ms):
        texts = [lexical_text(m) for m in ms]
        uniq = list(dict.fromkeys(texts))
        with self.lock, self.torch.inference_mode():
            v = self.bge.encode(uniq, batch_size=self.config['bge']['batch_size'], normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
        v = np.asarray(v, dtype=np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        where = {t: i for i, t in enumerate(uniq)}
        return v[[where[t] for t in texts]]

    def encode_words(self, words):
        """Unit vectors of plain words (제목 단어 태그); not a model input."""
        with self.lock, self.torch.inference_mode():
            v = self.bge.encode(list(words), batch_size=self.config['bge']['batch_size'], normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
        v = np.asarray(v, dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    def lexical_logit(self, ms):
        texts = [lexical_text(m) for m in ms]
        lx = self.lexical
        x = normalize(sparse.hstack([lx['char'].transform(texts), lx['word'].transform(texts),
                                     .35 * normalize(lx['category'].transform(categories(ms)), copy=False)],
                                    format='csr'), copy=False).astype(np.float32)
        return lx['classifier'].decision_function(x)

    def roberta_logit(self, ms):
        if not self.ready:
            raise RuntimeError(self.roberta_error)
        torch, tok = self.torch, self.tokenizer
        tok.padding_side = 'right'
        cfg = self.config['roberta']
        feats = [dict(tok(roberta_text(m), truncation=True, max_length=cfg['max_length'], padding=False)) for m in ms]
        out = []
        dev = torch.device(self.device)
        with self.lock, torch.inference_mode():
            for s in range(0, len(feats), cfg['batch_size']):
                batch = {k: v.to(dev) for k, v in tok.pad(feats[s:s + cfg['batch_size']], padding=True, return_tensors='pt').items()}
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                    lg = self.roberta(**batch).logits
                out.append((lg[:, 1].float() - lg[:, 0].float()).cpu().numpy().astype(np.float64))
        return np.concatenate(out) if out else np.empty(0)

    def reason_scores(self, vectors):
        scores = np.full((len(vectors), 8), np.nan)
        for code, m in self.reason_heads.items():
            scores[:, code - 1] = m.predict_proba(vectors)[:, list(m.classes_).index(1)]
        return scores

    def score(self, ms, progress=lambda stage, done: None):
        """All model numbers for a batch of 4-field metadata dicts."""
        progress('의미 벡터(BGE-M3) 계산', 0)
        v = self.embed(ms)
        b = self.bge_head.decision_function(v)
        progress('단어 모델(TF-IDF) 계산', 0)
        l = self.lexical_logit(ms)
        progress('문장 모델(RoBERTa) 계산', 0)
        r = self.roberta_logit(ms)
        c = chain(r, l, b, ms, self.selector, self.config, self.department)
        ex = explain(r, l, b, c, self.config, self.anchors)
        return {'r': r, 'l': l, 'b': b, 'vectors': v, 'reason': self.reason_scores(v), **c, **ex}
