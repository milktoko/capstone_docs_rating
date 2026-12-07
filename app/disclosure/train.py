"""공개 재분류 모델 학습: 과거 기록 저장소(var/disclosure/cases.sqlite)의 최종 공개구분으로 models/disclosure/ 를 만든다.

The recipe of the accepted research system (decision v8.anchor_department, reason heads v10), in one run
(scripts/disclosure_train.py; about 10 minutes on one GPU for ~50,000 records):
  years     the latest year given tunes the system; every earlier year trains it (one year only: split by family)
  train     공개·비공개 records of the training years (부분공개 is left out of training, as in the research)
  tuning    the latest year, split by record family (부서 + 제목 without years and numbers) into
            development 40% · calibration 30% · policy 30%
  1. base models on train: TF-IDF+LR (balanced), BGE-M3+LR, RoBERTa (klue/roberta-base fine-tuned 3 epochs; the epoch
     with the best development AP is kept). Each gives a public-direction logit.
  2. selector: out-of-fold base logits on train (3 folds by family) -> 7 disagreement features -> LR whose target is
     "actually 공개" among the records RoBERTa calls 비공개
  3. on calibration (공개·비공개 records RoBERTa calls 비공개): Platt calibration of the selector, then the department
     calibrator (LR on the risk logit + department one-hot)
  4. on policy: the review threshold = the largest whole-score block whose 공개 보호 >= 99% and 비공개 정밀도 >= 99.5%;
     when no block passes, there is no threshold and every record goes to 검토 필요
  5. explanations: each base model alone (Platt on calibration, threshold on policy), the review-queue order (CDF of
     development logits, weights chosen by development 공개 recall in the top 10%)
  6. reason (호) heads: BGE-M3 + LR per 호 on training 비공개 records that have 호; a 호 is suggested only above a
     development threshold with precision >= 95% over >= 30 records
The machine still writes only 비공개 추천 or 검토 필요.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
import time
import unicodedata
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

from .decision import selector_features
from .text import categories, lexical_text, roberta_text

PUBLIC, PARTIAL, NONPUBLIC = 0, 1, 2
LABEL = {'공개': PUBLIC, '부분공개': PARTIAL, '비공개': NONPUBLIC}
CODES = tuple(range(1, 9))
SEED = 20261116
REASON_SEED = 20261113
ROBERTA = {'lr': 1e-5, 'epochs': 3, 'batch_size': 32, 'max_length': 256, 'weight_decay': .01}
QUEUE_GRID = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [.5, 0, .5], [0, .5, .5], [1 / 3, 1 / 3, 1 / 3]]
REASON_GRID = (.5, .7, .8, .9, .95, .98)
PROTECTION, PRECISION = .99, .995


# ---------- data ----------
def family(m):
    """Records that differ only in years, dates or numbers stay on the same side of every split."""
    title = re.sub(r'\s+', '', unicodedata.normalize('NFC', m['title'] or '')).lower()
    title = re.sub(r'(?:19|20)\d{2}(?:학년도|년도|년)?', '{Y}', title)
    title = re.sub(r'\d{1,2}월|\d{1,2}일|[12]학기', '{D}', title)
    title = re.sub(r'\d+', '#', title)
    return re.sub(r'\s+', '', unicodedata.normalize('NFC', m['department'] or '')) + '|' + title


def parse_codes(text):
    """Valid 호 list of a stored record, or None when it has none or any it cannot read."""
    parts = [p.strip() for p in (text or '').split(',') if p.strip()]
    if not parts or not all(p.isdigit() and int(p) in CODES for p in parts):
        return None
    return sorted({int(p) for p in parts})


class Role:
    """Records of one role: metadata dicts (4 fields), labels 0/1/2, 호, BGE-M3 vectors, families."""

    def __init__(self, rows, vecs):
        self.ms = [{k: r[k] for k in ('folder_title', 'title', 'department', 'electronic_status')} for r in rows]
        self.y = np.array([LABEL[r['decision']] for r in rows], dtype=np.int64)
        self.codes = [parse_codes(r['codes']) if r['decision'] != '공개' else None for r in rows]
        self.v = vecs
        self.groups = np.array([family(m) for m in self.ms])
        self.years = sorted({r['year'] for r in rows})

    def __len__(self):
        return len(self.y)

    def take(self, idx):
        out = copy.copy(self)
        idx = np.asarray(idx, dtype=int)
        out.ms = [self.ms[i] for i in idx]
        out.codes = [self.codes[i] for i in idx]
        out.y, out.v, out.groups = self.y[idx], self.v[idx], self.groups[idx]
        return out


def split_roles(rows, vecs, seed=SEED):
    """-> train (공개·비공개 only), development, calibration, policy."""
    rows = list(rows)
    years = sorted({r['year'] for r in rows})
    allr = Role(rows, vecs)
    if len(years) >= 2:
        tune = np.array([r['year'] == years[-1] for r in rows])
        train_idx, tune_idx = np.flatnonzero(~tune), np.flatnonzero(tune)
        parts = {'development': range(0, 4), 'calibration': range(4, 7), 'policy': range(7, 10)}
        n_splits = 10
    else:  # one year: half trains, the rest tunes, all by family
        train_idx, tune_idx = None, np.arange(len(rows))
        parts = {'train': range(0, 10), 'development': range(10, 14), 'calibration': range(14, 17), 'policy': range(17, 20)}
        n_splits = 20
    sub = allr.take(tune_idx)
    fold = np.empty(len(sub), dtype=int)
    for k, (_, held) in enumerate(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                                  .split(np.zeros(len(sub)), sub.y, sub.groups)):
        fold[held] = k
    roles = {name: sub.take(np.flatnonzero(np.isin(fold, list(ks)))) for name, ks in parts.items()}
    if train_idx is not None:
        roles['train'] = allr.take(train_idx)
    tr = roles['train']
    roles['train'] = tr.take(np.flatnonzero(tr.y != PARTIAL))
    roles['train'].years = years[:-1] if len(years) >= 2 else years
    for name in ('development', 'calibration', 'policy'):
        roles[name].years = [years[-1]]
    return roles


# ---------- base models ----------
def _fit_lr(x, y, weights, C=1.0, seed=SEED):
    for limit in (2000, 10000):
        model = LogisticRegression(C=C, solver='lbfgs', max_iter=limit, tol=1e-4, random_state=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(x, y, sample_weight=weights)
        if not any(issubclass(w.category, ConvergenceWarning) for w in caught) and np.all(np.asarray(model.n_iter_) < limit):
            return model
    raise RuntimeError('로지스틱 회귀가 수렴하지 않았습니다.')


def _balanced(y):
    return len(y) / (2 * np.bincount(y, minlength=2)[y])


class Lexical:
    """char 2-5 + word 1-2 TF-IDF, 0.35 × one-hot(부서, 전자여부); the same transform as DisclosureModels.lexical_logit."""

    def fit(self, ms, public):
        texts = [lexical_text(m) for m in ms]
        self.char = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=2, max_features=120000,
                                    sublinear_tf=True, dtype=np.float32).fit(texts)
        self.word = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), token_pattern=r'(?u)\b\w+\b', min_df=2,
                                    max_features=60000, sublinear_tf=True, dtype=np.float32).fit(texts)
        self.category = OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float32).fit(categories(ms))
        self.classifier = _fit_lr(self.x(ms), public, _balanced(public))
        return self

    def x(self, ms):
        texts = [lexical_text(m) for m in ms]
        return normalize(sparse.hstack([self.char.transform(texts), self.word.transform(texts),
                                        .35 * normalize(self.category.transform(categories(ms)), copy=False)],
                                       format='csr'), copy=False).astype(np.float32)

    def logit(self, ms):
        return self.classifier.decision_function(self.x(ms)).astype(np.float64)

    def state(self):
        return {'char': self.char, 'word': self.word, 'category': self.category, 'classifier': self.classifier}


def fit_bge(v, public):
    return _fit_lr(v, public, None)


class Roberta:
    """klue/roberta-base fine-tuned as a 2-class classifier (logit public − logit nonpublic), as in the research."""

    def __init__(self, base, device, say=print):
        import torch
        self.torch, self.base, self.say = torch, str(base), say
        self.device = torch.device(device)

    def _tok(self, path):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        tok.padding_side = 'right'
        return tok

    def _features(self, tok, ms):
        return [dict(tok(roberta_text(m), truncation=True, max_length=ROBERTA['max_length'], padding=False)) for m in ms]

    def _batch(self, tok, feats):
        return {k: v.to(self.device) for k, v in tok.pad(feats, padding=True, return_tensors='pt').items()}

    def _scores(self, model, tok, feats):
        torch = self.torch
        model.eval()
        out = []
        with torch.inference_mode():
            for s in range(0, len(feats), ROBERTA['batch_size']):
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                    lg = model(**self._batch(tok, feats[s:s + ROBERTA['batch_size']])).logits
                out.append((lg[:, 1].float() - lg[:, 0].float()).cpu().numpy().astype(np.float64))
        return np.concatenate(out) if out else np.empty(0)

    def fit(self, ms, public, dev_ms, dev_public, seed=SEED, label=''):
        """-> (model, tokenizer). The epoch with the best development public AP is kept (ties keep the earlier one)."""
        torch = self.torch
        from transformers import AutoModelForSequenceClassification
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
        tok = self._tok(self.base)
        train_x, dev_x = self._features(tok, ms), self._features(tok, dev_ms)
        model = AutoModelForSequenceClassification.from_pretrained(self.base, num_labels=2, local_files_only=True,
                                                                   dtype=torch.float32, ignore_mismatched_sizes=True)
        model.config.id2label, model.config.label2id = {0: 'nonpublic', 1: 'public'}, {'nonpublic': 0, 'public': 1}
        model.to(self.device)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=ROBERTA['lr'],
                                weight_decay=ROBERTA['weight_decay'])
        rng = np.random.default_rng(seed)
        best_ap, best_state, bs = -math.inf, None, ROBERTA['batch_size']
        for epoch in range(1, ROBERTA['epochs'] + 1):
            model.train()
            order = rng.permutation(len(train_x))
            for s in range(0, len(order), bs):
                idx = order[s:s + bs]
                opt.zero_grad(set_to_none=True)
                y = torch.as_tensor(public[idx], dtype=torch.long, device=self.device)
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                    lg = model(**self._batch(tok, [train_x[int(i)] for i in idx])).logits
                    loss = torch.nn.functional.cross_entropy(lg.float(), y, reduction='sum')
                if not torch.isfinite(loss):
                    raise FloatingPointError('RoBERTa 학습 손실이 숫자가 아닙니다.')
                (loss / len(idx)).backward()
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0, error_if_nonfinite=True)
                opt.step()
            ap = float(average_precision_score(dev_public, self._scores(model, tok, dev_x)))
            self.say(f'  RoBERTa{label} {epoch}/{ROBERTA["epochs"]}번째 반복 끝 (개발용 공개 AP {ap:.3f})')
            if ap > best_ap:
                best_ap, best_state = ap, {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        del opt
        return model, tok

    def logit(self, model, tok, ms):
        return self._scores(model, tok, self._features(tok, ms))

    def release(self):
        import gc
        gc.collect()
        if self.device.type == 'cuda':
            self.torch.cuda.empty_cache()


# ---------- calibration and policy (research disclosure_v5.policy / v7.core / v8) ----------
def fit_platt(x, y):
    """Sigmoid calibration y=1 public; slope/intercept in raw units (research fit_calibrator)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(np.unique(y)) != 2:
        raise ValueError('보정용 기록에 공개와 비공개가 모두 있어야 합니다.')
    center, scale = float(x.mean()), float(x.std()) or 1.
    z, ridge = (x - center) / scale, 1e-6

    def objective(ab):
        a, b = ab
        lg = a * z + b
        res = expit(lg) - y
        return float(np.logaddexp(0, lg).sum() - np.dot(y, lg) + .5 * ridge * a * a), np.asarray([np.dot(res, z) + ridge * a, res.sum()])
    prior = float(y.mean())
    fit = minimize(objective, [1., math.log(prior / (1 - prior))], jac=True, method='L-BFGS-B',
                   options={'maxiter': 2000, 'ftol': 1e-14, 'gtol': 1e-9})
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f'보정이 수렴하지 않았습니다: {fit.message}')
    return {'slope': float(fit.x[0] / scale), 'intercept': float(fit.x[1] - fit.x[0] * center / scale), 'n': len(x),
            'public_n': int(y.sum())}


def platt(cal, x):
    return expit(cal['slope'] * np.asarray(x, float) + cal['intercept'])


def metrics(y, action):
    y, a = np.asarray(y), np.asarray(action)
    rec = a == 2
    pub = int((y == PUBLIC).sum())
    n_rec = int(rec.sum())
    return {'n': int(len(y)), 'public_n': pub, 'nonpublic_recommended_n': n_rec,
            'public_to_nonpublic_n': int((rec & (y == PUBLIC)).sum()), 'partial_to_nonpublic_n': int((rec & (y == PARTIAL)).sum()),
            'public_protection': 1 - int((rec & (y == PUBLIC)).sum()) / pub if pub else None,
            'nonpublic_precision': int((rec & (y == NONPUBLIC)).sum()) / n_rec if n_rec else None,
            'review_fraction': 1 - n_rec / len(y) if len(y) else None}


def select_threshold(scores, y, eligible=None):
    """Largest whole tie block (lowest scores first) with 공개 보호 >= 99% and 비공개 정밀도 >= 99.5%; None if none."""
    s, y = np.asarray(scores, float), np.asarray(y, int)
    e = np.ones(len(y), bool) if eligible is None else np.asarray(eligible, bool)
    ix = np.flatnonzero(e)
    ix = ix[np.argsort(s[ix], kind='stable')]
    pub = int((y == PUBLIC).sum())
    if not len(ix) or not pub:
        return None
    ends = np.r_[np.flatnonzero(np.diff(s[ix]) != 0), len(ix) - 1]
    ok = ((np.cumsum(y[ix] == PUBLIC)[ends] <= (1 - PROTECTION) * pub + 1e-10)
          & (np.cumsum(y[ix] != NONPUBLIC)[ends] <= (1 - PRECISION) * (ends + 1) + 1e-10))
    return float(s[ix[int(ends[np.flatnonzero(ok)[-1]])]]) if ok.any() else None


def apply_threshold(scores, threshold, eligible=None):
    a = np.ones(len(scores), dtype=int)
    if threshold is not None:
        e = np.ones(len(scores), bool) if eligible is None else np.asarray(eligible, bool)
        a[e & (np.asarray(scores) <= threshold)] = 2
    return a


def top_recall(y, action, score, fraction=.1):
    """공개 found in the top `fraction` of the whole list among 검토 필요 rows, over all 공개."""
    budget = math.ceil(len(y) * fraction)
    review = np.flatnonzero(np.asarray(action) == 1)
    order = review[np.argsort(-np.asarray(score)[review], kind='stable')][:budget]
    pub = int((np.asarray(y) == PUBLIC).sum())
    return int((np.asarray(y)[order] == PUBLIC).sum()) / pub if pub else 0.


def department_fit(score, ms, public):
    scaler = StandardScaler().fit(np.asarray(score).reshape(-1, 1))
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=True, dtype=np.float64)
    cat = encoder.fit_transform([[m['department'].strip() or '<missing>'] for m in ms])
    model = LogisticRegression(C=.1, max_iter=2000, solver='lbfgs')
    model.fit(sparse.hstack([scaler.transform(np.asarray(score).reshape(-1, 1)), cat], format='csr'), public)
    return {'scaler': scaler, 'encoder': encoder, 'model': model}


# ---------- reason (호) heads ----------
def reason_labels(role):
    usable = np.array([c is not None and y != PUBLIC for c, y in zip(role.codes, role.y)])
    lab = np.zeros((len(role), len(CODES)), dtype=np.int8)
    for i, c in enumerate(role.codes):
        if usable[i]:
            lab[i, [x - 1 for x in c]] = 1
    return lab, usable


def fit_reason_heads(train):
    lab, usable = reason_labels(train)
    heads, status = {}, {}
    for code in CODES:
        y = lab[usable, code - 1]
        pos = int(y.sum())
        status[str(code)] = {'positive': pos, 'negative': int(len(y) - pos)}
        if min(pos, len(y) - pos) >= 5:
            heads[code] = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, tol=1e-4,
                                             random_state=REASON_SEED).fit(train.v[usable], y)
    return heads, status


def reason_thresholds(heads, dev):
    lab, usable = reason_labels(dev)
    out = {}
    for code in CODES:
        if code not in heads or not usable.any():
            out[str(code)] = None
            continue
        s = heads[code].predict_proba(dev.v[usable])[:, list(heads[code].classes_).index(1)]
        y = lab[usable, code - 1]
        best = None
        for t in REASON_GRID:
            pred = s >= t
            n, tp = int(pred.sum()), int(y[pred].sum())
            if n >= 30 and y.sum() > 0 and tp / n >= .95:
                key = (tp / y.sum(), tp / n, t)
                best = max(best, key) if best else key
        out[str(code)] = best[2] if best else None
    return out


# ---------- the whole run ----------
def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(store, years, out, roberta_base, device='cuda', seed=SEED, say=print):
    """Fit every model from the records of `years` in `store` (DisclosureCaseStore) and write them to `out`."""
    t0 = time.time()
    rows, vecs = store.training_rows(years)
    if not rows:
        raise SystemExit('고른 연도에 과거 기록이 없습니다. 과거 기록 저장소에 최종 심의서를 먼저 등록해 주세요.')
    roles = split_roles(rows, vecs, seed)
    tr, dev, cal, pol = (roles[k] for k in ('train', 'development', 'calibration', 'policy'))
    for name, role in roles.items():
        say(f'{name}: {len(role):,}건 (연도 {role.years}, 공개 {int((role.y == PUBLIC).sum()):,} · 부분공개 '
            f'{int((role.y == PARTIAL).sum()):,} · 비공개 {int((role.y == NONPUBLIC).sum()):,})')
    if len(np.unique(tr.y)) < 2 or (cal.y == PUBLIC).sum() < 5 or (pol.y == PUBLIC).sum() < 5:
        raise SystemExit('학습용·보정용·기준선용 기록에 공개 기록이 너무 적어 학습할 수 없습니다. 연도를 더 등록해 주세요.')
    pub = lambda role: (role.y == PUBLIC).astype(int)  # noqa: E731
    clear_dev = dev.take(np.flatnonzero(dev.y != PARTIAL))
    rob = Roberta(roberta_base, device, say)

    # 2. out-of-fold logits on train for the selector (3 folds by family; RoBERTa's epoch on an inner fifth)
    say('1/4 선택기용 교차 학습 (RoBERTa 3번 + 단어·의미 모델)')
    oof = np.full((len(tr), 3), np.nan)
    for k, (fit_i, held) in enumerate(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
                                      .split(np.zeros(len(tr)), tr.y, tr.groups)):
        inner_fit, inner_dev = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + k)
                                    .split(np.zeros(len(fit_i)), tr.y[fit_i], tr.groups[fit_i]))
        f, d, h = tr.take(fit_i[inner_fit]), tr.take(fit_i[inner_dev]), tr.take(held)
        lx = Lexical().fit(f.ms, pub(f))
        bh = fit_bge(f.v, pub(f))
        model, tok = rob.fit(f.ms, pub(f), d.ms, pub(d), seed, f' 교차 {k + 1}/3')
        oof[held] = np.column_stack([rob.logit(model, tok, h.ms), lx.logit(h.ms), bh.decision_function(h.v)])
        del model
        rob.release()
    keep = oof[:, 0] <= 0
    selector = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000, random_state=seed))
    selector.fit(selector_features(*oof[keep].T), (tr.y[keep] == PUBLIC).astype(int))

    # 1. final base models on all of train
    say('2/4 최종 기본 모델 학습 (단어 모델, 의미 모델, RoBERTa)')
    lexical = Lexical().fit(tr.ms, pub(tr))
    bge_head = fit_bge(tr.v, pub(tr))
    model, tok = rob.fit(tr.ms, pub(tr), clear_dev.ms, pub(clear_dev), seed, ' 최종')
    logits = {name: np.column_stack([rob.logit(model, tok, role.ms), lexical.logit(role.ms), bge_head.decision_function(role.v)])
              for name, role in (('development', dev), ('calibration', cal), ('policy', pol))}

    # 3-4. calibration, department, threshold
    say('3/4 보정과 기준선 정하기')
    sel = {k: selector.decision_function(selector_features(*v.T)) for k, v in logits.items()}
    elig = {k: v[:, 0] <= 0 for k, v in logits.items()}
    ck = (cal.y != PARTIAL) & elig['calibration']
    sel_cal = fit_platt(sel['calibration'][ck], pub(cal)[ck])
    risk7 = {k: platt(sel_cal, v) for k, v in sel.items()}
    keep_ms = [m for m, k in zip(cal.ms, ck) if k]
    department = department_fit(logit(np.clip(risk7['calibration'][ck], 1e-9, 1 - 1e-9)), keep_ms, pub(cal)[ck])

    def dep_risk(k, role):
        x = sparse.hstack([department['scaler'].transform(logit(np.clip(risk7[k], 1e-9, 1 - 1e-9)).reshape(-1, 1)),
                           department['encoder'].transform([[m['department'].strip() or '<missing>'] for m in role.ms])], format='csr')
        return department['model'].predict_proba(x)[:, 1]
    risk_pol = dep_risk('policy', pol)
    threshold = select_threshold(risk_pol, pol.y, elig['policy'])
    v7_threshold = select_threshold(risk7['policy'], pol.y, elig['policy'])
    policy_metrics = metrics(pol.y, apply_threshold(risk_pol, threshold, elig['policy']))
    say(f'  기준선 {threshold} | 기준선용 기록에서: 비공개 추천 {policy_metrics["nonpublic_recommended_n"]:,}/{len(pol):,}건, '
        f'공개 보호 {policy_metrics["public_protection"]}, 비공개 정밀도 {policy_metrics["nonpublic_precision"]}')

    # 5. explanations
    alone = {}
    clear_cal = cal.y != PARTIAL
    for j, key in enumerate(('roberta', 'lr', 'bge')):
        c = fit_platt(logits['calibration'][clear_cal, j], pub(cal)[clear_cal])
        alone[key] = {'slope': c['slope'], 'intercept': c['intercept'],
                      'threshold': select_threshold(platt(c, logits['policy'][:, j]), pol.y)}
    anchors = {k: np.sort(logits['development'][:, j]) for j, k in enumerate(('roberta', 'lr', 'bge'))}
    dev_action = apply_threshold(risk7['development'], select_threshold(risk7['development'], dev.y, elig['development']),
                                 elig['development'])
    cdf = np.column_stack([np.searchsorted(anchors[k], logits['development'][:, j], side='right') / len(anchors[k])
                           for j, k in enumerate(('roberta', 'lr', 'bge'))])
    queue_weights = max(QUEUE_GRID, key=lambda w: top_recall(dev.y, dev_action, cdf @ np.asarray(w)))

    # 6. reason heads
    say('4/4 비공개 사유(호) 모델 학습')
    heads, head_status = fit_reason_heads(tr)
    thresholds = reason_thresholds(heads, dev)

    # write
    out = Path(out)
    for sub in ('decision/roberta', 'evidence', 'explain'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    joblib.dump(lexical.state(), out / 'decision/lexical.joblib', compress=3)
    joblib.dump({'classifier': bge_head}, out / 'decision/bge_head.joblib', compress=3)
    joblib.dump(selector, out / 'decision/selector.joblib', compress=3)
    joblib.dump(department, out / 'decision/department.joblib', compress=3)
    model.save_pretrained(out / 'decision/roberta', safe_serialization=True)
    tok.save_pretrained(out / 'decision/roberta')
    del model
    rob.release()
    np.savez_compressed(out / 'explain/queue_anchors.npz', **anchors)
    joblib.dump(heads, out / 'evidence/reason_heads.joblib', compress=3)
    (out / 'evidence/reason_thresholds.json').write_text(json.dumps(thresholds))
    trained = {'date': datetime.now().strftime('%Y-%m-%d %H:%M'), 'years': sorted({r['year'] for r in rows}),
               'train_years': tr.years, 'tuning_year': dev.years[0], 'seconds': round(time.time() - t0),
               'roles': {k: {'n': len(v), 'public': int((v.y == PUBLIC).sum()), 'partial': int((v.y == PARTIAL).sum()),
                             'nonpublic': int((v.y == NONPUBLIC).sum())} for k, v in roles.items()},
               'reason_heads': head_status, 'roberta_base': Path(roberta_base).name}
    config = {'model_id': f"trained-{datetime.now().strftime('%Y%m%d')}", 'seed': seed, 'recipe': 'v8.anchor_department + v10 reason heads',
              'selector_calibrator': {'slope': sel_cal['slope'], 'intercept': sel_cal['intercept']},
              'threshold': threshold, 'v7_threshold': v7_threshold,
              'departments': [str(x) for x in department['encoder'].categories_[0]],
              'alone': alone, 'queue_weights': list(queue_weights),
              'bge': {'max_seq_length': 256, 'batch_size': 64, 'dtype_cuda': 'bfloat16', 'normalize': True},
              'roberta': {'max_length': ROBERTA['max_length'], 'batch_size': ROBERTA['batch_size'], 'autocast_cuda': 'bfloat16'},
              'policy_metrics': policy_metrics, 'trained': trained}
    (out / 'decision/config.json').write_text(json.dumps(config, ensure_ascii=False, indent=1))
    files = {str(p.relative_to(out)): _sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'MANIFEST.json'}
    (out / 'MANIFEST.json').write_text(json.dumps({'model_id': config['model_id'], 'roberta_weights': True, 'trained': trained,
                                                   'files': files}, ensure_ascii=False, indent=1))
    say(f'다 됐습니다: {out} ({trained["seconds"]}초)')
    return config
