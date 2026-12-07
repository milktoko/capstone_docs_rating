"""Policy lookup for a record title, independent of the Decision model.

Signals over data/policy.json:
- exact phrase: the compact title contains a task name or one of its record-type examples,
- character n-gram TF-IDF between the cleaned title and the task text,
- BGE-M3 cosine between the title and the task text,
- the original project's title/department regex rules (semantic_rules_v5), used as a boost only.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

GENERIC = ('관련', '서류', '문서', '자료', '기타', '일체', '현황', '파일', '사본', '원본', '출력물', '대장')


def compact(s):
    return re.sub(r'[^가-힣A-Za-z0-9]', '', s or '')


def clean_title(title):
    t = re.sub(r'(?:19|20)\d{2}\s*(?:학년도|회계년도|회계연도|년도|년)?', ' ', title)
    t = re.sub(r'\d+\s*(?:학기|월분|월|일|차|호|권|부|건)|\d+[-~/.]\d+|\d+', ' ', t)
    t = re.sub(r'[()\[\]{}<>「」『』·,./\-_~]', ' ', t)
    for g in GENERIC:
        t = t.replace(g, ' ')
    return re.sub(r'\s+', ' ', t).strip()


def task_text(t):
    return ' '.join([t['name']] * 3 + [t['sub_function']] + (t.get('record_types') or []) * 2 + [t['description']])


class PolicySearch:
    W_LEX, W_EMB, W_PHRASE, W_DEPT = 0.45, 0.55, 0.35, 0.15
    W_RULE = {'direct': 0.30, 'conditional': 0.15, 'department_default': 0.12}

    def __init__(self, tasks, encoder=None, rules=()):
        """rules: dicts with title_regex, optional department_regex, applicability, task_indices."""
        self.tasks = tasks
        self.rules = [dict(r, _title=re.compile(r['title_regex']),
                           _dept=re.compile(r['department_regex']) if r.get('department_regex') else None) for r in rules]
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), sublinear_tf=True)
        self.task_matrix = self.vectorizer.fit_transform([task_text(t) for t in tasks])
        self.phrases = []  # (compact phrase, task index, weight)
        for i, t in enumerate(tasks):
            name = compact(t['name'])
            if len(name) >= 3:
                self.phrases.append((name, i, 1.0))
            for rt in t.get('record_types') or []:
                p = compact(re.sub(r'\(.*?\)', '', rt))
                if len(p) >= 4:
                    self.phrases.append((p, i, 0.8))
        self.encoder = encoder
        self.task_emb = None
        if encoder is not None:
            self.task_emb = encoder.encode([f"{t['name']}: {t['description']} 예: {', '.join(t.get('record_types') or [])}" for t in tasks],
                                           batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def rule_boost(self, titles, depts):
        """Returns (boost, kind) where kind is 2 for a title rule, 1 for a department default, 0 otherwise."""
        boost = np.zeros((len(titles), len(self.tasks)))
        kind = np.zeros_like(boost, dtype=np.int8)
        for row, (title, dept) in enumerate(zip(titles, depts)):
            ct, cd = compact(title), compact(dept)
            found = [r for r in self.rules if r['_title'].search(ct) and (r['_dept'] is None or r['_dept'].search(cd))]
            if not found:
                continue
            top = max(r['priority'] for r in found)
            for r in found:
                if r['priority'] == top:
                    for i in r['task_indices']:
                        boost[row, i] = max(boost[row, i], self.W_RULE.get(r['applicability'], 0))
                        kind[row, i] = max(kind[row, i], 1 if r['applicability'] == 'department_default' else 2)
        return boost, kind

    def scores(self, titles, depts=None):
        cleaned = [clean_title(t) or t for t in titles]
        lex = (self.vectorizer.transform(cleaned) @ self.task_matrix.T).toarray()
        total = self.W_LEX * lex
        if self.task_emb is not None:
            q = self.encoder.encode(cleaned, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            total = total + self.W_EMB * (q @ self.task_emb.T)
            if depts is not None and self.W_DEPT:
                # The department hints at the business area, e.g. 산학협력단 연구지원 -> research tasks.
                names = sorted(set(depts))
                dq = self.encoder.encode(names, batch_size=64, normalize_embeddings=True, show_progress_bar=False) @ self.task_emb.T
                pos = {n: i for i, n in enumerate(names)}
                total = total + self.W_DEPT * dq[[pos[x] for x in depts]]
        phrase = np.zeros_like(total)
        for row, title in enumerate(titles):
            ct = compact(title)
            for p, i, w in self.phrases:
                if p in ct:
                    # Longer phrases are more specific: '학위수여' beats '수여'.
                    phrase[row, i] = max(phrase[row, i], w * min(1.0, len(p) / 6))
        if depts is not None and self.rules:
            rule, kind = self.rule_boost(titles, depts)
        else:
            rule, kind = np.zeros_like(total), np.zeros(total.shape, dtype=np.int8)
        return total + self.W_PHRASE * phrase + rule, phrase, kind

    def search(self, titles, depts=None, k=3):
        total, phrase, kind = self.scores(titles, depts)
        out = []
        for row in range(len(titles)):
            top = np.argsort(-total[row])[:k]
            out.append([{'index': int(i), 'score': float(total[row, i]), 'exact': bool(phrase[row, i] > 0),
                         'rule': bool(kind[row, i] == 2), 'department_default': bool(kind[row, i] == 1)} for i in top])
        return out
