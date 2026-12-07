# Vendored from projects/disclosure/disclosure_v10/retrieval.py (sha256 2b965cd5aaac2ee9644160e7050e08c4aa2db4b396cb9c218eea384072cc98b2).
# Only GENERIC, texts, metadata_matches and CriteriaRetriever (init/scores/_independent/ranked).
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from ..text import norm


# Exclude generic administrative fragments as evidence cues. They remain in
# TF-IDF text, but cannot alone qualify a candidate as a metadata-linked item.
GENERIC = {'관련', '사항', '관한', '경우', '정보', '문서', '공개', '비공개', '부분공개',
           '요청', '송부', '보고', '자료', '결과', '제출', '확인', '통보', '안내', '내용',
           '대하여', '대한', '대해', '있는', '하는', '위한', '따른', '의한', '등의', '으로',
           '에서', '하고', '하여', '되는', '에는', '에게', '해서', '기타', '붙임', '대학',
           '대학교', '학과', '전북', '일반', '진행', '종료', '계획', '규정', '법률'}
GENERIC_PARTS = {word[i:j] for word in GENERIC for i in range(len(word))
                 for j in range(i+2, len(word)+1)}


def texts(inputs):
    # research semantic input view: NFC, collapsed spaces, year tokens -> <YEAR>; title then folder_title
    return [' '.join(norm(k, r['metadata'][k]) for k in ('title', 'folder_title')) for r in inputs]


def metadata_matches(query, criterion):
    """Exact visible spans; lexical observations, never semantic/body findings."""
    source = criterion['exact_quote']
    if criterion.get('parent_context'):
        source += '\n' + criterion['parent_context']['exact_quote']
    result = []
    for field in ('title', 'folder_title'):
        value = query['metadata'][field]
        choices = []
        for token in re.finditer(r'[가-힣A-Za-z]{2,}', value):
            s = token.group()
            if s in GENERIC:
                continue
            for length in range(min(12, len(s)), 1, -1):
                for pos in range(len(s)-length+1):
                    term = s[pos:pos+length]
                    if term not in GENERIC_PARTS and term in source:
                        start = token.start()+pos
                        choices.append({'field': field, 'start': start, 'end': start+length, 'text': term})
        choices.sort(key=lambda x: (-(x['end']-x['start']), x['start']))
        selected = []
        for value in choices:
            if any(value['start'] < other['end'] and other['start'] < value['end'] for other in selected):
                continue
            selected.append(value)
            if len(selected) == 2:
                break
        result.extend(selected)
    return result


class CriteriaRetriever:
    def __init__(self, inventory):
        self.inventory = inventory
        self.criteria = inventory['criteria']
        self.id_to_i = {c['criterion_id']: i for i, c in enumerate(self.criteria)}
        self.vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 5),
                                        sublinear_tf=True, dtype=np.float32)
        corpus = [c['exact_quote'] + ('\n'+c['parent_context']['exact_quote'] if c.get('parent_context') else '')
                  for c in self.criteria]
        self.matrix = self.vectorizer.fit_transform(corpus)

    def scores(self, inputs):
        return (self.vectorizer.transform(texts(inputs)) @ self.matrix.T).toarray()

    def _independent(self, indices):
        kept = []
        for i in indices:
            c = self.criteria[i]
            if any(self.criteria[j]['criterion_id'] == c.get('parent_id') or
                   self.criteria[j].get('parent_id') == c['criterion_id'] for j in kept):
                continue
            kept.append(int(i))
        return kept

    def ranked(self, query, lexical, method='lexical', code_scores=None, pseudo_scores=None):
        lexical = np.asarray(lexical)
        ranking = lexical.copy()
        if method == 'code_guided':
            assert code_scores is not None
            probs = np.array([code_scores[c['reason_code']-1] for c in self.criteria])
            ranking *= .5 + .5*np.nan_to_num(probs, nan=0.)
        elif method == 'pseudo_student':
            assert pseudo_scores is not None
            ranking = np.asarray(pseudo_scores).copy()
        elif method != 'lexical':
            raise ValueError(method)
        indices = [int(i) for i in np.argsort(-ranking, kind='stable')
                   if lexical[i] >= .12 and (method != 'pseudo_student' or ranking[i] > 0)
                   and metadata_matches(query, self.criteria[i])]
        indices = self._independent(indices)[:3]
        return [{'index': i, 'criterion_id': self.criteria[i]['criterion_id'],
                 'reason_code': self.criteria[i]['reason_code'], 'score': float(ranking[i]),
                 'lexical_score': float(lexical[i]), 'metadata_matches': metadata_matches(query, self.criteria[i])}
                for i in indices]

