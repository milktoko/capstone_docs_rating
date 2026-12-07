"""제목 단어 태그, shared by 기록물 평가 and 공개 재분류: the most frequent title words of a judged list, with
near-synonyms grouped by kNN on BGE-M3 word vectors (each task passes its own loaded encoder)."""
import re

import numpy as np

TAGS_VERSION = 1
# Numbers with their units are dates and counts, not topics. Short units (회·기·부…) only when no Hangul follows,
# so '2017기성회계' keeps '기성회계'; 회계연도 goes before 회 so '2017회계연도' does not leave '계연도'.
TAG_NUM = re.compile(r'\d+(?:회계연도|회계년도|학년도|년도|학년|학기|분기|년|월|일|차|호|권)?')
TAG_NUM_SHORT = re.compile(r'\d+(?:회|기|부|반|팀|번)(?![가-힣])')
TAG_STOP = {'관련', '관한', '기타', '및', '등', '철', '건', '외', '각종', '관계', '문서', '서류'}
TAG_CANDIDATES, TAG_SHOWN, TAG_K, TAG_SIM = 150, 20, 3, 0.87  # 0.87: on the 2026 list 0.85 also merged 수시모집·정시모집


def title_words(title, stop=frozenset()):
    t = TAG_NUM.sub(' ', TAG_NUM_SHORT.sub(' ', str(title or '')))
    return {w for w in re.split(r'[^0-9A-Za-z가-힣]+', t) if len(w) >= 2 and w not in TAG_STOP and w not in stop and not w.isdigit()}


def build_tags(titles, encode, stop=frozenset()):
    """[{label, n, members: [{word, n, rows}]}] for the most frequent title words. encode(words) -> unit vectors;
    stop: words a task leaves out on top of TAG_STOP (e.g. 공개 재분류 건 제목의 '제출'·'요청' 같은 행정 동작).
    Each word's 3 nearest words (cosine) at TAG_SIM or above join its group, so spelling variants such as
    지출증거서류 · 지출증빙서 · 지출증빙서류 become one tag. A row belongs to a word when its title has that word."""
    words = [title_words(t, stop) for t in titles]
    rows_of = {}
    for i, ws in enumerate(words):
        for w in ws:
            rows_of.setdefault(w, []).append(i)
    floor = max(3, int(len(titles) * 0.002))
    top = [w for w in sorted(rows_of, key=lambda w: (-len(rows_of[w]), w)) if len(rows_of[w]) >= floor][:TAG_CANDIDATES]
    if not top:
        return []
    parent = list(range(len(top)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    if len(top) > 1:
        vec = np.asarray(encode(top), dtype=np.float32)
        sim = vec @ vec.T
        for i in range(len(top)):
            for j in np.argsort(-sim[i])[1:TAG_K + 1]:
                if sim[i, j] >= TAG_SIM:
                    parent[root(i)] = root(int(j))
    groups = {}
    for i, w in enumerate(top):
        groups.setdefault(root(i), []).append(w)
    tags = []
    for members in groups.values():
        members.sort(key=lambda w: -len(rows_of[w]))
        union = set().union(*(rows_of[w] for w in members))
        tags.append({'label': members[0], 'n': len(union), 'members': [{'word': w, 'n': len(rows_of[w]), 'rows': rows_of[w]} for w in members]})
    tags.sort(key=lambda t: -t['n'])
    return tags[:TAG_SHOWN]
