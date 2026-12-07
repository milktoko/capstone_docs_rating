"""공개 재분류 과거 기록 저장소 (SQLite, var/disclosure/cases.sqlite) — 백업 대상.

One row per past record with the archivist's final 공개구분 (공개/부분공개/비공개), 비공개 사유(호), 공개제한 부분 and
opinion, its source (file/sheet/row), a BGE-M3 vector (float32) for "비슷한 과거 기록" and, where known, the 기록물 유형 the
담당자 gave it (rtype: 유형별 분류 목록 or a job's 유형 확정; typelearn.py learns the 유형 자동 제안 from it). Records of year Y are shown
only when judging evaluation years after Y. The decision and 호 models are trained from this store by
scripts/disclosure_train.py (app/disclosure/train.py), not while judging.
"""
from __future__ import annotations

import sqlite3
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

DECISIONS = ('공개', '부분공개', '비공개')
# The research import named its sources "연구 자료 <year>년 최종 심의서"; a source is now the file the records came from.
# (2020: 9,044 records from 최종 목록.xls and 22 from 최종의견서(게시).xlsx, all in one sheet, so all under the first.)
RESEARCH_FILES = {2017: '2017년도 비공개기록물 공개재분류 의견서(최종).xlsx', 2019: '2019년도 비공개기록물 공개재분류 의견서 (최종).xlsx',
                  2020: '2020년도 비공개기록물 공개재분류 최종 목록.xls', 2022: '2022년도 비공개기록물  공개재분류 심의서(최종).xls',
                  2024: '2024년도 비공개 기록물 공개재분류 심의서(최종).xlsx'}
FIELDS = ('key', 'year', 'doc_no', 'folder_title', 'title', 'department', 'electronic_status', 'production_date',
          'decision', 'codes', 'limit_text', 'opinion', 'source', 'sheet', 'row', 'added')


class DisclosureCaseStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._pool = {}  # (year, version) -> (keys, matrix)
        self.version = 0
        with self._db() as db:
            db.execute('''create table if not exists cases (key text primary key, year int not null, doc_no text,
                folder_title text, title text, department text, electronic_status text, production_date text,
                decision text not null, codes text, limit_text text, opinion text, source text, sheet text, row int,
                added text, vec blob)''')
            db.execute('create index if not exists cases_year on cases(year)')
            db.execute('create index if not exists cases_source on cases(source)')
            if 'rtype' not in {r[1] for r in db.execute('pragma table_info(cases)')}:
                db.execute('alter table cases add column rtype text')  # 과거 유형 (typelearn.py), added 2026-11-26
            for year, name in RESEARCH_FILES.items():
                db.execute('update cases set source = ? where source = ?', (name, f'연구 자료 {year}년 최종 심의서'))

    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute('pragma journal_mode=wal')
        return db

    def count(self):
        with self._db() as db:
            return db.execute('select count(*) from cases').fetchone()[0]

    def summary(self):
        with self._db() as db:
            rows = db.execute('select year, decision, count(*) from cases group by year, decision').fetchall()
            src = db.execute("select source, year, count(*), max(added), min(instr(key, '|') = 0) from cases "
                             'group by source, year order by year desc, max(added) desc').fetchall()
        years = {}
        for y, d, n in rows:
            years.setdefault(y, Counter())[d] += n
        return {'years': [{'year': y, 'n': sum(c.values()), 'labels': dict(c)} for y, c in sorted(years.items())],
                'sources': [{'source': s, 'year': y, 'n': n, 'added': a, 'research': bool(r)} for s, y, n, a, r in src]}

    def keys_in(self, keys):
        found = set()
        keys = list(keys)
        with self._db() as db:
            for s in range(0, len(keys), 900):
                part = keys[s:s + 900]
                found |= {k for (k,) in db.execute(f"select key from cases where key in ({','.join('?' * len(part))})", part)}
        return found

    def year_sizes(self):
        with self._db() as db:
            return dict(db.execute('select year, count(*) from cases group by year').fetchall())

    def year_records(self, year):
        """Every record of one year (no vectors), for the 연습용 샘플."""
        cols = ('key', 'doc_no', 'folder_title', 'title', 'department', 'electronic_status', 'production_date', 'decision', 'codes', 'limit_text')
        with self._db() as db:
            return [dict(zip(cols, (v or '' for v in r))) for r in db.execute(f"select {', '.join(cols)} from cases where year = ?", (year,))]

    def sources_of_year(self, year):
        with self._db() as db:
            return [s for (s,) in db.execute('select distinct source from cases where year=?', (year,))]

    def upsert(self, rows, vectors):
        """rows: dicts with FIELDS (without 'added'); vectors: float32 (n, 1024) normalised."""
        now = datetime.now().strftime('%Y-%m-%d %H:%M')
        data = [tuple(r.get(f) if f != 'added' else now for f in FIELDS) + (np.asarray(v, np.float32).tobytes(),)
                for r, v in zip(rows, vectors)]
        with self._lock, self._db() as db:
            db.executemany(f"insert or replace into cases ({','.join(FIELDS)}, vec) values ({','.join('?' * (len(FIELDS) + 1))})", data)
            self.version += 1
            self._pool.clear()
        return len(data)

    @staticmethod
    def _same_records(db, year, rows):
        """Keys of stored records of `year` that are the same records as `rows` under another key, one stored record
        per new record: by 문서번호 first; a stored record without one (the research import) by the same 제목·철·부서,
        as many as the new file has with those (several records often share a title, e.g. 공무국외여행 허가)."""
        new_keys = {r['key'] for r in rows}
        docs = {r['doc_no'] for r in rows if r.get('doc_no')}
        stored = [x for x in db.execute('select key, doc_no, title, folder_title, department from cases where year = ? order by rowid', (year,))
                  if x[0] not in new_keys]
        by_doc = [x for x in stored if x[1] and x[1] in docs]
        matched_docs = {x[1] for x in by_doc}
        left = Counter((r['title'], r['folder_title'], r['department']) for r in rows if r.get('doc_no') not in matched_docs or not r.get('doc_no'))
        out = [x[0] for x in by_doc]
        for k, d, t, f, dep in stored:
            if not d and left[(t, f, dep)] > 0:
                left[(t, f, dep)] -= 1
                out.append(k)
        return out

    def count_same(self, year, rows):
        with self._db() as db:
            return len(self._same_records(db, year, rows))

    def replace_same(self, year, rows):
        """Before registering `rows` of `year`: remove the stored copies of the same records (the new file wins)."""
        with self._lock, self._db() as db:
            keys = self._same_records(db, year, rows)
            for s in range(0, len(keys), 900):
                part = keys[s:s + 900]
                db.execute(f"delete from cases where key in ({','.join('?' * len(part))})", part)
            self.version += 1
            self._pool.clear()
        return len(keys)

    def remove_source(self, source, year=None):
        """Remove one file's records (only that year's when given: the same file name may be used in other years)."""
        where, args = ('source=? and year=?', (source, year)) if year is not None else ('source=?', (source,))
        with self._lock, self._db() as db:
            n = db.execute(f'delete from cases where {where}', args).rowcount
            self.version += 1
            self._pool.clear()
        return n

    def years(self):
        with self._db() as db:
            return [y for (y,) in db.execute('select distinct year from cases order by year')]

    def pool(self, year):
        """Keys, years and vectors of records from years before `year` (cached until the store changes)."""
        key = (year, self.version)
        if key not in self._pool:
            with self._db() as db:
                rows = db.execute('select key, year, vec from cases where year < ? order by year, key', (year,)).fetchall()
            keys = [r[0] for r in rows]
            mat = np.frombuffer(b''.join(r[2] for r in rows), dtype=np.float32).reshape(len(rows), -1) if rows else np.zeros((0, 1024), np.float32)
            self._pool = {key: (keys, np.array([r[1] for r in rows]), mat)}
        return self._pool[key]

    def training_rows(self, years):
        """(records, vectors) of `years` for model training (app/disclosure/train.py), in a fixed order."""
        years = sorted({int(y) for y in years})
        if not years:
            return [], np.zeros((0, 1024), np.float32)
        cols = ('key', 'year', 'folder_title', 'title', 'department', 'electronic_status', 'decision', 'codes')
        with self._db() as db:
            got = db.execute(f"select {', '.join(cols)}, vec from cases where year in ({','.join('?' * len(years))}) "
                             'order by year, key', years).fetchall()
        rows = [dict(zip(cols, (v if v is not None else '' for v in r[:-1]))) for r in got]
        vecs = np.frombuffer(b''.join(r[-1] for r in got), dtype=np.float32).reshape(len(got), -1) if got else np.zeros((0, 1024), np.float32)
        return rows, vecs

    def neighbors(self, vectors, year, k=7):
        keys, years, mat = self.pool(year)
        if not len(keys):
            return [[] for _ in range(len(vectors))], {}
        out, used = [], set()
        for s in range(0, len(vectors), 1024):
            sim = vectors[s:s + 1024] @ mat.T
            ix = np.argpartition(-sim, min(k, sim.shape[1] - 1), axis=1)[:, :k] if sim.shape[1] > k else np.tile(np.arange(sim.shape[1]), (len(sim), 1))
            for row, cand in zip(sim, ix):
                order = cand[np.argsort(-row[cand], kind='stable')]
                out.append([[keys[j], round(float(row[j]), 3)] for j in order])
                used.update(keys[j] for j in order)
        return out, self.details(used)

    # ---- 과거 유형 (담당자의 유형별 분류 목록, 또는 작업에서 확정한 유형): typelearn.py
    def set_types(self, labels):
        """labels: {key: 유형}. -> rows updated."""
        n = 0
        with self._lock, self._db() as db:
            for k, t in labels.items():
                n += db.execute('update cases set rtype = ? where key = ?', (t, k)).rowcount
        return n

    def type_rows(self, year):
        """(key, 제목, 부서, 생산일자) of one year, to match a 유형별 분류 목록."""
        with self._db() as db:
            return db.execute('select key, title, department, production_date from cases where year = ?', (year,)).fetchall()

    def type_signature(self, year):
        """What the learner for evaluation year `year` would learn from (changes when 과거 유형 change); '' = nothing."""
        with self._db() as db:
            rows = db.execute('select year, rtype, count(*) from cases where year < ? and rtype is not null '
                              'group by year, rtype order by year, rtype', (year,)).fetchall()
        return '|'.join(f'{y}:{t}:{n}' for y, t, n in rows)

    def type_training(self, year):
        with self._db() as db:
            rows = db.execute('select rtype, vec from cases where year < ? and rtype is not null order by year, key', (year,)).fetchall()
        labels = [r[0] for r in rows]
        mat = np.frombuffer(b''.join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1) if rows else np.zeros((0, 1024), np.float32)
        return labels, mat

    def type_counts(self):
        """{과거 유형: 건수} over all years (for the 유형 나누기 설정)."""
        with self._db() as db:
            return dict(db.execute('select rtype, count(*) from cases where rtype is not null group by rtype').fetchall())

    def folder_decisions(self, year):
        """(기록물철, 연도, 공개구분, 건수) of records from years before `year` — for the 기준서 '과거 재분류' notes."""
        with self._db() as db:
            return db.execute('select folder_title, year, decision, count(*) from cases where year < ? '
                              'group by folder_title, year, decision', (year,)).fetchall()

    def details(self, keys):
        keys = list(keys)
        out = {}
        cols = ('key', 'year', 'doc_no', 'folder_title', 'title', 'department', 'decision', 'codes', 'limit_text', 'opinion', 'source', 'sheet', 'row')
        with self._db() as db:
            for s in range(0, len(keys), 900):
                part = keys[s:s + 900]
                for r in db.execute(f"select {','.join(cols)} from cases where key in ({','.join('?' * len(part))})", part):
                    out[r[0]] = dict(zip(cols, r))
        return out
