"""심의 사례 저장소: the past committee decisions the kNN may consult.

A list judged for evaluation year Y only uses cases from years before Y (optionally only the most recent of
those years), so a year's own results never inform that year's judgments. Cases come only from the 심의회 의견 of
finished 심의서 that a user registers (사례 저장소 tab or scripts/import_cases.py).
"""
from __future__ import annotations

import re
import sqlite3
import threading
from collections import Counter
from datetime import datetime

import numpy as np

FIELDS = ('department', 'production_year', 'retention_years', 'expiry_year', 'title', 'volumes')

# job_id/row_idx/kind are unused leftovers kept so existing databases still open.
SCHEMA = '''
create table if not exists cases(
  key text primary key, year integer not null, label text not null, kind text not null,
  source text not null, job_id text, row_idx integer,
  department text, production_year integer, retention_years integer, expiry_year integer, title text, volumes integer,
  emb blob, added text not null, raw_label text);
create index if not exists cases_year on cases(year);
create table if not exists versions(year integer primary key, v integer not null);
'''


def normalize_label(value):
    """'보존기간\n재책정(10년)', ' 폐기', '재책정 10년' -> the model's label, or None.

    The model has two re-retention classes. Older lists also say 재책정(5년), 재책정(영구/준영구) or just 재책정:
    5년 and unspecified go to 10년 (the most common re-retention), 영구/준영구 to 30년 (long-term).
    """
    v = re.sub(r'\s', '', str(value or ''))
    if v == '폐기' or v == '보류':
        return v
    hit = re.fullmatch(r'(?:보존기간)?재책정(?:\(?(\d+년|준영구|영구)\)?)?', v)
    if not hit:
        return None
    period = hit.group(1)
    return '보존기간재책정(30년)' if period in ('30년', '준영구', '영구') else '보존기간재책정(10년)'


def record_keys(year, metas):
    """Same list, same record -> same key, so importing a list again updates its cases instead of duplicating.
    Identical metadata rows within one list are told apart by their order."""
    seen = Counter()
    out = []
    for m in metas:
        base = '|'.join(str(m[f]) for f in FIELDS)
        seen[base] += 1
        out.append(f'{year}|{base}|{seen[base]}')
    return out


def committee_cases(rows, info, year, source):
    """Cases from an uploaded 심의서 whose 심의회 의견 column is filled. Returns (cases, rows without a usable label)."""
    keys = record_keys(year, [r['metadata'] for r in rows])
    cases, skipped = [], 0
    for key, r, i in zip(keys, rows, info):
        raw = (i.get('carry') or {}).get('committee')
        label = normalize_label(raw)
        if label is None:
            skipped += 1
            continue
        raw = re.sub(r'\s', '', str(raw))
        cases.append({'key': key, 'year': year, 'label': label, 'source': source, 'metadata': r['metadata'],
                      'raw_label': raw if raw != label else None})
    return cases, skipped


class CaseStore:
    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        with self._db() as db:
            db.executescript(SCHEMA)
            if 'raw_label' not in [r[1] for r in db.execute('pragma table_info(cases)')]:
                db.execute('alter table cases add column raw_label text')
            # A source is the uploaded file's name (a year may come in several files). Older stores said
            # "2024년도 심의회 기록 (<file>)": keep only <file>.
            db.execute("update cases set source = substr(source, instr(source, '(') + 1, length(source) - instr(source, '(') - 1) "
                       "where source like '%년도 심의회 기록 (%)'")

    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _bump(db, years):
        for y in set(years):
            db.execute('insert into versions(year, v) values(?, 1) on conflict(year) do update set v = v + 1', (y,))

    def upsert(self, cases):
        """cases: dicts with key, year, label, source, metadata, raw_label. Returns how many were written."""
        now = datetime.now().strftime('%Y-%m-%d %H:%M')
        with self._lock, self._db() as db:
            # The key covers all metadata, so an existing row keeps its cached embedding.
            db.executemany(
                f"insert into cases(key, year, label, kind, source, {', '.join(FIELDS)}, added, raw_label) "
                f"values({', '.join('?' * (7 + len(FIELDS)))}) on conflict(key) do update set "
                "label = excluded.label, source = excluded.source, added = excluded.added, raw_label = excluded.raw_label",
                [(c['key'], c['year'], c['label'], 'committee', c['source'], *[c['metadata'][f] for f in FIELDS], now,
                  c.get('raw_label')) for c in cases])
            self._bump(db, [c['year'] for c in cases])
        return len(cases)

    def remove_source(self, source, year=None):
        """Remove one file's cases (only that year's when given: the same file name may be used in other years)."""
        where, args = ('source = ? and year = ?', (source, year)) if year is not None else ('source = ?', (source,))
        with self._lock, self._db() as db:
            years = [r['year'] for r in db.execute(f'select distinct year from cases where {where}', args)]
            n = db.execute(f'delete from cases where {where}', args).rowcount
            self._bump(db, years)
        return n

    def count_existing(self, keys):
        """How many of these case keys are already stored (re-registering a list updates them)."""
        keys = list(keys)
        with self._db() as db:
            return sum(db.execute(f"select count(*) from cases where key in ({','.join('?' * len(part))})", part).fetchone()[0]
                       for part in (keys[i:i + 900] for i in range(0, len(keys), 900)))

    def years(self, before_year, recent=None):
        """Years with cases before before_year; only the `recent` latest ones when given."""
        with self._db() as db:
            years = [r[0] for r in db.execute('select distinct year from cases where year < ? order by year', (before_year,))]
        return years[-recent:] if recent else years

    def state(self, before_year, years):
        """Changes whenever any case of `years` changes; used as the memory cache key."""
        with self._db() as db:
            rows = db.execute('select year, v from versions where year < ? order by year', (before_year,)).fetchall()
        return tuple((r['year'], r['v']) for r in rows if r['year'] in years)

    def load(self, years):
        if not years:
            return [], []
        with self._db() as db:
            rows = db.execute(f"select * from cases where year in ({','.join('?' * len(years))}) order by year, key",
                              list(years)).fetchall()
        cases = [{'key': r['key'], 'year': r['year'], 'label': r['label'], 'source': r['source'],
                  'metadata': {f: r[f] for f in FIELDS}} for r in rows]
        emb = [None if r['emb'] is None else np.frombuffer(r['emb'], dtype=np.float32) for r in rows]
        return cases, emb

    def save_embeddings(self, keys, emb):
        with self._lock, self._db() as db:
            db.executemany('update cases set emb = ? where key = ?',
                           [(np.asarray(e, dtype=np.float32).tobytes(), k) for k, e in zip(keys, emb)])

    def summary(self):
        """Per year: total, per decision and how many labels were mapped from older wording; per source: size."""
        with self._db() as db:
            rows = db.execute('select year, label, count(*) n, count(raw_label) mapped from cases group by year, label order by year')
            years = {}
            for r in rows:
                y = years.setdefault(r['year'], {'year': r['year'], 'n': 0, 'mapped': 0, 'labels': {}})
                y['n'] += r['n']
                y['mapped'] += r['mapped']
                y['labels'][r['label']] = r['n']
            sources = [dict(r) for r in db.execute(
                'select source, year, count(*) n, max(added) added from cases group by source, year order by year desc, max(added) desc')]
        return {'years': list(years.values()), 'sources': sources}
