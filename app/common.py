"""Pieces both tasks (기록물 평가, 공개 재분류) share: paths, JSON files, upload limits, downloads and the job store."""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from fastapi import HTTPException, UploadFile
from fastapi.responses import Response

ROOT = Path(__file__).resolve().parents[1]
# Operational data (cases, jobs, password…). APP_VAR points a test server at a copy, so tests never touch the real var/.
VAR = Path(os.environ['APP_VAR']).resolve() if os.environ.get('APP_VAR') else ROOT / 'var'
XLSX = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
INTERRUPTED = '서버가 다시 시작되어 작업이 중단되었습니다. 파일을 다시 올려 주세요.'


def this_year():
    """Read on every use: the service runs across new years."""
    return datetime.now().year


def now_text():
    return datetime.now().strftime('%Y-%m-%d %H:%M')


def write_json(path: Path, data):
    """Write through a temporary file so a reader never sees half a file."""
    tmp = path.with_name(f'{path.name}.{uuid.uuid4().hex[:6]}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')))
    tmp.replace(path)


async def read_limited(file: UploadFile, max_bytes: int):
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f'파일은 {max_bytes // (1024 * 1024)}MB까지 올릴 수 있습니다.')
    return data


def attachment(body: bytes, filename: str, media_type: str = XLSX):
    return Response(body, media_type=media_type, headers={'Content-Disposition': f"attachment; filename*=UTF-8''{quote(filename)}"})


def clean_name(name: str):
    """A job name usable in a file name."""
    name = re.sub(r'[\\/:*?"<>|\n\r\t]', ' ', name or '').strip()
    if not name:
        raise HTTPException(422, '이름을 넣어 주세요.')
    return name


class JobStore:
    """Upload jobs kept on disk until deleted: <root>/<id>/meta.json, the uploaded file, results and reviews.
    One worker thread runs queued jobs in order; meta.json and reviews.json are written under locks."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.queue: queue.Queue[str] = queue.Queue()
        self.meta_lock = threading.Lock()    # the worker's progress and a rename must not overwrite each other
        self.review_lock = threading.Lock()

    # ---- files
    def dir(self, job_id: str) -> Path:
        if not re.fullmatch(r'[0-9a-f]{12}', job_id or '') or not (self.root / job_id / 'meta.json').exists():
            raise HTTPException(404, '작업을 찾을 수 없습니다.')
        return self.root / job_id

    def meta(self, job_id: str) -> dict:
        return json.loads((self.dir(job_id) / 'meta.json').read_text())

    def update(self, job_id: str, **fields) -> dict:
        with self.meta_lock:
            meta = self.meta(job_id)
            meta.update(fields)
            write_json(self.root / job_id / 'meta.json', meta)
        return meta

    def done_meta(self, job_id: str, message='아직 결과가 준비되지 않았습니다.') -> dict:
        meta = self.meta(job_id)
        if meta['status'] != 'done':
            raise HTTPException(409, message)
        return meta

    def reviews(self, job_id: str) -> dict:
        path = self.dir(job_id) / 'reviews.json'
        return json.loads(path.read_text()) if path.exists() else {}

    def save_reviews(self, job_id: str, reviews: dict):
        write_json(self.dir(job_id) / 'reviews.json', reviews)

    # ---- the steps after 판정: 확인 → 심의서 내려받기 → 심의 결과 올리기
    @staticmethod
    def _sig(review: dict) -> str:
        """What a review puts in the 심의서 (not who or when), to tell whether it changed after a download."""
        return json.dumps({k: v for k, v in review.items() if k not in ('time', 'reviewer', 'batch')}, ensure_ascii=False, sort_keys=True)

    def mark_download(self, job_id: str, reviews: dict):
        """The 심의서 was just downloaded: keep what each row said, to count rows changed since."""
        write_json(self.dir(job_id) / 'download.json', {k: self._sig(v) for k, v in reviews.items()})
        self.update(job_id, review_download={'time': now_text(), 'reviewed': len(reviews)})

    def changed_since_download(self, job_id: str, reviews: dict | None = None):
        """Rows whose review differs from the last downloaded 심의서 (None if it was never downloaded)."""
        path = self.dir(job_id) / 'download.json'
        if not path.exists():
            return None
        snap = json.loads(path.read_text())
        now = {k: self._sig(v) for k, v in (self.reviews(job_id) if reviews is None else reviews).items()}
        return sum(snap.get(k) != now.get(k) for k in set(snap) | set(now))

    def stage(self, job_id: str) -> dict:
        meta = self.meta(job_id)
        return {'download': meta.get('review_download'), 'changed': self.changed_since_download(job_id),
                'result': meta.get('result'), 'reviewed': len(self.reviews(job_id))}

    def save_result(self, job_id: str, summary: dict, finals: dict):
        """심의 결과 uploaded for this job: summary in meta (작업 기록), each matched row's final decision in result.json."""
        write_json(self.dir(job_id) / 'result.json', {'summary': summary, 'finals': finals})
        self.update(job_id, result=dict(summary, time=now_text()))

    def result(self, job_id: str) -> dict:
        path = self.dir(job_id) / 'result.json'
        if not path.exists():
            raise HTTPException(404, '이 작업에는 아직 올린 심의 결과가 없습니다.')
        return dict(json.loads(path.read_text()), time=(self.meta(job_id).get('result') or {}).get('time'))

    def result_jobs(self) -> dict:
        """{(source file, year): the job whose 심의 결과 올리기 registered it} (for the store's 등록 출처)."""
        out = {}
        for path in self.root.glob('*/meta.json'):
            meta = json.loads(path.read_text())
            r = meta.get('result') or {}
            if r.get('file'):
                out[(r['file'], meta['year'])] = {'id': meta['id'], 'name': meta.get('name') or Path(meta['filename']).stem, 'year': meta['year']}
        return out

    # ---- 일괄 확정·변경: one review for many rows, logged in batches.json with the rows' previous state
    def batches(self, job_id: str) -> list[dict]:
        path = self.dir(job_id) / 'batches.json'
        return json.loads(path.read_text()) if path.exists() else []

    @staticmethod
    def batch_view(entry: dict) -> dict:
        return {k: entry.get(k) for k in ('id', 'time', 'reviewer', 'action', 'decision', 'n', 'undone', 'restored', 'skipped')}

    def apply_batch(self, job_id: str, keys: list[str], make, action: str, reviewer: str | None, decision: str | None):
        """make(key, batch_id) -> the review for that row (action 'clear' removes the rows' reviews).
        -> (log entry, reviews after)."""
        bid = uuid.uuid4().hex[:8]
        with self.review_lock:
            reviews = self.reviews(job_id)
            previous = {k: reviews.get(k) for k in keys}
            for k in keys:
                if action == 'clear':
                    reviews.pop(k, None)
                else:
                    reviews[k] = make(k, bid)
            self.save_reviews(job_id, reviews)
            entry = {'id': bid, 'time': now_text(), 'reviewer': reviewer or None, 'action': action, 'decision': decision,
                     'n': len(keys), 'previous': previous}
            log = self.batches(job_id)
            log.append(entry)
            write_json(self.dir(job_id) / 'batches.json', log)
        return entry, reviews

    def undo_batch(self, job_id: str, bid: str):
        """Puts back what the rows had before the batch. Rows reviewed again one by one after the batch keep that
        later review (counted as skipped). -> (log entry, reviews after)."""
        with self.review_lock:
            log = self.batches(job_id)
            entry = next((e for e in log if e['id'] == bid), None)
            if entry is None:
                raise HTTPException(404, '일괄 처리 기록을 찾을 수 없습니다.')
            if entry.get('undone'):
                raise HTTPException(422, '이미 되돌린 일괄 처리입니다.')
            reviews = self.reviews(job_id)
            restored = skipped = 0
            for k, prev in entry['previous'].items():
                cur = reviews.get(k)
                untouched = cur is None if entry['action'] == 'clear' else bool(cur) and cur.get('batch') == bid
                if not untouched:
                    skipped += 1
                    continue
                if prev is None:
                    reviews.pop(k, None)
                else:
                    reviews[k] = prev
                restored += 1
            self.save_reviews(job_id, reviews)
            entry.update(undone=now_text(), restored=restored, skipped=skipped)
            write_json(self.dir(job_id) / 'batches.json', log)
        return entry, reviews

    # ---- jobs
    def create(self, meta: dict, upload: bytes, suffix: str) -> dict:
        job_id = uuid.uuid4().hex[:12]
        folder = self.root / job_id
        folder.mkdir()
        stored = 'input' + suffix
        (folder / stored).write_bytes(upload)
        meta = {'id': job_id, **meta, 'stored_name': stored, 'status': 'queued', 'created': time.time(), 'done': 0}
        write_json(folder / 'meta.json', meta)
        self.queue.put(job_id)
        return meta

    def all(self) -> list[dict]:
        metas = []
        for path in self.root.glob('*/meta.json'):
            meta = json.loads(path.read_text())
            reviews = path.parent / 'reviews.json'
            rv = json.loads(reviews.read_text()) if reviews.exists() else {}
            meta['reviewed'] = len(rv)
            if meta.get('review_download'):
                meta['changed'] = self.changed_since_download(meta['id'], rv)
            metas.append(meta)
        return sorted(metas, key=lambda m: -m['created'])

    def with_queue(self, job_id: str) -> dict:
        meta = self.meta(job_id)
        waiting = list(self.queue.queue)
        meta['queue_ahead'] = waiting.index(job_id) if job_id in waiting else 0
        return meta

    def rename(self, job_id: str, name: str) -> dict:
        return self.update(job_id, name=clean_name(name))

    def delete(self, job_id: str):
        folder = self.dir(job_id)
        if self.meta(job_id)['status'] in ('queued', 'running'):
            raise HTTPException(409, '처리 중인 작업은 삭제할 수 없습니다.')
        shutil.rmtree(folder)
        return {'deleted': job_id}

    # ---- worker
    def recover(self):
        """Jobs cut off by a restart are marked failed (call at start-up, before the worker runs)."""
        for path in self.root.glob('*/meta.json'):
            meta = json.loads(path.read_text())
            if meta['status'] in ('queued', 'running'):
                meta.update(status='failed', error=INTERRUPTED)
                write_json(path, meta)

    def start(self, run):
        """Run queued jobs with run(job_id) in one thread. ValueError/RuntimeError messages are shown to the user;
        other errors are shown as a general failure. Either way the trace goes to the log."""

        def loop():
            while True:
                job_id = self.queue.get()
                try:
                    run(job_id)
                except Exception as e:
                    traceback.print_exc()
                    try:
                        self.update(job_id, status='failed', error=str(e) if isinstance(e, (ValueError, RuntimeError))
                                    else f'처리 중 오류가 발생했습니다: {e}')
                    except Exception:
                        traceback.print_exc()
                finally:
                    self.queue.task_done()
        threading.Thread(target=loop, daemon=True).start()
