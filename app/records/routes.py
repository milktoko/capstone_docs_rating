"""기록물 평가 API (/api/...): list upload → kNN judgment → 확정·변경 → 심의서 / AI 상세 분석 downloads,
plus the case store (사례 저장소) and policy versions (준칙 판). Storage: var/jobs, var/cases.sqlite, var/policies."""
from __future__ import annotations

import functools
import json
import re
import threading
import time
import traceback
import uuid
from collections import Counter
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from ..common import ROOT, VAR, XLSX, JobStore, now_text, read_limited, this_year, write_json
from ..tags import TAGS_VERSION, build_tags
from .cases import CaseStore, committee_cases, normalize_label, record_keys
from .engine import DECISION_TEXT, Engine, NoCases
from .io_files import (FORM_RULES, check_rows, form_reason, inspection, read_file, write_form_workbook, write_input_template,
                       write_workbook)
from .policies import PolicyStore, groups_from_json

MAX_UPLOAD = 20 * 1024 * 1024
MAX_ROWS = 20000
# Case years the kNN uses by default. Judged with only earlier cases, using every year was worst for both lists
# tried: 2026 list 94.3% with 2024 only vs 92.4% with 2015~2024 (dangerous disposals 165 vs 212), 2024 list 95.2%
# with 2023 only, 96.1% with 2019~2023, 94.1% with 2015~2023; see README.
DEFAULT_RECENT = 1
DECISIONS = ('폐기', '재책정 10년', '재책정 30년', '보류')

router = APIRouter(prefix='/api')
engine: Engine | None = None
cases = CaseStore(VAR / 'cases.sqlite')  # long-lived, unlike uploads; back it up
policies = PolicyStore(VAR / 'policies', ROOT / 'data/policy.json')  # also long-lived
jobs = JobStore(VAR / 'jobs')


def ready():
    return engine is not None


@functools.lru_cache(maxsize=4)
def job_results(job_id):
    return json.loads((jobs.dir(job_id) / 'results.json').read_text())['results']


def job_name(meta):
    """The name shown for a job: the user's name for it, else the uploaded file name without extension."""
    return meta.get('name') or Path(meta['filename']).stem


def check_year(year):
    if not 2000 <= year <= 2100:
        raise HTTPException(422, '평가연도는 2000~2100 사이여야 합니다.')
    if not cases.years(year):
        raise HTTPException(422, str(NoCases(year)))


def summarize(results, errors, warnings):
    count = lambda f: sum(1 for r in results if f(r))
    return {'n': len(results), 'errors': len(errors), 'warnings': len({(w.get('sheet'), w['row']) for w in warnings}),
            'decisions': {k: count(lambda r, k=k: r['decision_text'] == k) for k in DECISIONS},
            'review': count(lambda r: r['review_required']),
            'policy': {k: count(lambda r, k=k: r['policy_status_label'] == k)
                       for k in ('준칙과 일치', '준칙과 불일치', '준칙 불확실', '준칙 외 사유 필요', '판단 불가')},
            'retain_warning': count(lambda r: bool((r.get('policy') or {}).get('retain_warning')))}


def run_job(job_id):
    meta = jobs.update(job_id, status='running', started=time.time())
    folder = jobs.dir(job_id)
    up = read_file(folder / meta['stored_name'], meta['filename'])
    rows, info, errors, source = up.rows, up.info, up.errors, up.source
    check_rows_count(up)
    year, recent = meta['year'], meta.get('recent') or None
    # Resolve the policy version now, not at upload: a version saved while the job waited would otherwise differ
    # from the one shown.
    try:
        policy = (policies.get(meta['policy']) if meta.get('policy') else policies.for_year(year))['version']
    except KeyError:
        raise ValueError('선택한 준칙 판이 지워져 판정할 수 없습니다. 다른 판을 골라 다시 판정해 주세요.')
    jobs.update(job_id, source=source, total=len(rows), stage='판정 준비 중',
                policy_version={k: policy[k] for k in ('id', 'title', 'effective_date')})
    results, memory = engine.predict(rows, year, recent=recent, policy=policy['id'],
                                     progress=lambda done, total: jobs.update(job_id, done=done, stage='판정 중'),
                                     say=lambda text: jobs.update(job_id, stage=text))
    for r, i in zip(results, info):
        r['row'], r['serial'], r['carry'] = i['row'], i['serial'], i['carry']
        if i.get('sheet'):
            r['sheet'] = i['sheet']
    warnings = check_rows(rows, info, year)
    write_json(folder / 'results.json', {'results': results, 'errors': errors, 'warnings': warnings})
    jobs.update(job_id, status='done', finished=time.time(), summary=summarize(results, errors, warnings), memory=memory,
                case_years=[int(y) for y in memory['years']])


def warm_up():
    """Prepare this year's default memory in the background, at start-up and after the cases change, so the next
    list does not wait for it."""
    try:
        if cases.years(this_year()):
            engine.memory_info(this_year(), DEFAULT_RECENT or None)
    except Exception:
        traceback.print_exc()


def warm_up_later():
    threading.Thread(target=warm_up, daemon=True).start()


def start(device):
    global engine
    jobs.recover()
    if device.startswith('cuda'):
        import torch
        if not torch.cuda.is_available():
            print('CUDA GPU를 찾지 못해 CPU로 실행합니다 (GPU 번호·드라이버, uv sync --extra cu130 설치를 확인하세요).', flush=True)
            device = 'cpu'
    engine = Engine(cases, policies, device=device)
    warm_up_later()
    jobs.start(run_job)


# ---------- upload ----------
@router.get('/info')
def info():
    year = this_year()
    return {'model_version': engine.settings['version'], 'default_year': year, 'default_recent': DEFAULT_RECENT,
            'risk_threshold': engine.settings['risk_threshold'], 'cases': case_years(), 'form_rules': FORM_RULES,
            'policy_title': policies.for_year(year)['document']['title'], 'device': engine.device}


def sheet_suffix(file: UploadFile):
    suffix = Path(file.filename or '').suffix.lower()
    if suffix == '.xls':
        raise HTTPException(422, '옛 엑셀 형식(.xls)은 읽을 수 없습니다. 엑셀에서 "다른 이름으로 저장 → Excel 통합 문서(.xlsx)"로 바꿔 올려 주세요.')
    if suffix not in ('.xlsx', '.xlsm', '.csv'):
        raise HTTPException(422, '엑셀(.xlsx) 또는 CSV 파일만 올릴 수 있습니다.')
    return suffix


def check_rows_count(up):
    if not up.rows:
        first = '; '.join(f"{e['row']}행: {e['error']}" for e in up.errors[:3])
        raise ValueError('판정할 수 있는 행이 하나도 없습니다.' + (f' 읽지 못한 행 {len(up.errors):,}건 — {first}' if first else
                                                       ' 머리글 아래에 기록이 있는지 확인해 주세요.'))
    if len(up.rows) > MAX_ROWS:
        raise ValueError(f'한 번에 {MAX_ROWS:,}건까지 처리할 수 있습니다. ({len(up.rows):,}건) 파일을 나눠 올려 주세요.')


def _read_saved(data, suffix, name):
    tmp = VAR / f'upload_{uuid.uuid4().hex[:8]}{suffix}'
    tmp.write_bytes(data)
    try:
        return read_file(tmp, Path(name).name)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception:
        traceback.print_exc()
        raise HTTPException(422, '파일을 읽지 못했습니다. 기록물평가심의서 엑셀(.xlsx)인지 확인해 주세요.')
    finally:
        tmp.unlink(missing_ok=True)


async def read_upload_file(file: UploadFile):
    """(raw bytes, suffix, parsed Upload); a file that cannot be read at all is refused here, before any job."""
    suffix = sheet_suffix(file)
    data = await read_limited(file, MAX_UPLOAD)
    if not data:
        raise HTTPException(422, '빈 파일입니다.')
    return data, suffix, await run_in_threadpool(_read_saved, data, suffix, file.filename)


@router.post('/inspect')
async def inspect_file(file: UploadFile = File(...), year: int | None = Form(None)):
    """What would be read from a list, checked for `year`, without judging it."""
    year = year or this_year()
    _, _, up = await read_upload_file(file)
    return inspection(up, year)


@router.get('/template')
def input_template(year: int | None = None):
    year = year if year and 2000 <= year <= 2100 else this_year()
    path = VAR / f'template_{uuid.uuid4().hex[:8]}.xlsx'
    write_input_template(path, year)
    return FileResponse(path, filename=f'{year}년 기록물평가심의서_양식.xlsx', background=BackgroundTask(path.unlink, missing_ok=True),
                        media_type=XLSX)


# ---------- jobs ----------
@router.post('/jobs')
async def create_job(file: UploadFile = File(...), year: int | None = Form(None), recent: int = Form(DEFAULT_RECENT),
                     policy: str = Form('')):
    """recent: how many of the latest case years before `year` to use (0 = all). policy: policy version id
    ('' = the version in effect for `year`)."""
    year = year or this_year()
    check_year(year)
    if not 0 <= recent <= 50:
        raise HTTPException(422, '참고할 사례 기간을 확인해 주세요.')
    if policy:
        try:
            policies.get(policy)
        except KeyError:
            raise HTTPException(422, '선택한 준칙 판을 찾을 수 없습니다.')
    data, suffix, up = await read_upload_file(file)
    try:
        check_rows_count(up)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return jobs.create({'filename': Path(file.filename).name, 'year': year, 'recent': recent, 'policy': policy,
                        'case_years': cases.years(year, recent or None), 'total': None}, data, suffix)


@router.get('/jobs')
def list_jobs():
    return jobs.all()


@router.get('/jobs/{job_id}')
def get_job(job_id: str):
    return jobs.with_queue(job_id)


class JobName(BaseModel):
    name: str = Field(max_length=100)


@router.patch('/jobs/{job_id}')
def rename_job(job_id: str, body: JobName):
    return jobs.rename(job_id, body.name)


@router.delete('/jobs/{job_id}')
def delete_job(job_id: str):
    out = jobs.delete(job_id)
    job_results.cache_clear()
    return out


@router.get('/jobs/{job_id}/results')
def get_results(job_id: str):
    jobs.done_meta(job_id)
    return FileResponse(jobs.dir(job_id) / 'results.json', media_type='application/json')


@router.get('/jobs/{job_id}/download')
def download(job_id: str, format: str = 'form'):
    """format=form: same layout as the 2024 final 심의서 (현황표 + 전체목록). format=detail: scores, neighbours, policy per row."""
    meta = jobs.done_meta(job_id)
    if format not in ('form', 'detail'):
        raise HTTPException(422, '알 수 없는 다운로드 형식입니다.')
    folder = jobs.dir(job_id)
    data = json.loads((folder / 'results.json').read_text())
    # A file per request: two downloads at once must not overwrite the file the other is still sending.
    path = folder / f'result_{format}_{uuid.uuid4().hex[:8]}.xlsx'
    info = {'source': meta.get('source', meta['filename']), 'year': meta['year'], 'model_version': engine.settings['version'],
            'memory': meta.get('memory'), 'policy_version': meta.get('policy_version')}
    with jobs.review_lock:  # rebuilt on each download so it carries the latest 확정/변경
        if format == 'form':
            reviews = jobs.reviews(job_id)
            write_form_workbook(path, data['results'], info, reviews)
            jobs.mark_download(job_id, reviews)
        else:
            write_workbook(path, data['results'], data['errors'], info, jobs.reviews(job_id), data.get('warnings', ()))
    name = job_name(meta) + ('_심의서.xlsx' if format == 'form' else '_AI상세.xlsx')
    return FileResponse(path, filename=name, background=BackgroundTask(path.unlink, missing_ok=True), media_type=XLSX)


# ---------- reviews ----------
class Review(BaseModel):
    action: str = Field(pattern='^(confirm|change|clear)$')
    decision: str | None = None
    policy: str | None = Field(default=None, max_length=200)
    memo: str | None = Field(default=None, max_length=2000)
    reason: str | None = Field(default=None, pattern='^(both|policy|memo)$')  # what the 심의서 사유 uses on change
    reviewer: str | None = Field(default=None, max_length=50)


class BatchReview(Review):
    rows: list[int] = Field(min_length=1, max_length=MAX_ROWS)


def with_reason(job_id, reviews):
    """Adds the 심의서 K열 text each review produces, so the screen shows exactly what will be written."""
    rows = job_results(job_id)
    return {k: dict(v, reason_text=form_reason(rows[int(k)], v)) for k, v in reviews.items()}


def check_review(review: Review):
    if review.action == 'change' and review.decision not in DECISIONS:
        raise HTTPException(422, '변경할 결정을 선택해 주세요.')
    if review.action == 'change' and review.decision != '폐기' and not (review.policy or '').strip() and not (review.memo or '').strip():
        raise HTTPException(422, '폐기가 아닌 결정으로 바꿀 때는 심의서 사유에 쓸 준칙이나 메모가 필요합니다.')


def make_review(review: Review, batch=None):
    out = {'status': 'confirmed' if review.action == 'confirm' else 'changed',
           'decision': review.decision if review.action == 'change' else None,
           'policy': (review.policy or '').strip() or None, 'memo': (review.memo or '').strip() or None,
           'reason': review.reason if review.action == 'change' else None,
           'reviewer': (review.reviewer or '').strip() or None, 'time': now_text()}
    if batch:
        out['batch'] = batch  # set by 일괄 확정·변경, so the batch can be undone and the export can say so
    return out


@router.get('/jobs/{job_id}/reviews')
def get_reviews(job_id: str):
    if jobs.meta(job_id)['status'] != 'done':
        return {}
    return with_reason(job_id, jobs.reviews(job_id))


@router.put('/jobs/{job_id}/reviews/{idx}')
def put_review(job_id: str, idx: int, review: Review):
    meta = jobs.meta(job_id)
    if meta['status'] != 'done' or not 0 <= idx < meta['summary']['n']:
        raise HTTPException(404, '해당 행을 찾을 수 없습니다.')
    check_review(review)
    key = str(idx)
    with jobs.review_lock:
        reviews = jobs.reviews(job_id)
        if review.action == 'clear':
            reviews.pop(key, None)
        else:
            reviews[key] = make_review(review)
        jobs.save_reviews(job_id, reviews)
    return with_reason(job_id, {key: reviews[key]})[key] if key in reviews else {}


# ---------- 일괄 확정·변경 (log and undo: common.JobStore) ----------
def changed_rows(job_id, reviews, keys):
    """{row: review with reason text, or None when the row has no review now}."""
    present = with_reason(job_id, {k: reviews[k] for k in keys if k in reviews})
    return {k: present.get(k) for k in keys}


@router.post('/jobs/{job_id}/reviews/batch')
def batch_review(job_id: str, body: BatchReview):
    """One 확정 / 변경 / 확인 취소 for many rows at once, undoable as a whole."""
    meta = jobs.meta(job_id)
    if meta['status'] != 'done':
        raise HTTPException(404, '해당 작업의 결과가 없습니다.')
    rows = sorted(set(body.rows))
    if any(not 0 <= i < meta['summary']['n'] for i in rows):
        raise HTTPException(422, '없는 행이 들어 있습니다. 화면을 새로 고친 뒤 다시 선택해 주세요.')
    check_review(body)
    keys = [str(i) for i in rows]
    entry, reviews = jobs.apply_batch(job_id, keys, lambda k, bid: make_review(body, bid), body.action,
                                      (body.reviewer or '').strip(), body.decision if body.action == 'change' else None)
    return {'batch': jobs.batch_view(entry), 'reviews': changed_rows(job_id, reviews, keys)}


@router.get('/jobs/{job_id}/batches')
def list_batches(job_id: str):
    return [jobs.batch_view(e) for e in jobs.batches(job_id)]


@router.post('/jobs/{job_id}/batches/{bid}/undo')
def undo_batch(job_id: str, bid: str):
    entry, reviews = jobs.undo_batch(job_id, bid)
    return {'batch': jobs.batch_view(entry), 'reviews': changed_rows(job_id, reviews, list(entry['previous']))}


# ---------- the steps after 판정: 확인 → 심의서 → 심의 결과 (common.JobStore keeps download and result) ----------
@router.get('/jobs/{job_id}/stage')
def job_stage(job_id: str):
    jobs.done_meta(job_id)
    return jobs.stage(job_id)


def compare_committee(job_id, found):
    """Match the uploaded 심의회 decisions to this job's rows (same key as the case store) and compare them with the
    AI 제안 and the person's 확정·변경. -> (summary, {row: 심의 결과})."""
    meta, rows = jobs.meta(job_id), job_results(job_id)
    at = {k: i for i, k in enumerate(record_keys(meta['year'], [r['metadata'] for r in rows]))}
    with jobs.review_lock:
        reviews = jobs.reviews(job_id)
    finals, c = {}, Counter()
    for case in found:
        i = at.get(case['key'])
        if i is None:
            c['file_only'] += 1
            continue
        final, r, rv = DECISION_TEXT[case['label']], rows[i], reviews.get(str(i))
        finals[str(i)] = final
        c['ai_same' if r['decision_text'] == final else 'ai_diff'] += 1
        c['ai_kept'] += r['decision_text'] == '폐기' and final != '폐기'  # AI said 폐기, the committee kept it
        person = (rv['decision'] if rv['status'] == 'changed' else r['decision_text']) if rv else None
        c['person_open' if person is None else 'person_same' if person == final else 'person_diff'] += 1
    summary = {'matched': len(finals), 'job_only': len(rows) - len(finals), 'labels': dict(Counter(finals.values())),
               **{k: c[k] for k in ('file_only', 'ai_same', 'ai_diff', 'ai_kept', 'person_same', 'person_diff', 'person_open')}}
    return summary, finals


@router.post('/jobs/{job_id}/result')
async def job_result(job_id: str, file: UploadFile = File(...), dry_run: bool = Form(False), force: bool = Form(False)):
    """심의 결과 올리기 from the job: the final 심의서 of this list, registered as cases of the job's year (as the store
    tab does) and compared with this job's AI 제안 and 확정·변경."""
    meta = jobs.done_meta(job_id)
    year = meta['year']
    if year > this_year():
        raise HTTPException(422, f'평가연도 {year}년은 아직 오지 않아 심의 결과를 올릴 수 없습니다.')
    _, _, up = await read_upload_file(file)
    found, report = committee_report(up, year, file.filename)
    summary, finals = await run_in_threadpool(compare_committee, job_id, found)
    if not summary['matched']:
        raise HTTPException(422, '이 작업의 목록과 같은 기록을 하나도 찾지 못했습니다. 이 작업에 올린 목록의 최종 심의서인지 확인해 주세요.')
    report['compare'] = summary
    if dry_run:
        return report
    register_committee(found, report, force)
    jobs.save_result(job_id, {'file': Path(file.filename).name, 'source': report['source'], 'written': report['written'], **summary}, finals)
    return report


@router.get('/jobs/{job_id}/result')
def job_result_view(job_id: str):
    return jobs.result(job_id)


# ---------- 제목 태그 (app/tags.py) ----------
def encode_words(words):
    with engine._lock:  # the encoder is shared with judging
        return engine.encoder.encode(words, normalize_embeddings=True, show_progress_bar=False)


@router.get('/jobs/{job_id}/tags')
def job_tags(job_id: str):
    jobs.done_meta(job_id)
    path = jobs.dir(job_id) / 'tags.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get('version') == TAGS_VERSION:
            return saved['tags']
    tags = build_tags([r['metadata']['title'] for r in job_results(job_id)], encode_words)
    write_json(path, {'version': TAGS_VERSION, 'tags': tags})
    return tags


# ---------- case store ----------
def case_years():
    years = cases.summary()['years']
    for y in years:
        y['labels'] = {DECISION_TEXT[label]: n for label, n in y['labels'].items()}
    return years


@router.get('/cases')
def case_summary():
    """Years and sources; each source says where it came from (a job's 심의 결과 올리기, else this tab or the script)."""
    by_job = jobs.result_jobs()
    sources = [dict(x, job=by_job.get((x['source'], x['year']))) for x in cases.summary()['sources']]
    return {'years': case_years(), 'sources': sources}


def committee_report(up, year, filename):
    """(cases, report) of an uploaded final 심의서 for 심의 연도 `year` (심의회 의견 column -> cases of that year).
    Used by the store's upload and by a job's 심의 결과 올리기."""
    if not up.rows:
        raise HTTPException(422, '읽을 수 있는 행이 없습니다.' + (f" 예: {up.errors[0]['row']}행 {up.errors[0]['error']}" if up.errors else ''))
    if 'committee' not in up.carry:
        raise HTTPException(422, "'심의회 의견' 열이 없습니다. 심의회 결과까지 적힌 최종 심의서를 올려 주세요. "
                                 "(2024·2026 심의서에서는 L열 머리글이 '심의회 의견'입니다)")
    source = Path(filename).name  # a source is the file name: one year may come in several files
    found, _ = committee_cases(up.rows, up.info, year, source)
    raw = [re.sub(r'\s', '', str((i.get('carry') or {}).get('committee') or '')) for i in up.info]
    labelled = {c['key'] for c in found}
    unknown = Counter(v for v in raw if v and normalize_label(v) is None)
    if not found:
        raise HTTPException(422, "심의회 의견 칸에서 결정(폐기·보존기간 재책정(10년/30년)·보류)을 하나도 찾지 못했습니다."
                                 + (f" 적힌 값 예: {', '.join(v for v, _ in unknown.most_common(3))}" if unknown else ' 칸이 모두 비어 있습니다.'))
    report = {'source': source, 'year': year, 'title_year': up.title_year, 'n': len(up.rows), 'found': len(found),
              'blank': raw.count(''), 'unknown': unknown.most_common(10), 'n_errors': len(up.errors),
              'errors': up.errors[:50], 'labels': dict(Counter(DECISION_TEXT[c['label']] for c in found)),
              'mapped': sum(1 for c in found if c['raw_label']), 'existing': cases.count_existing(labelled),
              'other_sources': [x['source'] for x in cases.summary()['sources'] if x['year'] == year and x['source'] != source]}
    return found, report


def register_committee(found, report, force):
    """Write the cases (after the dry run was shown). A year other than the list's own title needs force."""
    if report['title_year'] and report['title_year'] != report['year'] and not force:
        raise HTTPException(422, f"파일 제목은 {report['title_year']}년 심의서인데 심의 연도를 {report['year']}년으로 넣었습니다. 연도를 확인해 주세요.")
    report['written'] = cases.upsert(found)
    warm_up_later()
    return report


@router.post('/cases/import')
async def import_cases(file: UploadFile = File(...), year: int = Form(...), dry_run: bool = Form(False),
                       force: bool = Form(False)):
    """Committee results of a finished 심의서 (심의회 의견 column) -> cases of that year.

    dry_run: only report what would be registered. A year different from the one in the list's own title is
    refused unless force, since cases of the wrong year would leak into (or be missing from) later judgments.
    """
    if not 2000 <= year <= this_year():
        raise HTTPException(422, f'심의 연도는 2000~{this_year()} 사이여야 합니다. 심의회가 끝난 해를 넣어 주세요.')
    _, _, up = await read_upload_file(file)
    found, report = committee_report(up, year, file.filename)
    return report if dry_run else register_committee(found, report, force)


@router.delete('/cases')
def delete_cases(source: str, year: int | None = None):
    deleted = cases.remove_source(source, year)
    warm_up_later()
    return {'deleted': deleted}


@router.get('/memory')
def memory_status():
    """What the AI is prepared with right now (see README: what is rebuilt when cases change)."""
    return {'prepared': engine.prepared()}


# ---------- policy versions ----------
@router.get('/policies')
def policy_versions():
    return {'versions': policies.versions(), 'current': policies.for_year(this_year())['version']['id']}


def _policy(vid):
    try:
        return policies.get(vid)
    except KeyError:
        raise HTTPException(404, '준칙 판을 찾을 수 없습니다.')


@router.get('/policies/{vid}')
def policy_version(vid: str):
    return _policy(vid)


class PolicyTask(BaseModel):
    id: str | None = None
    name: str = Field(max_length=200)
    retention: str
    description: str = Field(default='', max_length=5000)
    record_types: list[str] = Field(default_factory=list, max_length=200)
    remarks: str | None = Field(default=None, max_length=2000)


class PolicyGroup(BaseModel):
    name: str = Field(max_length=200)
    tasks: list[PolicyTask] = Field(max_length=1000)


class PolicyDraft(BaseModel):
    base: str
    title: str = Field(max_length=200)
    effective_date: str
    author: str = Field(default='', max_length=50)
    note: str = Field(default='', max_length=2000)
    groups: list[PolicyGroup] = Field(max_length=500)


def build_policy(base, groups, title, effective_date, author, note, dry_run):
    try:
        policy, changes = policies.build(base, groups, title, effective_date, author, note)
    except KeyError:
        raise HTTPException(404, '바탕이 된 준칙 판을 찾을 수 없습니다.')
    except ValueError as e:
        raise HTTPException(422, str(e))
    except (TypeError, AttributeError):
        raise HTTPException(422, '준칙 내용의 형식이 올바르지 않습니다. 이름·설명은 글자, 기록물 예시는 글자 목록이어야 합니다.')
    if not any(changes.values()):
        raise HTTPException(422, '바탕 판과 바뀐 내용이 없습니다.')
    if dry_run:
        return {'changes': changes, 'base': base}
    return {'version': policies.save(policy), 'changes': changes, 'base': base}


@router.post('/policies')
def save_policy(draft: PolicyDraft, dry_run: bool = False):
    """A specialist's edit of a version, saved as a new version (dry_run: only report the changes)."""
    return build_policy(draft.base, [g.model_dump() for g in draft.groups], draft.title, draft.effective_date,
                        draft.author, draft.note, dry_run)


@router.post('/policies/import')
async def import_policy(file: UploadFile = File(...), effective_date: str = Form(...), title: str = Form(''),
                        author: str = Form(''), note: str = Form(''), dry_run: bool = Form(False)):
    """A policy.json-shaped file (hierarchy.sub_functions[].unit_tasks[]) saved as a new version on top of the
    latest one. Tasks are matched to existing ones by id, then by name, so their links carry over."""
    data = await read_limited(file, MAX_UPLOAD)
    base = policies.versions()[-1]['id']
    try:
        uploaded = json.loads(data.decode('utf-8-sig'))
        groups = groups_from_json(uploaded, policies.get(base))
        doc = uploaded.get('document')
        title = title or (doc.get('title') if isinstance(doc, dict) else None) or policies.get(base)['document']['title']
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise HTTPException(422, 'JSON 파일을 읽지 못했습니다.')
    except (KeyError, TypeError, AttributeError):
        raise HTTPException(422, '준칙 JSON 형식이 아닙니다. hierarchy → sub_functions → unit_tasks 구조가 필요합니다.')
    return build_policy(base, groups, title, effective_date, author, note, dry_run)


@router.get('/policies/{vid}/download')
def download_policy(vid: str):
    policy = _policy(vid)
    name = f"policy_{policy['version']['effective_date']}.json"
    return Response(json.dumps(policy, ensure_ascii=False, indent=1), media_type='application/json',
                    headers={'Content-Disposition': f"attachment; filename*=UTF-8''{name}"})


@router.delete('/policies/{vid}')
def delete_policy(vid: str):
    try:
        policies.delete(vid)
    except KeyError:
        raise HTTPException(404, '준칙 판을 찾을 수 없습니다.')
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {'deleted': vid}


@router.get('/policy/pdf')
def policy_pdf():
    return FileResponse(ROOT / 'data/policy.pdf', media_type='application/pdf',
                        headers={'Content-Disposition': "inline; filename*=UTF-8''policy_2024.pdf"})
