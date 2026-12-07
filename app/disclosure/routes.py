"""공개 재분류 API (/api/disclosure/...) — same conventions as 기록물 평가, kept separate.

Input: only the 기록물관리시스템 원본 목록 ('조건별검색(기록물건)', io.read_original). Output: 공개재분류 심의서(최종)
(review.py, the 2024 layout), 공개재분류 기준서 (standard.py, 한글) and AI 상세 분석 (exports.py).
Storage (all under var/disclosure/, back it up): jobs/<id>/ (upload, meta, results, reviews, types, standard), cases.sqlite
(과거 기록, 과거 유형), criteria/ (세부기준 판), record_types.json (유형표), review_sheets.json (심의서 부서 시트 묶기).
Model files live in models/disclosure/ (scripts/disclosure_train.py); the 세부기준 and topic rules in data/disclosure/.
The AI writes only '비공개 추천' or '검토 필요'. A final 공개구분 (공개·부분공개·비공개) exists only as a person's review.
"""
import io
import json
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..common import ROOT, VAR, XLSX, JobStore, attachment, now_text, read_limited, this_year, write_json
from . import review, samples, standard, typelearn
from ..tags import TAGS_VERSION, build_tags
from .cases import DisclosureCaseStore
from .criteria import CriteriaStore, mapping_notes
from .exports import write_detail
from .io import ORIGINAL_NAMES, ORIGINAL_SHEET, parse_codes, parse_decision, read_opinion_file, read_original, suffix_of
from .text import model_metadata

DVAR = VAR / 'disclosure'
MAX_UPLOAD = 30 * 1024 * 1024
FINAL = ('비공개', '부분공개', '공개')  # human decisions only
PATHS = ['RoBERTa가 공개 쪽 → 검토', '위험이 문턱보다 높음 → 검토', '부서 보정으로 검토로 바뀜', '위험이 문턱 이하 → 비공개 추천', '부서 보정으로 비공개 추천']
# [머리글, 필수, 예시, 쓰는 곳, 판정에서 빼는 행] — the 11 columns of the 원본 목록, in the system's order. Every header
# must be there; 필수 = a row whose value is blank (공개여부: not '비공개') is left out (io.NOT_TARGET).
FORM_RULES = [
    ['순번', '선택', '1', '심의서의 일련번호 (비면 목록 순서)', ''],
    ['철분류번호', '선택', '02-7000000-HB000000-2016-000001', '쓰지 않음 (칸만 있으면 됨)', ''],
    ['철제목', '선택', '학력조회', 'AI 판단 · 심의서의 기록물철 (비어도 판정은 하지만 덜 정확함)', ''],
    ['건등록번호', '필수', '02-7000000-2016-000123', '심의서의 문서번호', '빈칸, 앞에 같은 번호가 있는 행'],
    ['건제목', '필수', '학력조회 회신', 'AI 판단 (가장 많이 보는 칸) · 심의서의 제목', '빈칸'],
    ['생산부서', '필수', '교무처 학사관리과', 'AI 판단 · 심의서의 부서 시트', '빈칸 (2024년 심의서도 뺐음)'],
    ['생산일자', '선택', '2016-01-31', '심의서의 생산일자 (파일 이름의 생산연도와 다르면 알림)', ''],
    ['유형구분', '선택', '결재·접수문서', '쓰지 않음', ''],
    ['공개여부', '필수', '비공개', '심의서의 공개구분', "'비공개'가 아닌 행 (재분류 대상 아님)"],
    ['전자여부', '선택', '전자', 'AI 판단 · 심의서의 전자여부', ''],
    ['생산시스템', '선택', '전자문서', '쓰지 않음', ''],
]
assert [r[0] for r in FORM_RULES] == ORIGINAL_NAMES
HWPX = 'application/hwp+zip'

router = APIRouter(prefix='/api/disclosure')
state = {'engine': None, 'loading': True, 'error': None, 'stage': '준비 중'}
DVAR.mkdir(parents=True, exist_ok=True)
jobs = JobStore(DVAR / 'jobs')
cases = DisclosureCaseStore(DVAR / 'cases.sqlite')
criteria = CriteriaStore(DVAR / 'criteria', ROOT / 'data/disclosure/criteria_inventory.json')
record_types = standard.TypeStore(DVAR / 'record_types.json')
type_learner = typelearn.TypeLearner(cases)
review_sheets = review.SheetStore(DVAR / 'review_sheets.json')


# ---------- start-up ----------
def start(device):
    """Loads the models in the background; the job worker starts once they are loaded."""
    jobs.recover()

    def load():
        try:
            from .engine import DisclosureEngine
            state['engine'] = DisclosureEngine(ROOT, device=device, say=lambda s: state.update(stage=s))
            st = state['engine'].status()
            print('disclosure engine:', json.dumps({k: v for k, v in st.items() if k != 'error'}, ensure_ascii=False), flush=True)
            if not st['ready']:
                print('disclosure:', st['error'], flush=True)
        except Exception as e:
            traceback.print_exc()
            state['error'] = f'공개 재분류 모델을 읽지 못했습니다: {e}'
        finally:
            state['loading'] = False
        jobs.start(run_job)
    threading.Thread(target=load, daemon=True).start()


def engine_problem():
    if state['loading']:
        return f"공개 재분류 모델을 준비하고 있습니다 ({state['stage']}). 1~2분 뒤에 다시 시도해 주세요."
    if state['error']:
        return state['error']
    eng = state['engine']
    if eng is not None and not eng.ready:
        return eng.status()['error']
    return None


def version_brief(doc):
    v = doc['version']
    return {'id': v['id'], 'effective_date': v['effective_date'], 'title': v['title'], 'original': bool(v.get('original'))}


# ---------- worker ----------
def run_job(job_id):
    meta = jobs.update(job_id, status='running', started=time.time(), stage='파일 읽는 중')
    eng = state['engine']
    if eng is None or not eng.ready:
        raise RuntimeError(engine_problem() or '공개 재분류 모델이 준비되지 않았습니다.')
    folder = jobs.dir(job_id)
    rows, info = read_original((folder / meta['stored_name']).read_bytes(), suffix_of(meta['stored_name']), meta['filename'])
    doc = criteria.get(meta['criteria_version']['id'])
    jobs.update(job_id, total=len(rows), done=0, stage='판정 준비')
    t0 = time.time()
    results, past = eng.predict(rows, meta['year'], cases, doc, criteria.original(),
                                progress=lambda stage, done=0: jobs.update(job_id, stage=stage, done=done), types=type_learner)
    for r in results:
        r['path_text'] = PATHS[r['path']]
    write_json(folder / 'results.json', {'rows': compact(results), 'past': past,
                                         'read': {k: info[k] for k in ('sheets', 'n_errors', 'errors', 'error_kinds', 'warnings')}})
    acts = Counter(r['action'] for r in results)
    sheets = info['sheets']
    jobs.update(job_id, status='done', finished=time.time(), done=len(results), stage='완료', seconds=round(time.time() - t0, 1),
                source=' · '.join(sheets[:3]) + (f' 외 {len(sheets) - 3}개 시트' if len(sheets) > 3 else ''),
                case_years=sorted({p['year'] for p in past.values()}),
                summary={'n': len(results), 'nonpublic': acts.get(2, 0), 'review': acts.get(1, 0), 'errors': info['n_errors'],
                         'evidence': dict(Counter(r['evidence']['status'] for r in results)),
                         'unknown_department': sum(not r['dept_known'] for r in results),
                         'version_notes': sum(bool(r['evidence']['version_notes']) for r in results)})


def compact(results):
    """Share repeated long texts (사유·확인사항 문장) across rows to keep results.json small."""
    strings, index = [], {}

    def s(text):
        if text not in index:
            index[text] = len(strings)
            strings.append(text)
        return index[text]
    for r in results:
        e = r['evidence']
        e['reason'] = s(e['reason'])
        for k in ('checks', 'cond', 'contexts', 'consent', 'exceptions', 'cues'):
            e[k] = [s(x) for x in e[k]]
    return {'strings': strings, 'items': results}


class RowCache:
    """The fields reviews, the 심의서(최종), the 기준서 and the title tags need, for every row of one job. results.json is
    large (scores, evidence, neighbours), so it is read once per job and only these are kept (the latest job asked for)."""
    FIELDS = ('i', 'serial', 'folder_title', 'doc_no', 'title', 'department', 'date', 'electronic_status', 'action', 'type_p')

    def __init__(self):
        self.key, self.rows = None, None

    def get(self, job_id):
        path = jobs.dir(job_id) / 'results.json'
        key = (job_id, path.stat().st_mtime)
        if key != self.key:
            self.rows = [dict({k: r.get(k, '') for k in self.FIELDS},
                              evidence={k: r['evidence'][k] for k in ('shown_codes', 'shown_items')})
                         for r in json.loads(path.read_text())['rows']['items']]
            self.key = key
        return self.rows


job_rows = RowCache()


# ---------- info, upload, jobs ----------
@router.get('/info')
def info():
    eng = state['engine']
    st = eng.status() if eng else {}
    cur = criteria.for_year(this_year())
    return {'ready': bool(eng and eng.ready), 'problem': engine_problem(), 'stage': state['stage'], 'device': st.get('device'),
            'threshold': st.get('threshold'), 'default_year': this_year(), 'form_rules': FORM_RULES, 'original_sheet': ORIGINAL_SHEET,
            'cases': cases.summary()['years'], 'criteria_title': cur['document']['title'], 'criteria_current': version_brief(cur),
            'model_version': 'v8 오류 위험 판별 + 부서 보정 · 근거 v11.2'}


def _parse(reader, data, filename):
    try:
        return reader(data, suffix_of(filename), filename)
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.post('/inspect')
async def inspect(file: UploadFile = File(...)):
    data = await read_limited(file, MAX_UPLOAD)
    rows, info = await run_in_threadpool(_parse, read_original, data, file.filename)
    return {'source': file.filename, 'n': info['n'], 'sheets': info['sheets'], 'n_errors': info['n_errors'], 'errors': info['errors'],
            'error_kinds': info['error_kinds'], 'warnings': info['warnings'], 'production_year': info['production_year'],
            'production_years': info['production_years']}


@router.get('/template')
def template():
    """빈 원본 목록 양식: the system export's sheet name, title row and 11 headers, and a '작성 방법' sheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = ORIGINAL_SHEET
    ws.append([ORIGINAL_SHEET])
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(ORIGINAL_NAMES))
    ws.append(ORIGINAL_NAMES)
    required = {r[0] for r in FORM_RULES if r[1] == '필수'}
    for c in ws[2]:  # 필수 칸 머리글은 빨간 글씨 (이름은 바꾸지 않음: 머리글 이름으로 칸을 찾음)
        c.font = Font(bold=True, color='C00000' if c.value in required else None)
        c.fill = PatternFill('solid', fgColor='DDE6F1')
    for col, w in zip('ABCDEFGHIJK', [6, 32, 24, 24, 50, 22, 12, 14, 9, 9, 11]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = 'A3'
    guide = wb.create_sheet('작성 방법')
    guide.append(['머리글', '필수', '예시', '쓰는 곳', '판정에서 빼는 행'])
    for r in FORM_RULES:
        guide.append(r)
        if r[1] == '필수':
            guide.cell(guide.max_row, 2).font = Font(bold=True, color='C00000')
    for c in guide[1]:
        c.font = Font(bold=True)
    guide.append([])
    guide.append(['기록물관리시스템의 조건별검색(기록물건)에서 내려받은 목록을 그대로 올리면 됩니다. 머리글 11칸은 모두 있어야 합니다.'])
    guide.append(['필수 칸(빨간 머리글)이 비어 있는 행, 공개여부가 비공개가 아닌 행은 판정과 심의서에서 뺍니다.'])
    guide.append(['예전 엑셀(.xls)도 그대로 올릴 수 있습니다. 이 양식에 옮겨 적을 때는 머리글 이름을 바꾸지 마세요.'])
    for col, w in zip('ABCDE', [12, 7, 32, 46, 34]):
        guide.column_dimensions[col].width = w
    buf = io.BytesIO()
    wb.save(buf)
    return attachment(buf.getvalue(), '원본 목록 양식(조건별검색 기록물건).xlsx')


@router.post('/jobs')
async def create_job(file: UploadFile = File(...), year: int = Form(...), version: str = Form('')):
    if not 2000 <= year <= 2100:
        raise HTTPException(422, '평가연도는 2000~2100 사이로 넣어 주세요.')
    problem = engine_problem()
    if problem:
        raise HTTPException(503, problem)
    try:
        doc = criteria.get(version) if version else criteria.for_year(year)
    except KeyError:
        raise HTTPException(404, '세부기준 판을 찾을 수 없습니다.')
    data = await read_limited(file, MAX_UPLOAD)
    rows, info = await run_in_threadpool(_parse, read_original, data, file.filename)
    if not rows:
        raise HTTPException(422, '판정할 기록이 없습니다. 모든 행이 재분류 대상에서 빠졌습니다.')
    return jobs.create({'task': 'disclosure', 'filename': file.filename, 'year': year, 'criteria_version': version_brief(doc),
                        'criteria_chosen': bool(version), 'criteria_notes': mapping_notes(doc), 'total': len(rows),
                        'production_year': info['production_year']},
                       data, suffix_of(file.filename))


@router.get('/jobs')
def list_jobs():
    return jobs.all()


@router.get('/jobs/{job_id}')
def get_job(job_id: str):
    return jobs.with_queue(job_id)


class JobName(BaseModel):
    name: str = Field(min_length=1, max_length=100)


@router.patch('/jobs/{job_id}')
def rename_job(job_id: str, body: JobName):
    return jobs.rename(job_id, body.name)


@router.delete('/jobs/{job_id}')
def delete_job(job_id: str):
    return jobs.delete(job_id)


@router.get('/jobs/{job_id}/results')
def get_results(job_id: str):
    jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    return FileResponse(jobs.dir(job_id) / 'results.json', media_type='application/json')


# ---------- 제목 단어 태그 (app/tags.py) ----------
# 건 제목 are documents ("… 제출", "… 요청 회신"): the administrative actions, connectors, halves of the year and the
# university's own name are the commonest words of the 2016 원본 목록 but say nothing about what a record is.
TAG_STOP = frozenset('제출 요청 결과 회신 신청 보고 알림 의뢰 따른 현황 자료 변경 송부 위한 처리 지원 추가 통보 협조 안내 실시 '
                     '계획 대한 조회 승인 개최 수정 시행 검토 접수 발송 통지 문의 전북대학교 상반기 하반기 전기 후기'.split())
TAGS_KEY = f'{TAGS_VERSION}-disclosure-1'


@router.get('/jobs/{job_id}/tags')
def job_tags(job_id: str):
    jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    path = jobs.dir(job_id) / 'tags.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get('version') == TAGS_KEY:
            return saved['tags']
    eng = state['engine']
    if eng is None or not eng.ready:
        raise HTTPException(503, engine_problem() or '모델이 준비되지 않았습니다.')
    tags = build_tags([r['title'] for r in job_rows.get(job_id)], eng.models.encode_words, TAG_STOP)
    write_json(path, {'version': TAGS_KEY, 'tags': tags})
    return tags


# ---------- reviews (same flow as records: 확정 / 변경 / 확인 취소) ----------
class Review(BaseModel):
    action: str = Field(pattern='^(confirm|change|clear)$')
    decision: str = ''
    codes: list[int] = []
    limit: str = Field('', max_length=1000)   # 공개제한 부분
    memo: str = Field('', max_length=2000)
    reviewer: str = Field('', max_length=50)


@router.get('/jobs/{job_id}/reviews')
def get_reviews(job_id: str):
    return jobs.reviews(job_id)


class BatchReview(Review):
    rows: list[int] = Field(min_length=1, max_length=30000)


def make_entry(review: Review, row: dict, batch=None):
    """The saved review for one row (None for 확인 취소). row: a job_rows item (AI action and 근거 후보 호)."""
    if review.action == 'clear':
        return None
    if review.action == 'confirm':
        if row['action'] != 2:
            raise HTTPException(422, 'AI가 검토 필요로 둔 기록은 확정할 AI 결정이 없습니다. "다른 결정으로"에서 공개구분을 정해 주세요.')
        if not row['evidence']['shown_codes']:
            raise HTTPException(422, 'AI가 비공개 사유(호)를 찾지 못한 기록입니다. "다른 결정으로"에서 사유(호)를 골라 주세요.')
        entry = {'status': 'confirmed', 'decision': '비공개', 'codes': row['evidence']['shown_codes'], 'limit': ''}
    else:
        if review.decision not in FINAL:
            raise HTTPException(422, '공개구분은 비공개·부분공개·공개 중 하나여야 합니다.')
        codes = sorted({c for c in review.codes if 1 <= c <= 30})
        if review.decision != '공개' and not codes:
            raise HTTPException(422, '비공개·부분공개는 비공개 사유(호)를 하나 이상 골라야 합니다.')
        if review.decision == '부분공개' and not review.limit.strip():
            raise HTTPException(422, '부분공개는 공개제한 부분을 적어야 합니다.')
        entry = {'status': 'changed', 'decision': review.decision, 'codes': codes if review.decision != '공개' else [],
                 'limit': review.limit.strip() if review.decision == '부분공개' else ''}
    entry.update(memo=review.memo.strip(), reviewer=review.reviewer.strip(), time=now_text())
    if batch:
        entry['batch'] = batch  # set by 일괄 확정·변경 (undo, and "(일괄)" in the AI 상세 분석)
    return entry


@router.put('/jobs/{job_id}/reviews/{idx}')
def put_review(job_id: str, idx: int, review: Review):
    jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    rows = job_rows.get(job_id)
    if not 0 <= idx < len(rows):
        raise HTTPException(404, '행을 찾을 수 없습니다.')
    entry = make_entry(review, rows[idx])
    with jobs.review_lock:
        reviews = jobs.reviews(job_id)
        if entry is None:
            reviews.pop(str(idx), None)
        else:
            reviews[str(idx)] = entry
        jobs.save_reviews(job_id, reviews)
    return entry


@router.post('/jobs/{job_id}/reviews/batch')
def batch_review(job_id: str, body: BatchReview):
    """One 확정 / 변경 / 확인 취소 for many rows at once, undoable as a whole. A 확정 needs every row to be
    AI 비공개 추천 with a 근거 후보 호 (the whole batch is refused otherwise)."""
    jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    rows = job_rows.get(job_id)
    idx = sorted(set(body.rows))
    if any(not 0 <= i < len(rows) for i in idx):
        raise HTTPException(422, '없는 행이 들어 있습니다. 화면을 새로 고친 뒤 다시 선택해 주세요.')
    if body.action == 'confirm':
        bad = sum(rows[i]['action'] != 2 or not rows[i]['evidence']['shown_codes'] for i in idx)
        if bad:
            raise HTTPException(422, f'고른 {len(idx):,}건 중 {bad:,}건은 AI 비공개 추천이 아니거나 비공개 사유(호) 후보가 없어 '
                                     '확정할 수 없습니다. 그 기록을 빼거나 "다른 결정으로" 한꺼번에 정해 주세요.')
    if body.action != 'clear':
        make_entry(body, rows[idx[0]])  # checks the decision once before anything is saved
    keys = [str(i) for i in idx]
    entry, reviews = jobs.apply_batch(job_id, keys, lambda k, bid: make_entry(body, rows[int(k)], bid), body.action,
                                      body.reviewer.strip(), body.decision if body.action == 'change' else None)
    return {'batch': jobs.batch_view(entry), 'reviews': {k: reviews.get(k) for k in keys}}


@router.get('/jobs/{job_id}/batches')
def list_batches(job_id: str):
    return [jobs.batch_view(e) for e in jobs.batches(job_id)]


@router.post('/jobs/{job_id}/batches/{bid}/undo')
def undo_batch(job_id: str, bid: str):
    entry, reviews = jobs.undo_batch(job_id, bid)
    return {'batch': jobs.batch_view(entry), 'reviews': {k: reviews.get(k) for k in entry['previous']}}


# ---------- 유형 확정 (건 단위; 화면은 유형 → 기록물철 → 건으로 묶어 보여 줌) ----------
# types.json = {'rows': {'<i>': 유형} (사람이 자동 제안과 다르게 옮긴 건), 'frozen': {'<i>': 유형} | None (확정 때 모든 건),
#               'confirmed': {'by', 'time'} | None, 'updated': ...}
# 확정한 작업은 frozen 그대로(유형표를 바꿔도 안 움직임). 확정 전·다시 연 작업은 사람이 옮긴 건만 고정하고 나머지는 지금
# 유형표의 자동 제안을 따르며, 옮긴 유형 이름도 유형표의 '과거 유형 이름'으로 새 이름을 따라간다.
def _types_saved(job_id):
    p = jobs.dir(job_id) / 'types.json'
    saved = json.loads(p.read_text()) if p.exists() else {}
    return {'rows': {}, 'frozen': None, 'confirmed': None, 'updated': None, **saved}


def _job_types(job_id):
    """(row 마다 유형, 자동 제안, 확인 필요, 저장 내용, 유형 순서)."""
    rows, settings = job_rows.get(job_id), record_types.get()['types']
    saved = _types_saved(job_id)
    auto, check = standard.auto_types(rows, settings)
    if saved['confirmed'] and saved['frozen']:
        eff = [saved['frozen'].get(str(k), a) for k, a in enumerate(auto)]
    else:
        follow = typelearn.label_map(settings, standard.OTHER)
        eff = [follow.get(saved['rows'][str(k)], saved['rows'][str(k)]) if str(k) in saved['rows'] else a for k, a in enumerate(auto)]
    return eff, auto, check, saved, standard.type_order(settings, set(eff))


@router.get('/jobs/{job_id}/types')
def get_types(job_id: str):
    """names: 유형 순서. type/auto: 행마다 유형 번호(지금 / 자동 제안). 유형은 기록 내용으로만 정하도록 공개구분 정보
    (AI 판단·확인한 공개구분·과거 재분류)는 싣지 않는다."""
    jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    eff, auto, check, saved, names = _job_types(job_id)
    at = {n: k for k, n in enumerate(names)}
    return {'names': names, 'type': [at[t] for t in eff], 'auto': [at[t] for t in auto],
            'check': [None if c is None else int(c) for c in check], 'learned': any(c is not None for c in check),
            'confirmed': saved.get('confirmed'), 'updated': saved.get('updated'),
            'changed': sum(t != a for t, a in zip(eff, auto))}


class TypeMove(BaseModel):
    rows: list[int] = Field(min_length=1, max_length=30000)
    type: str = Field(min_length=1, max_length=60)


@router.put('/jobs/{job_id}/types')
def put_types(job_id: str, body: TypeMove):
    """고른 행을 한 유형으로 옮긴다. 자동 제안과 같아지는 행은 저장에서 빠진다."""
    jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    with jobs.review_lock:
        eff, auto, _, saved, names = _job_types(job_id)
        if saved.get('confirmed'):
            raise HTTPException(409, '유형을 확정한 작업입니다. "다시 열기"를 누른 뒤에 고쳐 주세요.')
        if body.type not in names:
            raise HTTPException(422, f"'{body.type}'은(는) 없는 유형입니다. 유형 나누기 설정에서 먼저 만들어 주세요.")
        idx = sorted(set(body.rows))
        if any(not 0 <= i < len(auto) for i in idx):
            raise HTTPException(422, '없는 행이 들어 있습니다. 화면을 새로 고친 뒤 다시 골라 주세요.')
        for i in idx:
            if auto[i] == body.type:
                saved['rows'].pop(str(i), None)
            else:
                saved['rows'][str(i)] = body.type
            eff[i] = body.type
        saved['updated'] = now_text()
        write_json(jobs.dir(job_id) / 'types.json', saved)
    return {'n': len(idx), 'updated': saved['updated'], 'changed': sum(t != a for t, a in zip(eff, auto))}


class TypeConfirm(BaseModel):
    reviewer: str = Field('', max_length=50)


@router.post('/jobs/{job_id}/types/confirm')
def confirm_types(job_id: str, body: TypeConfirm):
    """지금 유형을 모든 행에 적어 확정한다 (뒤에 유형 나누기 설정을 바꿔도 이 작업은 그대로)."""
    jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    with jobs.review_lock:
        eff, _, _, saved, _ = _job_types(job_id)
        saved['frozen'] = {str(k): t for k, t in enumerate(eff)}
        saved['confirmed'] = {'by': body.reviewer.strip() or None, 'time': now_text()}
        saved['updated'] = saved['confirmed']['time']
        write_json(jobs.dir(job_id) / 'types.json', saved)
    jobs.update(job_id, types_confirmed=saved['confirmed'])
    return {'confirmed': saved['confirmed']}


@router.delete('/jobs/{job_id}/types/confirm')
def reopen_types(job_id: str):
    jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    with jobs.review_lock:
        saved = _types_saved(job_id)
        saved['confirmed'] = saved['frozen'] = None  # 사람이 옮긴 건(rows)만 남고 나머지는 다시 자동 제안을 따른다
        saved['updated'] = now_text()
        write_json(jobs.dir(job_id) / 'types.json', saved)
    jobs.update(job_id, types_confirmed=None)
    return {'confirmed': None}


# ---------- 공개재분류 기준서 (유형별 초안 + 사람이 고친 칸) ----------
def _standard(job_id):
    meta = jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    with jobs.review_lock:
        reviews = jobs.reviews(job_id)
    p = jobs.dir(job_id) / 'standard.json'
    saved = json.loads(p.read_text()) if p.exists() else {}
    doc = criteria.get(meta['criteria_version']['id'])
    std = standard.make(meta, job_rows.get(job_id), reviews, doc, record_types.get()['types'],
                        cases.folder_decisions(meta['year']), saved, assign=_job_types(job_id)[0])
    return meta, doc, std


@router.get('/jobs/{job_id}/standard')
def get_standard(job_id: str):
    return _standard(job_id)[2]


class StandardEdit(BaseModel):
    title: str = Field('', max_length=200)
    sections: dict[str, dict[str, str]] = {}


@router.put('/jobs/{job_id}/standard')
def put_standard(job_id: str, body: StandardEdit):
    folder = jobs.dir(job_id)
    secs = {}
    for name, fields in list(body.sections.items())[:60]:
        f = {k: v[:20000] for k, v in fields.items() if k in standard.FIELDS}
        if f:
            secs[name[:60]] = f
    data = {'title': body.title.strip(), 'sections': secs, 'updated': now_text()}
    write_json(folder / 'standard.json', data)
    return {'updated': data['updated']}


@router.get('/record-types')
def get_record_types():
    """유형 나누기 설정 + 사례 저장소에 있는 과거 유형 이름과 건수 (각 유형의 '과거 이름'에 연결할 수 있는 것)."""
    return dict(record_types.get(), past_labels=cases.type_counts(), other=standard.OTHER)


class RecordType(BaseModel):
    name: str = Field(max_length=30)
    keywords: list[str] = Field(default_factory=list, max_length=400)
    past: list[str] = Field(default_factory=list, max_length=30, alias='from')


class RecordTypes(BaseModel):
    types: list[RecordType] = Field(max_length=30)


@router.put('/record-types')
def put_record_types(body: RecordTypes):
    try:
        return record_types.save([t.model_dump(by_alias=True) for t in body.types])
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.delete('/record-types')
def reset_record_types():
    return record_types.reset()


# ---------- 공개재분류 심의서(최종) (부서 시트 묶기 표로 시트를 나눔) ----------
@router.get('/jobs/{job_id}/review-plan')
def review_plan(job_id: str):
    """What the 심의서(최종) download will hold: sheets, records not yet reviewed, departments not in the 시트 묶기 표."""
    meta = jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    rows = job_rows.get(job_id)
    with jobs.review_lock:
        reviews = jobs.reviews(job_id)
    groups, unlisted = review.plan(rows, review_sheets.get()['sheets'])
    done = sum(1 for r in rows if (reviews.get(str(r['i'])) or {}).get('decision') in review.DECISION_CODE)
    return {'file_name': review.file_name(meta['year']), 'n': len(rows), 'unreviewed': len(rows) - done,
            'sheets': [{'name': n, 'n': len(part)} for n, part in groups], 'unlisted': unlisted}


@router.get('/review-sheets')
def get_review_sheets():
    return review_sheets.get()


class ReviewSheet(BaseModel):
    name: str = Field(max_length=31)
    departments: list[str] = Field(default_factory=list, max_length=300)


class ReviewSheets(BaseModel):
    sheets: list[ReviewSheet] = Field(max_length=200)


@router.put('/review-sheets')
def put_review_sheets(body: ReviewSheets):
    try:
        return review_sheets.save([s.model_dump() for s in body.sheets])
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.delete('/review-sheets')
def reset_review_sheets():
    return review_sheets.reset()


@router.get('/jobs/{job_id}/download')
def download(job_id: str, format: str = 'review'):
    """format=review: 공개재분류 심의서(최종) (.xlsx). standard: 공개재분류 기준서 (한글 .hwpx). detail: AI 상세 분석 (.xlsx)."""
    if format not in ('review', 'standard', 'detail'):
        raise HTTPException(422, '알 수 없는 다운로드 형식입니다.')
    meta = jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    stem = meta.get('name') or Path(meta['filename']).stem
    if format == 'review':
        with jobs.review_lock:
            reviews = jobs.reviews(job_id)
        body, _ = review.write(job_rows.get(job_id), reviews, review_sheets.get()['sheets'])
        jobs.mark_download(job_id, reviews)
        return attachment(body, review.file_name(meta['year']))
    if format == 'standard':
        _, doc, std = _standard(job_id)
        try:
            return attachment(standard.write(std, doc), f'{stem}_공개재분류_기준서.hwpx', HWPX)
        except ValueError as e:
            raise HTTPException(500, str(e))
    with jobs.review_lock:
        reviews = jobs.reviews(job_id)
    data = json.loads((jobs.dir(job_id) / 'results.json').read_text())
    return attachment(write_detail(meta, data, reviews, _job_types(job_id)[0]), f'{stem}_AI상세.xlsx')


# ---------- 연습용 샘플 (samples.py: made here from the 과거 기록 저장소 when missing; var/disclosure/samples, not git) ----------
@router.get('/samples')
def samples_info():
    about = samples.ensure(DVAR / 'samples', cases)
    return {'files': [n for n in samples.FILES if (DVAR / 'samples' / n).exists()], 'about': about}


@router.get('/samples/{name}')
def sample_file(name: str):
    about = samples.ensure(DVAR / 'samples', cases)
    if name not in samples.FILES or not (DVAR / 'samples' / name).exists():
        raise HTTPException(404, '연습용 샘플을 만들 과거 기록이 없습니다. 과거 기록 저장소에 최종 심의서를 먼저 등록해 주세요.')
    return FileResponse(DVAR / 'samples' / name, filename=samples.download_names(about)[name], media_type=XLSX)


# ---------- 과거 기록 저장소 ----------
@router.get('/cases')
def case_summary():
    """Years and sources; each source says where it came from (a job's 심의 결과 올리기, the research import, or this
    tab). Registering a year again replaces the same records (DisclosureCaseStore.replace_same), so they are not doubled."""
    by_job, out = jobs.result_jobs(), cases.summary()
    out['sources'] = [dict(x, job=by_job.get((x['source'], x['year']))) for x in out['sources']]
    return out


def _case_rows(rows, year, source):
    out, blank, unknown = [], 0, Counter()
    for r in rows:
        sp = r.get('opinions', {}).get('specialist') or {}
        decision = parse_decision(sp.get('decision'))
        if decision is None:
            if (sp.get('decision') or '').strip():
                unknown[sp['decision']] += 1
            else:
                blank += 1
            continue
        m = model_metadata(r['metadata'])
        key = f"{year}|{r['doc_no']}" if r['doc_no'] else f"{year}|{r['sheet']}|{r['row']}"
        out.append({'key': key, 'year': year, 'doc_no': r['doc_no'], **m, 'production_date': r['production_date'],
                    'decision': decision, 'codes': ','.join(map(str, parse_codes(sp.get('codes')))) if decision != '공개' else '',
                    'limit_text': sp.get('limit', ''), 'opinion': sp.get('opinion', ''), 'source': source,
                    'sheet': r['sheet'], 'row': r['row']})
    return out, blank, unknown


def opinion_report(rows, info, year, source):
    """(records, report) of a finished 의견서·심의서 for 재분류 연도 `year` (the 전문요원 공개여부 of each record).
    Used by the store's upload and by a job's 심의 결과 올리기."""
    if not any('specialist' in lay['groups'] for lay in info['layout'].values()):
        raise HTTPException(422, "'전문요원의견' 칸(공개여부·비공개호수)이 있는 최종 의견서·심의서를 올려 주세요. 대상목록에는 판정 결과가 없습니다.")
    found, blank, unknown = _case_rows(rows, year, source)
    return found, {'year': year, 'title_year': info['title_year'], 'n': len(rows), 'found': len(found), 'blank': blank,
                   'unknown': unknown.most_common(20), 'labels': dict(Counter(r['decision'] for r in found)),
                   'existing': len(cases.keys_in(r['key'] for r in found)), 'same': cases.count_same(year, found),
                   'other_sources': [s for s in cases.sources_of_year(year) if s != source],
                   'n_errors': info['n_errors'], 'errors': info['errors']}


async def register_opinions(found, report, force):
    """Write the records (after the dry run was shown). A year other than the file's own title needs force."""
    if report['title_year'] and report['title_year'] != report['year'] and not force:
        raise HTTPException(422, f"파일 제목은 {report['title_year']}년인데 심의 연도는 {report['year']}년입니다. 확인 후 다시 등록해 주세요.")
    eng = state['engine']
    if eng is None:
        raise HTTPException(503, engine_problem() or '모델이 준비되지 않았습니다.')
    vecs = await run_in_threadpool(eng.models.embed, [{k: r[k] for k in ('folder_title', 'title', 'department', 'electronic_status')} for r in found])
    report['replaced'] = cases.replace_same(report['year'], found)  # the same records stored before: this file wins
    report['written'] = cases.upsert(found, vecs)
    return report


@router.post('/cases/import')
async def import_cases(file: UploadFile = File(...), year: int = Form(...), dry_run: bool = Form(False), force: bool = Form(False)):
    if not 2000 <= year <= this_year():
        raise HTTPException(422, f'심의 연도는 2000~{this_year()} 사이로 넣어 주세요.')
    data = await read_limited(file, MAX_UPLOAD)
    rows, info = await run_in_threadpool(_parse, read_opinion_file, data, file.filename)
    found, report = opinion_report(rows, info, year, Path(file.filename).name)  # a source is the file name
    return report if dry_run else await register_opinions(found, report, force)


# ---------- the steps after 판정: 확인 → 심의서(최종) → 심의 결과 (common.JobStore keeps download and result) ----------
@router.get('/jobs/{job_id}/stage')
def job_stage(job_id: str):
    jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    return dict(jobs.stage(job_id), types=_types_saved(job_id).get('confirmed'))


def compare_opinions(job_id, found):
    """Match the uploaded final 공개구분 to this job's rows by 문서번호 and compare them with the AI 판단 and the
    person's 확정·변경. -> (summary, {row: 최종 공개구분})."""
    rows = job_rows.get(job_id)
    at = {r['doc_no']: r['i'] for r in rows if r['doc_no']}
    with jobs.review_lock:
        reviews = jobs.reviews(job_id)
    finals, c = {}, Counter()
    for rec in found:
        i = at.get(rec['doc_no'])
        if i is None:
            c['file_only'] += 1
            continue
        final, r, rv = rec['decision'], rows[i], reviews.get(str(i))
        finals[str(i)] = final
        if r['action'] == 2:
            c['np_kept' if final == '비공개' else 'np_open'] += 1  # np_open: AI 비공개 추천, but opened
        else:
            c['rv_kept' if final == '비공개' else 'rv_open'] += 1
        person = rv.get('decision') if rv else None
        c['person_open' if person is None else 'person_same' if person == final else 'person_diff'] += 1
    summary = {'matched': len(finals), 'job_only': len(rows) - len(finals), 'labels': dict(Counter(finals.values())),
               **{k: c[k] for k in ('file_only', 'np_kept', 'np_open', 'rv_kept', 'rv_open', 'person_same', 'person_diff', 'person_open')}}
    return summary, finals


@router.post('/jobs/{job_id}/result')
async def job_result(job_id: str, file: UploadFile = File(...), dry_run: bool = Form(False), force: bool = Form(False)):
    """심의 결과 올리기 from the job: the final 심의서 of this list, registered to the 과거 기록 저장소 as the job's year (as
    the store tab does) and compared with this job's AI 판단 and 확정·변경."""
    meta = jobs.done_meta(job_id, '아직 판정이 끝나지 않았습니다.')
    year = meta['year']
    if year > this_year():
        raise HTTPException(422, f'평가연도 {year}년은 아직 오지 않아 심의 결과를 올릴 수 없습니다.')
    data = await read_limited(file, MAX_UPLOAD)
    rows, info = await run_in_threadpool(_parse, read_opinion_file, data, file.filename)
    found, report = opinion_report(rows, info, year, Path(file.filename).name)  # a source is the file name
    summary, finals = await run_in_threadpool(compare_opinions, job_id, found)
    if not summary['matched']:
        raise HTTPException(422, '이 작업의 목록과 같은 기록(문서번호)을 하나도 찾지 못했습니다. 이 작업에 올린 목록의 최종 심의서인지 확인해 주세요.')
    report['compare'] = summary
    if dry_run:
        return report
    await register_opinions(found, report, force)
    # the job's 확정한 유형 go with its records: next years' 유형 자동 제안 learn from them (typelearn.py)
    saved = _types_saved(job_id)
    if saved['confirmed'] and saved['frozen']:
        at = {r['doc_no']: str(r['i']) for r in job_rows.get(job_id) if r['doc_no']}
        report['types_written'] = cases.set_types({rec['key']: saved['frozen'][at[rec['doc_no']]] for rec in found
                                                   if rec.get('doc_no') in at and at[rec['doc_no']] in saved['frozen']})
    jobs.save_result(job_id, {'file': Path(file.filename).name, 'source': Path(file.filename).name, 'written': report['written'],
                              'replaced': report['replaced'], **summary}, finals)
    return report


@router.get('/jobs/{job_id}/result')
def job_result_view(job_id: str):
    return jobs.result(job_id)


@router.delete('/cases')
def delete_cases(source: str, year: int | None = None):
    return {'deleted': cases.remove_source(source, year)}


# ---------- 세부기준 판 ----------
@router.get('/criteria')
def criteria_versions():
    return {'versions': criteria.versions(), 'current': criteria.for_year(this_year())['version']['id']}


@router.get('/criteria/{vid}')
def criteria_version(vid: str):
    try:
        return criteria.get(vid)
    except KeyError:
        raise HTTPException(404, '세부기준 판을 찾을 수 없습니다.')


class CriteriaDraft(BaseModel):
    base: str
    title: str = Field(max_length=200)
    effective_date: str
    author: str = Field(default='', max_length=50)
    note: str = Field(default='', max_length=2000)
    law: str = Field(default='', max_length=200)
    clauses: list[dict] = Field(max_length=60)
    items: list[dict] = Field(max_length=500)


def _build(base, draft, title, effective_date, author, note, dry_run):
    try:
        doc, changes = criteria.build(base, draft, title, effective_date, author, note)
    except KeyError:
        raise HTTPException(404, '바탕이 된 세부기준 판을 찾을 수 없습니다.')
    except ValueError as e:
        raise HTTPException(422, str(e))
    except (TypeError, AttributeError):
        raise HTTPException(422, '세부기준 내용의 형식이 올바르지 않습니다.')
    if not any(changes.values()):
        raise HTTPException(422, '바탕 판과 바뀐 내용이 없습니다.')
    if dry_run:
        return {'changes': changes, 'base': base}
    return {'version': criteria.save(doc), 'changes': changes, 'base': base}


@router.post('/criteria')
def save_criteria(draft: CriteriaDraft, dry_run: bool = False):
    body = {'document': {'law': draft.law}, 'clauses': draft.clauses, 'items': draft.items}
    return _build(draft.base, body, draft.title, draft.effective_date, draft.author, draft.note, dry_run)


@router.post('/criteria/import')
async def import_criteria(file: UploadFile = File(...), effective_date: str = Form(...), author: str = Form(''),
                          note: str = Form(''), dry_run: bool = Form(False)):
    data = await read_limited(file, MAX_UPLOAD)
    base = criteria.versions()[-1]['id']
    try:
        doc = json.loads(data.decode('utf-8-sig'))
        body = {'document': doc.get('document') or {}, 'clauses': doc['clauses'], 'items': doc['items']}
        title = (doc.get('document') or {}).get('title') or criteria.get(base)['document']['title']
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise HTTPException(422, 'JSON 파일을 읽지 못했습니다.')
    except (KeyError, TypeError, AttributeError):
        raise HTTPException(422, '세부기준 JSON 형식이 아닙니다. clauses·items 목록이 필요합니다.')
    return _build(base, body, title, effective_date, author, note, dry_run)


@router.get('/criteria/{vid}/download')
def download_criteria(vid: str):
    doc = criteria_version(vid)
    out = {k: doc[k] for k in ('document', 'clauses', 'items')}
    return attachment(json.dumps(out, ensure_ascii=False, indent=1).encode(), f'세부기준_{vid}.json', 'application/json')


@router.delete('/criteria/{vid}')
def delete_criteria(vid: str):
    try:
        criteria.delete(vid)
    except KeyError:
        raise HTTPException(404, '세부기준 판을 찾을 수 없습니다.')
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {'deleted': vid}
