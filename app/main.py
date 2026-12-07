"""AI와 규칙기반 기록물의 기록물 평가 자동화 구현 — 웹 서비스 (see README): one app, one login, two tasks.

- 기록물 평가 (/ , /api/...): app/records/ — kNN judgment of records whose retention period ended.
- 공개 재분류 (/disclosure/, /api/disclosure/...): app/disclosure/ — non-public records reclassification.
The page header has buttons to switch between the two.

Run:  ./run.sh start   (or: APP_DEVICE=cuda CUDA_VISIBLE_DEVICES=0 uv run python -m app.main --port 8790)
"""
from __future__ import annotations

import argparse
import os

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import auth
from .common import ROOT, VAR
from .disclosure import routes as disclosure
from .records import routes as records

app = FastAPI(title='AI와 규칙기반 기록물의 기록물 평가 자동화 구현', docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=2048)
app.middleware('http')(auth.login_required)


@app.get('/healthz')
def healthz():
    return {'ok': records.ready()}


@app.exception_handler(HTTPException)
async def http_error(_, exc: HTTPException):
    return JSONResponse({'detail': exc.detail}, status_code=exc.status_code, headers=exc.headers)


FIELD_NAMES = {'year': '평가연도', 'recent': '참고 사례 기간', 'file': '파일', 'effective_date': '시행일', 'name': '이름'}


@app.exception_handler(RequestValidationError)
async def validation_error(_, exc: RequestValidationError):
    fields = sorted({FIELD_NAMES.get(str(e['loc'][-1]), str(e['loc'][-1])) for e in exc.errors()})
    return JSONResponse({'detail': f"입력값을 확인해 주세요: {', '.join(fields)}"}, status_code=422)


app.include_router(auth.router)
app.include_router(records.router)
app.include_router(disclosure.router)
app.mount('/', StaticFiles(directory=ROOT / 'app/static', html=True), name='static')  # after the API routes


def startup(device):
    # On a shared server other accounts must not read uploads, results or past records: every file this app makes is
    # owner-only, and so is var/.
    os.umask(0o077)
    VAR.mkdir(parents=True, exist_ok=True)
    VAR.chmod(0o700)
    auth.prepare_password()
    records.start(device)
    disclosure.start(device)  # loads in the background; records appraisal does not wait for it


if __name__ == '__main__':
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    startup(os.environ.get('APP_DEVICE', 'cpu'))
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')
