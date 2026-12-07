"""Login for the whole service (기록물 평가와 공개 재분류 모두).

Every page and API needs a signed session cookie from the login page; /healthz (no data), /login and /robots.txt
stay open. After login the user goes back to the page they asked for.

The password itself is never kept. var/password holds only its scrypt hash (random salt, 2^17 work, 128 MB per try),
so a copy of the server's files does not reveal it and guessing it from the copy is slow. ./run.sh password sets
it; it works at once and logs everyone out. A plain-text var/password left by an older version becomes a hash at
the next start.
Sessions are an expiry time signed with HMAC-SHA256; the key mixes var/session.key with the password hash, so a new
password or ./run.sh logout-all (a new session.key) ends every session.
Guessing on the web: 5 wrong passwords from one address lock that address for 10 minutes, 20 wrong passwords from
any addresses within an hour lock every login for an hour, and each try waits about a second. ./run.sh unlock lifts
both (it leaves var/unlock for the next login attempt). Every failure goes to the log with its address only.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import html
import os
import secrets
import threading
import time
from urllib.parse import quote

from fastapi import APIRouter, Form, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse

from .common import ROOT, VAR

PASSWORD_FILE = VAR / 'password'
SESSION_KEY_FILE = VAR / 'session.key'
UNLOCK_FILE = VAR / 'unlock'
SESSION_HOURS = float(os.environ.get('APP_SESSION_HOURS', '12'))
COOKIE = 'records_session'
OPEN_PATHS = {'/healthz', '/login', '/robots.txt'}
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_MAXMEM = 2 ** 17, 8, 1, 256 * 2 ** 20
MIN_LENGTH = 12        # for a new password (scripts/set_password.py); an older 8~11 character one still works
OLD_MIN_LENGTH = 8
MAX_LENGTH = 256       # longer input is refused without hashing
PER_ADDRESS, ADDRESS_SECONDS = 5, 600
EVERYONE, EVERYONE_SECONDS = 20, 3600
# The pages load nothing from other sites; a script injected through a record title could still not send data out.
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
       "font-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
SECURITY_HEADERS = {'X-Robots-Tag': 'noindex, nofollow', 'X-Frame-Options': 'DENY', 'X-Content-Type-Options': 'nosniff',
                    'Referrer-Policy': 'no-referrer', 'Content-Security-Policy': CSP,
                    'Permissions-Policy': 'camera=(), microphone=(), geolocation=(), payment=(), usb=()',
                    'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Resource-Policy': 'same-origin'}
failed_by_address: dict[str, list[float]] = {}
failed_all: list[float] = []
_hash_lock = threading.Lock()  # one scrypt at a time: many parallel tries cannot eat the memory
_login_lock = asyncio.Lock()
router = APIRouter()


# ---------- the stored hash ----------
def _b64(b):
    return base64.urlsafe_b64encode(b).decode().rstrip('=')


def _unb64(s):
    return base64.urlsafe_b64decode(s + '=' * (-len(s) % 4))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, maxmem=SCRYPT_MAXMEM, dklen=32)
    return f'scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}'


def verify_password(password: str, line: str) -> bool:
    try:
        kind, n, r, p, salt, digest = line.split('$')
        if kind != 'scrypt':
            return False
        want = _unb64(digest)
        with _hash_lock:
            got = hashlib.scrypt(password.encode(), salt=_unb64(salt), n=int(n), r=int(r), p=int(p),
                                 maxmem=SCRYPT_MAXMEM, dklen=len(want))
        return hmac.compare_digest(got, want)
    except ValueError:
        return False


def write_secret(path, text):
    """Owner-only file, replaced in one step so the running app never reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.unlink(missing_ok=True)
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def save_password(password: str):
    write_secret(PASSWORD_FILE, hash_password(password) + '\n')


def stored_hash():
    """The hash line of var/password, or None when no password is set."""
    try:
        line = PASSWORD_FILE.read_text().strip()
    except FileNotFoundError:
        return None
    return line if line.startswith('scrypt$') else None


def prepare_password():
    """At start-up: turn an old plain-text var/password into its hash; stop when there is no usable password."""
    try:
        line = PASSWORD_FILE.read_text().strip()
    except FileNotFoundError:
        line = ''
    if line and not line.startswith('scrypt$'):
        if len(line) < OLD_MIN_LENGTH:
            raise SystemExit(f'{PASSWORD_FILE} 의 비밀번호가 {OLD_MIN_LENGTH}자보다 짧습니다. ./run.sh password 로 다시 정해 주세요.')
        save_password(line)
        print(f'{PASSWORD_FILE} 의 비밀번호를 해시로 바꿔 저장했습니다(원문은 지움). 비밀번호는 그대로입니다.', flush=True)
        if len(line) < MIN_LENGTH:
            print(f'비밀번호가 {MIN_LENGTH}자보다 짧습니다. ./run.sh password 로 더 길게 바꾸기를 권합니다.', flush=True)
    elif not line:
        raise SystemExit('로그인 비밀번호가 없습니다. 서버에서 ./run.sh password 로 먼저 정해 주세요.')


# ---------- sessions ----------
def _session_key(line):
    try:
        with os.fdopen(os.open(SESSION_KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
            f.write(secrets.token_bytes(32))
    except FileExistsError:
        pass
    return hmac.new(SESSION_KEY_FILE.read_bytes(), line.encode(), hashlib.sha256).digest()


def _sign(expires, line):
    return hmac.new(_session_key(line), str(expires).encode(), hashlib.sha256).hexdigest()


def valid_session(token):
    expires, _, sig = (token or '').partition('.')
    if not expires.isdigit() or int(expires) <= time.time():
        return False
    line = stored_hash()
    return line is not None and hmac.compare_digest(sig, _sign(int(expires), line))


def safe_next(target):
    """Only paths on this site, so the login page cannot be used to send people elsewhere."""
    return target if target and target.startswith('/') and not target.startswith(('//', '/\\')) else '/'


async def login_required(request: Request, call_next):
    """HTTP middleware (added in main.py)."""
    path = request.url.path
    if path not in OPEN_PATHS and not valid_session(request.cookies.get(COOKIE)):
        if path.startswith('/api/'):
            response = JSONResponse({'detail': '로그인이 필요합니다. 페이지를 새로고침해 주세요.'}, status_code=401)
        else:
            response = RedirectResponse('/login' if path == '/' else f'/login?next={quote(path)}', status_code=303)
    else:
        response = await call_next(request)
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    if request.url.scheme == 'https':
        response.headers.setdefault('Strict-Transport-Security', 'max-age=31536000')
    # Behind a login nothing may be served from the browser cache, e.g. the page shown again after 로그아웃.
    response.headers['Cache-Control'] = 'no-store'
    return response


# ---------- login page ----------
def login_page(next_path, error='', status=200):
    page = (ROOT / 'app/login.html').read_text()
    page = page.replace('{{error}}', f'<div class="err">{html.escape(error)}</div>' if error else '')
    return HTMLResponse(page.replace('{{next}}', html.escape(safe_next(next_path))), status_code=status)


@router.get('/login')
def login_form(next: str = '/'):
    return login_page(next)


@router.post('/login')
async def login(request: Request, password: str = Form(''), next: str = Form('/')):
    client = request.client.host if request.client else '-'
    password = password.strip()
    # One login at a time from the lock check to the recorded failure, so a burst of parallel tries cannot all pass
    # the check before the first failures are counted.
    async with _login_lock:
        if UNLOCK_FILE.exists():
            failed_by_address.clear()
            failed_all.clear()
            UNLOCK_FILE.unlink(missing_ok=True)
        now = time.time()
        failed_all[:] = [t for t in failed_all if now - t < EVERYONE_SECONDS]
        recent = [t for t in failed_by_address.get(client, []) if now - t < ADDRESS_SECONDS]
        if len(failed_all) >= EVERYONE:
            return login_page(next, '틀린 비밀번호가 너무 많이 들어와 모든 로그인을 1시간 동안 막았습니다. '
                                    '관리자는 서버에서 ./run.sh unlock 으로 바로 풀 수 있습니다.', 429)
        if len(recent) >= PER_ADDRESS:
            wait = int(ADDRESS_SECONDS - (now - recent[0])) // 60 + 1
            return login_page(next, f'비밀번호를 {PER_ADDRESS}번 틀려 잠겼습니다. {wait}분 뒤에 다시 시도해 주세요.', 429)
        line = stored_hash()
        if line is None:
            return login_page(next, '서버에 비밀번호가 정해져 있지 않아 로그인을 막았습니다. 서버에서 ./run.sh password 로 정해 주세요.', 503)
        ok = 0 < len(password) <= MAX_LENGTH and await run_in_threadpool(verify_password, password, line)
        if not ok:
            failed_by_address[client] = recent + [now]
            failed_all.append(now)
            print(f'login failed from {client} ({len(recent) + 1}/{PER_ADDRESS} for this address, '
                  f'{len(failed_all)}/{EVERYONE} in the last hour)', flush=True)
    if not ok:
        await asyncio.sleep(1)  # slows guessing
        left = PER_ADDRESS - len(recent) - 1
        return login_page(next, '비밀번호가 맞지 않습니다.' + (f' ({left}번 더 틀리면 10분 동안 잠깁니다)' if left else ''), 401)
    failed_by_address.pop(client, None)
    expires = int(now + SESSION_HOURS * 3600)
    response = RedirectResponse(safe_next(next), status_code=303)
    # Secure only over https: a plain-http demo would otherwise never send the cookie back.
    response.set_cookie(COOKIE, f'{expires}.{_sign(expires, line)}', max_age=int(SESSION_HOURS * 3600), httponly=True,
                        samesite='lax', secure=request.url.scheme == 'https')
    return response


@router.post('/logout')
def logout():
    response = RedirectResponse('/login', status_code=303)
    response.delete_cookie(COOKIE)
    return response


@router.get('/robots.txt')
def robots():
    return PlainTextResponse('User-agent: *\nDisallow: /\n')
