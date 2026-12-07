"""Serve the app on this computer and publish it on your own domain through a Cloudflare Tunnel (HTTPS).

    uv run python scripts/demo.py [--port 8790] [--device cuda|cpu] [--url https://records.example.com]

Ctrl+C stops both. Works on Linux, macOS and Windows; needs `cloudflared` on PATH and a tunnel token (see README:
시연). The server listens on 127.0.0.1 only; Cloudflare holds the domain's certificate, so visitors get HTTPS
without any certificate here. The login password is the app's (var/password, asked on the first run; change it with
./run.sh password); the tunnel opens only once the server is seen to ask for it.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAR = ROOT / 'var'
TOKEN_HELP = """터널 토큰이 없습니다. 한 번만 준비하면 됩니다:
  1. Cloudflare 대시보드 → Zero Trust → Networks → Tunnels → Create a tunnel → Cloudflared → 이름 입력
  2. 설치 명령에 나오는 토큰(eyJ… 로 시작하는 긴 문자열)을 var/tunnel.token 파일에 저장
  3. Public Hostname 추가: 원하는 주소(예: records.<내 도메인>) → Service: HTTP, URL: 127.0.0.1:{port}
     ('localhost' 대신 127.0.0.1로 적으세요. localhost가 IPv6로 연결되면 접속이 안 됩니다)
또는 환경 변수 TUNNEL_TOKEN에 토큰을 넣어도 됩니다."""


def read_secret(env, path):
    if os.environ.get(env):
        return os.environ[env].strip()
    return path.read_text().strip() if path.exists() else ''


def wait_healthy(proc, port, log, seconds=300):
    for _ in range(seconds):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        if proc.poll() is not None:
            print('서버가 켜지다 멈췄습니다. 마지막 로그:\n' + '\n'.join(log.read_text(errors='replace').splitlines()[-8:]))
            return False
        time.sleep(1)
    print(f'서버가 {seconds}초 안에 준비되지 않았습니다. {log} 를 확인하세요.')
    return False


def asks_login(port):
    try:
        urllib.request.urlopen(f'http://127.0.0.1:{port}/api/info', timeout=5)
    except urllib.error.HTTPError as e:
        return e.code == 401
    except OSError:
        pass
    return False


def wait_tunnel(proc, log, seconds=60):
    for _ in range(seconds):
        if 'Registered tunnel connection' in log.read_text(errors='replace'):
            return True
        if proc.poll() is not None:
            break
        time.sleep(1)
    print('터널이 연결되지 않았습니다(토큰이 맞는지 확인하세요). 마지막 로그:\n'
          + '\n'.join(log.read_text(errors='replace').splitlines()[-8:]))
    return False


def stop(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--port', type=int, default=8790)
    ap.add_argument('--device', default=os.environ.get('APP_DEVICE', 'cuda'), help='cuda (없으면 자동으로 cpu) 또는 cpu')
    ap.add_argument('--url', default=os.environ.get('DEMO_URL'), help='터널에 연결한 내 도메인 주소(안내와 접속 확인용)')
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # progress shows at once even when output goes to a file
    VAR.mkdir(exist_ok=True)

    cloudflared = os.environ.get('CLOUDFLARED') or shutil.which('cloudflared')
    if not cloudflared:
        sys.exit('cloudflared가 없습니다. 설치: macOS `brew install cloudflared` / Windows `winget install Cloudflare.cloudflared` / '
                 'Linux https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/')
    token = read_secret('TUNNEL_TOKEN', VAR / 'tunnel.token')
    if not token:
        sys.exit(TOKEN_HELP.format(port=args.port))
    if not (ROOT / 'models/bge-m3').is_dir():
        sys.exit('models/bge-m3 가 없습니다. README의 설치 순서대로 내려받아 주세요.')

    os.umask(0o077)  # logs and var/ are for this account only
    VAR.chmod(0o700)
    if not (VAR / 'password').exists() and sys.stdin.isatty():
        print('웹에 들어갈 때 쓸 로그인 비밀번호를 정합니다.')
        if subprocess.run([sys.executable, ROOT / 'scripts/set_password.py']).returncode:
            return 1

    env = dict(os.environ, APP_DEVICE=args.device, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    server_log, tunnel_log = VAR / 'server.log', VAR / 'tunnel.log'
    server = tunnel = None
    try:
        print(f'서버 준비 중… (모델을 읽느라 1~2분 걸립니다, 로그: {server_log})')
        with open(server_log, 'a') as out:
            server = subprocess.Popen([sys.executable, '-m', 'app.main', '--host', '127.0.0.1', '--port', str(args.port)],
                                      cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        if not wait_healthy(server, args.port, server_log):
            return 1
        print(f'서버 준비 완료: http://127.0.0.1:{args.port}')
        if not asks_login(args.port):  # the tunnel makes the site reachable from anywhere
            print('서버가 로그인을 묻지 않아 터널을 열지 않습니다.')
            return 1
        pw_where = '정해 둔 것 (바꾸기: ./run.sh password)'

        tunnel_log.write_text('')
        tunnel_env = dict(os.environ, TUNNEL_TOKEN=token)  # not on the command line, where other users could see it
        with open(tunnel_log, 'a') as out:
            tunnel = subprocess.Popen([cloudflared, 'tunnel', '--no-autoupdate', 'run'], env=tunnel_env,
                                      stdout=out, stderr=subprocess.STDOUT)
        if not wait_tunnel(tunnel, tunnel_log):
            return 1
        where = args.url or 'Cloudflare에 설정한 내 도메인 주소'
        print(f'터널 연결 완료 → {where} (HTTPS, 로그인 비밀번호: {pw_where})')
        if args.url:
            try:
                with urllib.request.urlopen(args.url.rstrip('/') + '/healthz', timeout=15) as r:
                    print(f'외부 주소 접속 확인: {r.status}')
            except OSError as e:
                print(f'외부 주소로 아직 접속되지 않습니다({e}). DNS 반영에 몇 분 걸릴 수 있습니다.')
        print('끝내려면 Ctrl+C')
        while server.poll() is None and tunnel.poll() is None:
            time.sleep(1)
        print('서버 또는 터널이 멈췄습니다. 로그를 확인하세요:', server_log, tunnel_log)
        return 1
    except KeyboardInterrupt:
        print('\n끄는 중…')
        return 0
    finally:
        stop(tunnel)  # close the public door first
        stop(server)


if __name__ == '__main__':
    sys.exit(main())
