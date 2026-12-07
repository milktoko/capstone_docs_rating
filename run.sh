#!/usr/bin/env bash
# Start / stop the records-appraisal web service (install first: uv sync --extra cu130, or --extra cpu).
#   ./run.sh start                     # http://127.0.0.1:8790 on GPU 0
#   GPU=4 PORT=8790 ./run.sh start     # another GPU / port
#   APP_DEVICE=cpu ./run.sh start      # no GPU
#   ./run.sh password                  # set the web login password (only its hash is kept in var/password); works at once
#   ./run.sh unlock                    # lift the login locks after wrong passwords, without a restart
#   ./run.sh logout-all                # end every login session now
#   ./run.sh stop | status | restart
set -euo pipefail
umask 077  # shared server: files made here (logs, var/) are for this account only
cd "$(dirname "$0")"
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8790}
GPU=${GPU:-0}
PYTHON=${PYTHON:-.venv/bin/python}
PIDFILE=var/server.pid
mkdir -p var && chmod 700 var

start() {
  if [[ -f $PIDFILE ]] && kill -0 "$(cat $PIDFILE)" 2>/dev/null; then echo "already running (pid $(cat $PIDFILE))"; return 0; fi
  if [[ ! -x $PYTHON ]]; then echo "$PYTHON 이 없습니다. 먼저 'uv sync --extra cu130' (GPU) 또는 'uv sync --extra cpu' 를 실행하세요."; exit 1; fi
  if [[ ! -s var/password && -t 0 ]]; then
    echo "웹에 들어갈 때 쓸 로그인 비밀번호를 정합니다."; "$PYTHON" scripts/set_password.py
  fi
  # The embedding model is read from models/bge-m3 only; never reach out to the internet at run time.
  local detach=(); command -v setsid >/dev/null && detach=(setsid)  # macOS has no setsid
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 APP_DEVICE=${APP_DEVICE:-cuda} CUDA_VISIBLE_DEVICES=$GPU \
    ${detach[@]+"${detach[@]}"} nohup "$PYTHON" -m app.main --host "$HOST" --port "$PORT" >> var/server.log 2>&1 < /dev/null &
  echo $! > $PIDFILE
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/healthz" -o /dev/null && { echo "running: http://$HOST:$PORT (pid $(cat $PIDFILE))"; echo "로그인 비밀번호: ./run.sh password 로 정한 것 (서버에는 해시만 있음)"; return 0; }
    kill -0 "$(cat $PIDFILE)" 2>/dev/null || { echo "server exited; see var/server.log"; tail -5 var/server.log; exit 1; }
    sleep 2
  done
  echo "did not become healthy; see var/server.log"; exit 1
}
stop() {
  if [[ -f $PIDFILE ]] && kill "$(cat $PIDFILE)" 2>/dev/null; then
    for _ in $(seq 1 30); do kill -0 "$(cat $PIDFILE)" 2>/dev/null || break; sleep 0.5; done
    echo stopped
  else echo "not running"; fi
  rm -f $PIDFILE
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  password) "$PYTHON" scripts/set_password.py ;;
  unlock) touch var/unlock; echo "잠금을 풀었습니다. 잠겼던 사람은 바로 다시 로그인할 수 있습니다." ;;
  logout-all) rm -f var/session.key; echo "모든 로그인을 끊었습니다. 다음 접속부터 다시 로그인해야 합니다." ;;
  status) [[ -f $PIDFILE ]] && kill -0 "$(cat $PIDFILE)" 2>/dev/null && echo "running (pid $(cat $PIDFILE))" || echo "not running" ;;
  *) echo "usage: $0 start|stop|restart|status|password|unlock|logout-all"; exit 2 ;;
esac
