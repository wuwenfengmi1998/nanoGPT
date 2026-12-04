#!/usr/bin/env bash
# nanoGPT Web 控制台一键启动脚本
#
# 用法:
#   ./start_web.sh
#   ./start_web.sh --port 8010
#   ./start_web.sh --no-browser
#
# 环境变量:
#   NANOGPT_PYTHON  指定 Python 解释器路径

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PORT=8000
PORT_EXPLICIT=0
OPEN_BROWSER=1
MAX_PORT=8010

usage() {
  cat <<'EOF'
nanoGPT Web 控制台启动脚本

用法:
  ./start_web.sh [选项]

选项:
  --port <端口>   指定端口，默认 8000；默认端口被占用时会尝试 8001-8010
  --no-browser    启动后不自动打开浏览器
  -h, --help      显示帮助

环境变量:
  NANOGPT_PYTHON  指定用于启动训练和 Web 服务的 Python 解释器
EOF
}

info() {
  printf '%s\n' "$*"
}

fail() {
  printf '错误: %s\n' "$*" >&2
  exit 1
}

# --------------------------------------------------------------- 参数解析
while (($#)); do
  case "$1" in
    --port)
      [[ $# -ge 2 ]] || fail "--port 需要一个端口号"
      PORT="$2"
      PORT_EXPLICIT=1
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      PORT_EXPLICIT=1
      shift
      ;;
    --no-browser)
      OPEN_BROWSER=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail "未知参数: $1（使用 --help 查看帮助）"
      ;;
  esac
done

[[ "$PORT" =~ ^[0-9]+$ ]] || fail "端口必须是数字: $PORT"
((PORT >= 1 && PORT <= 65535)) || fail "端口必须在 1-65535 之间"

command -v curl >/dev/null 2>&1 || fail "缺少 curl，无法检查服务状态"

# --------------------------------------------------------------- Python 环境
PYTHON="${NANOGPT_PYTHON:-}"

if [[ -n "$PYTHON" ]]; then
  [[ -x "$PYTHON" ]] || fail "NANOGPT_PYTHON 不可执行: $PYTHON"
else
  # 优先使用当前激活的 gsv 环境
  if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_PREFIX##*/}" == "gsv" && -x "$CONDA_PREFIX/bin/python" ]]; then
    PYTHON="$CONDA_PREFIX/bin/python"
  fi

  if [[ -z "$PYTHON" ]]; then
    for candidate in \
      "/opt/homebrew/Caskroom/miniforge/base/envs/gsv/bin/python" \
      "$HOME/.conda/envs/gsv/bin/python" \
      "/opt/miniconda3/envs/gsv/bin/python" \
      "/opt/anaconda3/envs/gsv/bin/python"; do
      if [[ -x "$candidate" ]]; then
        PYTHON="$candidate"
        break
      fi
    done
  fi

  if [[ -z "$PYTHON" ]]; then
    if command -v python3 >/dev/null 2>&1; then
      PYTHON="$(command -v python3)"
    elif command -v python >/dev/null 2>&1; then
      PYTHON="$(command -v python)"
    else
      fail "找不到 Python，请安装 Python 或设置 NANOGPT_PYTHON"
    fi
  fi
fi

if ! "$PYTHON" - <<'PY' >/dev/null 2>&1
import importlib.util
import sys

required = ("torch", "fastapi", "uvicorn")
missing = [name for name in required if importlib.util.find_spec(name) is None]
sys.exit(1 if missing else 0)
PY
then
  missing="$("$PYTHON" - <<'PY'
import importlib.util
print(" ".join(name for name in ("torch", "fastapi", "uvicorn") if importlib.util.find_spec(name) is None))
PY
)"
  cat >&2 <<EOF
错误: 当前 Python 环境缺少依赖: $missing
Python: $PYTHON

请安装后重试：
  "$PYTHON" -m pip install $missing

也可以设置 NANOGPT_PYTHON 指向已有 PyTorch 环境的 Python。
EOF
  exit 1
fi

# --------------------------------------------------------------- 端口检查
port_in_use() {
  "$PYTHON" - "$1" <<'PY' >/dev/null 2>&1
import socket
import sys

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(0.2)
try:
    code = sock.connect_ex(("127.0.0.1", int(sys.argv[1])))
finally:
    sock.close()
sys.exit(0 if code == 0 else 1)
PY
}

is_existing_console() {
  local port="$1"
  curl -fsS --max-time 1 "http://127.0.0.1:${port}/api/health" 2>/dev/null | grep -q '"ok"[[:space:]]*:[[:space:]]*true'
}

open_url() {
  local url="$1"
  if [[ "$OPEN_BROWSER" -ne 1 ]]; then
    return
  fi
  if command -v open >/dev/null 2>&1; then
    open "$url" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$url" >/dev/null 2>&1 || true
  else
    info "请手动打开: $url"
  fi
}

if port_in_use "$PORT"; then
  if is_existing_console "$PORT"; then
    info "nanoGPT 控制台已经在运行: http://127.0.0.1:${PORT}"
    open_url "http://127.0.0.1:${PORT}"
    exit 0
  fi
  if [[ "$PORT_EXPLICIT" -eq 1 ]]; then
    fail "端口 ${PORT} 已被其他程序占用，请换一个端口"
  fi
  info "端口 ${PORT} 已被占用，正在寻找可用端口..."
  FOUND=0
  for candidate in $(seq $((PORT + 1)) "$MAX_PORT"); do
    if ! port_in_use "$candidate"; then
      PORT="$candidate"
      FOUND=1
      break
    fi
    if is_existing_console "$candidate"; then
      info "nanoGPT 控制台已经在运行: http://127.0.0.1:${candidate}"
      open_url "http://127.0.0.1:${candidate}"
      exit 0
    fi
  done
  if [[ "$FOUND" -ne 1 ]]; then
    fail "端口 ${PORT}-${MAX_PORT} 都不可用，请用 --port 指定其他端口"
  fi
fi

# --------------------------------------------------------------- 启动服务
URL="http://127.0.0.1:${PORT}"
SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

cat <<EOF
nanoGPT Web 控制台
  Python: $PYTHON
  地址:   $URL
  停止:   Ctrl+C

EOF

"$PYTHON" web/server.py --port "$PORT" &
SERVER_PID=$!

READY=0
for _ in $(seq 1 150); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    info "服务进程已退出。请检查上面的错误信息。"
    wait "$SERVER_PID" 2>/dev/null || true
    exit 1
  fi
  if is_existing_console "$PORT"; then
    READY=1
    break
  fi
  sleep 0.2
done

if [[ "$READY" -eq 1 ]]; then
  info "服务已启动: $URL"
  open_url "$URL"
else
  info "服务启动超时，请检查日志。"
fi

set +e
wait "$SERVER_PID"
STATUS=$?
set -e
SERVER_PID=""
exit "$STATUS"
