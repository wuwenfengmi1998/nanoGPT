#!/usr/bin/env bash
# macOS Finder 双击启动入口。
set -u
cd "$(dirname "$0")"

if [[ ! -x ./start_web.sh ]]; then
  chmod +x ./start_web.sh 2>/dev/null || true
fi

./start_web.sh "$@"
status=$?

if [[ "$status" -ne 0 && "$status" -ne 130 && "$status" -ne 143 ]]; then
  echo
  read -r -p "启动失败，按回车关闭窗口..." _
fi

exit "$status"
