#!/usr/bin/env bash
# Launcher for the TransformerLens system-Python shell (WSL).
# Sourced by launch-wsl.bat via: bash -lic "source ~/TransformerLens/launch.sh"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR" || { echo "TransformerLens project directory not found"; return 1 2>/dev/null || exit 1; }

if [ -f .env ]; then
  set -a
  . ./.env
  set +a
fi

distro="$(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")"
pyver="$(python3 --version 2>/dev/null || echo 'system python3 not found')"
token_state="NOT set"
[ -n "$HF_TOKEN" ] && token_state="set"

echo "=========================================="
echo " Builder Lab system-Python shell"
echo " distro  : ${distro:-WSL}"
echo " root    : $ROOT_DIR"
echo " dir     : $PWD"
echo " python  : $pyver"
echo " HF_TOKEN: $token_state"
echo "=========================================="
echo

if [ -z "${TL_LAUNCH_NONINTERACTIVE:-}" ]; then
  exec bash -i
fi
