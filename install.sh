#!/usr/bin/env bash
# Copy drop-in Hermes modules (and optional tests) into a local hermes-agent tree.
# Does NOT splice conversation_loop.py / run_agent.py — see HOOKS.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${HERMES_AGENT_ROOT:-${HOME}/.hermes/hermes-agent}"

usage() {
  echo "usage: $0 [--dest DIR] [--with-tests]"
  echo "  default dest: ${HOME}/.hermes/hermes-agent (override HERMES_AGENT_ROOT)"
}

WITH_TESTS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --with-tests) WITH_TESTS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

AGENT_DIR="${DEST}/agent"
TEST_DIR="${DEST}/tests/agent"
mkdir -p "${AGENT_DIR}"

echo "installing modules → ${AGENT_DIR}"
cp -v "${ROOT}/hermes/agent/"qwen_*.py "${AGENT_DIR}/"

if [[ "${WITH_TESTS}" == "1" ]]; then
  mkdir -p "${TEST_DIR}"
  echo "installing evals → ${TEST_DIR}"
  cp -v "${ROOT}/evals/"test_qwen_*.py "${TEST_DIR}/"
fi

echo
echo "Next: splice the hooks in HOOKS.md, then restart hermes-serve."
echo "Evals (from this repo): PYTHONPATH=${ROOT}/hermes python3 -m pytest ${ROOT}/evals -q"
