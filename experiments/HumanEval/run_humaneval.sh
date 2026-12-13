#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
exec python "$repo_root/experiments/HumanEval/run_humaneval.py" \
    --kv-reuse "${KV_REUSE:-none}" \
    --spec-decode "${SPEC_DECODE:-none}" \
    --agents "${AGENTS:-5}" "$@"
