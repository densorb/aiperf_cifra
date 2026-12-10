#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
output=${1:?Usage: check.sh NEW_OUTPUT_DIRECTORY}
show_failure_logs() {
  result=$?
  if (( result != 0 )); then
    for run in success errors; do
      for log in aiperf.log mock.log; do
        [[ ! -f "$output/$run/$log" ]] || tail -n 30 "$output/$run/$log"
      done
    done
  fi
}
trap show_failure_logs EXIT
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -p pytest_asyncio.plugin cifra48/tests -q
python -m cifra48 mock --experiment cifra48/experiments/mock-smoke.toml --output "$output/success"
python -m cifra48 mock --experiment cifra48/experiments/mock-agent.toml --output "$output/agents"
set +e
python -m cifra48 mock --experiment cifra48/experiments/mock-smoke.toml --output "$output/errors" --error-rate 100
result=$?
set -e
[[ $result == 1 ]] || { echo "Expected failed SLO exit 1, got $result" >&2; exit 1; }
python - "$output/errors/evaluation.json" <<'PY'
import sys
from pathlib import Path
import orjson
verdict = orjson.loads(Path(sys.argv[1]).read_bytes())
assert (verdict['run_status'], verdict['product_status']) == ('valid', 'fail'), verdict
print('Mock contract verified: success passes; injected failures produce valid + fail')
PY
