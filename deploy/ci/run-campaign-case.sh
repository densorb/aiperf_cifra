#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
mkdir -p artifacts/real
python3 - <<'PY'
import json, os
from datetime import UTC, datetime
from pathlib import Path
case = json.loads(os.environ['AIPERF_CASE_JSON'])
remaining = (datetime.fromisoformat(os.environ['AIPERF_CAMPAIGN_DEADLINE']) - datetime.now(UTC)).total_seconds()
# Reserve warmup/startup, drain, evidence processing, export and CI cleanup.
if remaining < case['duration'] + case['grace'] + 600:
    case['skip_reason'] = 'campaign-deadline: insufficient time for this complete case and cleanup'
Path('artifacts/real/case.json').write_text(json.dumps(case) + '\n')
PY
if python3 -c 'import json; raise SystemExit("skip_reason" not in json.load(open("artifacts/real/case.json")))'; then
  echo 'Campaign time budget exhausted; this case is explicitly skipped'
  exit 0
fi
export AIPERF_CASE_FILE="$PWD/artifacts/real/case.json"
set +e
bash deploy/ci/run-real-via-ssh.sh
result=$?
set -e
python3 - <<'PYTHON'
import asyncio, json, os
asyncio.run(asyncio.sleep(json.loads(os.environ['AIPERF_CASE_JSON'])['cooldown']))
PYTHON
exit "$result"
