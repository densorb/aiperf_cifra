#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# shellcheck disable=SC2029
set -euo pipefail
if ! bash deploy/ci/recover-campaign-case.sh; then
  echo 'ERROR: timeout recovery incomplete; recording the case with retained lease' >&2
fi
[[ ${AIPERF_CAMPAIGN_ID:-} =~ ^day-[0-9]+$ && ${CI_PIPELINE_ID:-} =~ ^[0-9]+$ && ${CI_JOB_ID:-} =~ ^[0-9]+$ ]] || exit 2
index=$(python3 -c 'import json,os; print(int(json.loads(os.environ["AIPERF_CASE_JSON"])["index"]))')
[[ $index =~ ^[0-9]+$ && ${CI_JOB_URL:-} =~ ^https://gitlab\.cifra48\.ru/[A-Za-z0-9_./-]+$ ]] || { echo 'ERROR: Invalid case identity or job URL' >&2; exit 2; }
job_status=${CI_JOB_STATUS:-unknown}
if [[ ! $job_status =~ ^(success|failed|canceled)$ ]]; then
  echo 'WARNING: Runner job status is not terminal; recording this attempt as failed' >&2
  job_status=failed
fi
printf 'Indexing campaign=%s case=%s job=%s status=%s\n' "$AIPERF_CAMPAIGN_ID" "$index" "$CI_JOB_ID" "$job_status"
ssh_dir=${DEPLOY_SSH_DIR:-/run/deploy/ssh}
ssh -T -F /dev/null -i "$ssh_dir/id_ed25519" -o BatchMode=yes -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$ssh_dir/known_hosts" -o ConnectTimeout=10 \
  master@10.200.241.69 "sudo -n python3 - index 'real-$CI_PIPELINE_ID-$CI_JOB_ID' --campaign '$AIPERF_CAMPAIGN_ID' --case-index '$index' --job-status '$job_status' --job-url '$CI_JOB_URL'" \
  < deploy/ci/benchmark-host.py > artifacts/real/case-summary.json
python3 - <<'PY'
import json
from pathlib import Path
root = Path('artifacts/real')
path = root / 'case-summary.json'
summary = json.loads(path.read_text())
for name in ('ci-validation.json', 'stand-after.json', 'stand-diagnostics.json', 'case.json'):
    source = root / name
    if source.is_file():
        summary['evidence'][name] = json.loads(source.read_text())
path.write_text(json.dumps(summary, allow_nan=False) + '\n')
PY
ssh -T -F /dev/null -i "$ssh_dir/id_ed25519" -o BatchMode=yes -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$ssh_dir/known_hosts" -o ConnectTimeout=10 \
  master@10.200.241.69 "sudo -n tee '/opt/aiperf-cifra/campaigns/$AIPERF_CAMPAIGN_ID/real-$CI_PIPELINE_ID-$CI_JOB_ID.json' >/dev/null" \
  < artifacts/real/case-summary.json
