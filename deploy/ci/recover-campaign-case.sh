#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# shellcheck disable=SC2029
set -euo pipefail
# The independent after_script also runs after RUNNER_SCRIPT_TIMEOUT.
[[ -s artifacts/real/stand-before.json ]] || exit 0
if python3 -c 'import json; from pathlib import Path; p=Path("artifacts/real/stand-after.json"); raise SystemExit(not (p.is_file() and json.loads(p.read_text()).get("lease_released")))'; then
  exit 0
fi
[[ ${CI_PIPELINE_ID:-} =~ ^[0-9]+$ && ${CI_JOB_ID:-} =~ ^[0-9]+$ ]] || exit 2
run_id="real-$CI_PIPELINE_ID-$CI_JOB_ID"
ssh_dir=${DEPLOY_SSH_DIR:-/run/deploy/ssh}
options=(-T -F /dev/null -i "$ssh_dir/id_ed25519" -o BatchMode=yes -o IdentitiesOnly=yes
  -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$ssh_dir/known_hosts" -o ConnectTimeout=10)
if ! ssh "${options[@]}" master@10.200.241.69 "sudo -n python3 - stop '$run_id'" < deploy/ci/benchmark-host.py; then
  echo 'ERROR: benchmark stop unconfirmed; stand lease retained' >&2
  exit 1
fi
ssh "${options[@]}" master@10.200.241.26 "sudo -n python3 - release '$run_id'" < deploy/ci/stand-session.py > artifacts/real/stand-after.json
