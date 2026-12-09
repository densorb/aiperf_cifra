#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
fail() { echo "ERROR: $*" >&2; exit 1; }
[[ ${CI_DEBUG_TRACE:-false} != true ]] || fail 'Disable CI_DEBUG_TRACE'
[[ ${DEPLOY_HOST:-} == 10.200.241.69 ]] || fail 'Unexpected benchmark VM address'
[[ ${CI_PIPELINE_ID:-} =~ ^[0-9]+$ && ${CI_JOB_ID:-} =~ ^[0-9]+$ ]] || fail 'Invalid pipeline or job ID'
[[ ${APP_IMAGE:-} =~ ^registry\.cifra48\.ru/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$ ]] || fail 'Missing pinned build image'
ssh_dir=${DEPLOY_SSH_DIR:-/run/deploy/ssh}
[[ -r $ssh_dir/id_ed25519 && -s $ssh_dir/known_hosts ]] || fail 'Shared SSH mount is missing'
ssh_options=(-T -n -F /dev/null -p 22 -i "$ssh_dir/id_ed25519"
  -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes
  -o "UserKnownHostsFile=$ssh_dir/known_hosts" -o ConnectTimeout=10
  -o ServerAliveInterval=15 -o ServerAliveCountMax=2)
target="master@$DEPLOY_HOST"
run_id="mock-${CI_PIPELINE_ID}-${CI_JOB_ID}"
set +e
# Both remote arguments are validated literals expanded on the CI runner.
# shellcheck disable=SC2029
ssh "${ssh_options[@]}" "$target" \
  "sudo -n bash /opt/aiperf-cifra/current/run-mock.sh '$run_id' '$APP_IMAGE'"
run_status=$?
set -e
mkdir -p artifacts/mock
# Collect completed and failed-run evidence before propagating the remote exit code.
# shellcheck disable=SC2029
if ! ssh "${ssh_options[@]}" "$target" \
  "sudo -n tar -czf - -C '/opt/aiperf-cifra/results/$run_id' ." \
  | tar --no-same-owner -xzf - -C artifacts/mock; then
  fail 'Could not retrieve mock artifacts from benchmark VM'
fi
exit "$run_status"
