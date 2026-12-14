#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# All interpolated remote arguments are fixed or validated literals.
# shellcheck disable=SC2029
set -euo pipefail
fail() { echo "ERROR: $*" >&2; exit 2; }
progress() { printf '[%s] run_id=%s stage=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_id" "$1"; }
[[ ${CI_DEBUG_TRACE:-false} != true ]] || fail 'Disable CI_DEBUG_TRACE'
[[ ${CI_PIPELINE_ID:-} =~ ^[0-9]+$ && ${CI_JOB_ID:-} =~ ^[0-9]+$ && ${CI_COMMIT_SHA:-} =~ ^[a-f0-9]{40}$ ]] || fail 'Invalid CI identity'
[[ ${AIPERF_RUN_IMAGE:-} =~ ^registry\.cifra48\.ru/aiperf-cifra/aiperf-cifra@sha256:[a-f0-9]{64}$ ]] || fail 'Set the pinned deployed AIPERF_RUN_IMAGE'
[[ ${AIPERF_ENDPOINT_API_KEY:-} =~ ^[A-Za-z0-9._~+/-]+=*$ ]] || fail 'Set the protected dev client AIPERF_ENDPOINT_API_KEY'
ssh_dir=${DEPLOY_SSH_DIR:-/run/deploy/ssh}
[[ -r $ssh_dir/id_ed25519 && -s $ssh_dir/known_hosts ]] || fail 'Shared SSH mount missing'
ssh_options=(-T -F /dev/null -i "$ssh_dir/id_ed25519" -o BatchMode=yes -o IdentitiesOnly=yes
  -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$ssh_dir/known_hosts" -o ConnectTimeout=10
  -o ServerAliveInterval=15 -o ServerAliveCountMax=2)
stand=master@10.200.241.26
benchmark=master@10.200.241.69
run_id="real-${CI_PIPELINE_ID}-${CI_JOB_ID}"
remote_job="/opt/aiperf-cifra/jobs/$run_id"
umask 077
work=$(mktemp -d)
mkdir -p artifacts/real
if [[ -n ${AIPERF_CASE_FILE:-} ]]; then
  cp "$AIPERF_CASE_FILE" "$work/case.json"
fi
diagnostic_since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
lease_attempted=0
run_started=0
uploaded=0
heartbeat_pid=0
cleanup() {
  result=$?
  trap - EXIT INT TERM
  set +e
  stopped=1
  if (( uploaded )); then
    progress confirm-generator-stop
    ssh "${ssh_options[@]}" "$benchmark" "sudo -n python3 - stop '$run_id'" < deploy/ci/benchmark-host.py
    stopped=$?
    if (( stopped != 0 )); then
      echo 'ERROR: benchmark stop could not be confirmed; reservation retained for operator review' >&2
      result=1
    fi
  else
    stopped=0
  fi
  if (( uploaded )); then
    progress collect-stand-diagnostics
    ssh "${ssh_options[@]}" "$stand" "sudo -n python3 - --since '$diagnostic_since'" < deploy/ci/stand-diagnostics.py > artifacts/real/stand-diagnostics.json || result=1
  fi
  if (( run_started && stopped == 0 )); then
    progress export-compress-scan-and-download
    # Export scans for the endpoint credential before writing any artifact bytes.
    if ! ssh "${ssh_options[@]}" "$benchmark" "sudo -n python3 - export '$run_id'" < deploy/ci/benchmark-host.py \
      | tar --no-same-owner -xzf - -C artifacts/real; then result=1; fi
  fi
  if (( lease_attempted && stopped == 0 )); then
    progress release-stand-lease
    if ! ssh "${ssh_options[@]}" "$stand" "sudo -n python3 - release '$run_id'" < deploy/ci/stand-session.py > artifacts/real/stand-after.json; then result=1; fi
  fi
  if [[ -s $work/stand-before.json ]]; then cp "$work/stand-before.json" artifacts/real/stand-before.json; fi
  progress validate-evidence
  if ! python3 - artifacts/real <<'PY'
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1]); issues=[]
diagnostics=root/'stand-diagnostics.json'
if diagnostics.is_file():
    diagnostics.write_text(diagnostics.read_text().replace(os.environ['AIPERF_ENDPOINT_API_KEY'], '<redacted>'))
try:
    before=json.loads((root/'stand-before.json').read_text())
    after=json.loads((root/'stand-after.json').read_text())
    for key in ('profile','topology','fingerprint','model_revision','context','replicas','active','gpu_inventory','exporter'):
        if before.get(key)!=after.get(key): issues.append('Serving metadata changed or is missing: '+key)
    if not after.get('lease_released'): issues.append('Stand lease release not confirmed')
    evaluation=json.loads((root/'run/evaluation.json').read_text())
    if evaluation.get('run_status')!='valid': issues.append('AIPerf evidence is invalid')
    telemetry=json.loads((root/'run/telemetry-coverage.json').read_text())
    if telemetry.get('status')!='complete': issues.append('Telemetry coverage is incomplete')
    if telemetry.get('run_id')!=before.get('run_id') or telemetry.get('serving_fingerprint')!=before.get('fingerprint'): issues.append('Telemetry run/serving identity mismatch')
except (OSError,ValueError): issues.append('Required evidence is missing or unreadable')
(root/'ci-validation.json').write_text(json.dumps({'run_status':'invalid' if issues else 'valid','issues':issues},indent=2)+'\n')
raise SystemExit(bool(issues))
PY
  then result=1; fi
  if (( uploaded )); then
    progress remove-private-credential
    if ! ssh "${ssh_options[@]}" "$benchmark" "sudo -n rm -f '$remote_job/endpoint.env'" </dev/null; then result=1; fi
  fi
  rm -rf -- "$work"
  if (( heartbeat_pid )); then
    kill "$heartbeat_pid" 2>/dev/null
    wait "$heartbeat_pid" 2>/dev/null
  fi
  progress "finished-exit-$result"
  exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

python3 -u - "$run_id" <<'HEARTBEAT' &
import asyncio, sys
from datetime import datetime, timezone
from time import monotonic

async def main() -> None:
    started = monotonic()
    while True:
        print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] "
              f"run_id={sys.argv[1]} heartbeat elapsed_seconds={int(monotonic()-started)}; "
              "job active; current stage is shown above", file=sys.stderr, flush=True)
        await asyncio.sleep(60)

asyncio.run(main())
HEARTBEAT
heartbeat_pid=$!

# Fixed public tokenizer assets only; no weights or engine credentials.
progress fetch-public-tokenizer
ssh "${ssh_options[@]}" "$stand" 'sudo -n python3 - tokenizer' < deploy/ci/stand-session.py > "$work/tokenizer.tar"
cp cifra48/experiments/qwen38-flash-next-base-4x2-smoke.toml "$work/experiment.toml"
printf 'BENCHMARK_API_KEY=%s\n' "$AIPERF_ENDPOINT_API_KEY" > "$work/endpoint.env"
lease_attempted=1
progress acquire-stand-lease
ssh "${ssh_options[@]}" "$stand" "sudo -n python3 - acquire '$run_id' --commit '$CI_COMMIT_SHA'" < deploy/ci/stand-session.py > "$work/stand-before.json"
cp "$work/stand-before.json" artifacts/real/stand-before.json
diagnostic_since=$(python3 - "$work/stand-before.json" "$diagnostic_since" <<'PYTHON'
import json,sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text()).get('captured_at', sys.argv[2]))
PYTHON
)
ssh "${ssh_options[@]}" "$benchmark" "sudo -n install -d -m 0700 '$remote_job'" </dev/null
uploaded=1
progress upload-private-run-inputs
tar -cf - -C "$work" experiment.toml endpoint.env stand-before.json tokenizer.tar ${AIPERF_CASE_FILE:+case.json} \
  | ssh "${ssh_options[@]}" "$benchmark" "sudo -n tar --no-same-owner -xf - -C '$remote_job'"
run_started=1
progress execute-aiperf-and-build-results
ssh "${ssh_options[@]}" "$benchmark" \
  "sudo -n python3 - run '$run_id' --image '$AIPERF_RUN_IMAGE' --commit '$CI_COMMIT_SHA'" < deploy/ci/benchmark-host.py
