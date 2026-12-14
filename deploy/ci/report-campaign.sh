#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# shellcheck disable=SC2029
set -euo pipefail
[[ ${AIPERF_CAMPAIGN_ID:-} =~ ^day-[0-9]+$ ]] || exit 2
mkdir -p artifacts/campaign/cases
cp generated/campaign-plan.json artifacts/campaign/
ssh_dir=${DEPLOY_SSH_DIR:-/run/deploy/ssh}
collection_status=complete
if ! ssh -T -F /dev/null -i "$ssh_dir/id_ed25519" -o BatchMode=yes -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$ssh_dir/known_hosts" -o ConnectTimeout=10 \
  master@10.200.241.69 "sudo -n tar -czf - -C '/opt/aiperf-cifra/campaigns/$AIPERF_CAMPAIGN_ID' ." </dev/null \
  | tar --no-same-owner -xzf - -C artifacts/campaign/cases; then
  collection_status=partial
fi
python3 deploy/ci/campaign-report.py artifacts/campaign --collection-status "$collection_status"
ssh_options=(-T -F /dev/null -i "$ssh_dir/id_ed25519" -o BatchMode=yes -o IdentitiesOnly=yes
  -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$ssh_dir/known_hosts" -o ConnectTimeout=10)
ssh "${ssh_options[@]}" master@10.200.241.69 'sudo -n install -d -m 0700 /opt/aiperf-cifra/checkpoints' </dev/null
ssh "${ssh_options[@]}" master@10.200.241.69 \
  "sudo -n tee '/opt/aiperf-cifra/checkpoints/$AIPERF_CAMPAIGN_ID.json.pending' >/dev/null" \
  < artifacts/campaign/campaign-checkpoint.json
ssh "${ssh_options[@]}" master@10.200.241.69 \
  "sudo -n chmod 0600 '/opt/aiperf-cifra/checkpoints/$AIPERF_CAMPAIGN_ID.json.pending' && sudo -n mv '/opt/aiperf-cifra/checkpoints/$AIPERF_CAMPAIGN_ID.json.pending' '/opt/aiperf-cifra/checkpoints/$AIPERF_CAMPAIGN_ID.json'" </dev/null
