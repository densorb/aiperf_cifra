#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# shellcheck disable=SC2029
set -euo pipefail
if [[ -z ${AIPERF_CAMPAIGN_RESUME:-} ]]; then
  exec python3 deploy/ci/campaign-plan.py
fi
[[ $AIPERF_CAMPAIGN_RESUME =~ ^day-[0-9]+$ ]] || { echo 'Invalid resume campaign ID' >&2; exit 2; }
ssh_dir=${DEPLOY_SSH_DIR:-/run/deploy/ssh}
mkdir -p generated
ssh -T -F /dev/null -i "$ssh_dir/id_ed25519" -o BatchMode=yes -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$ssh_dir/known_hosts" -o ConnectTimeout=10 \
  master@10.200.241.69 "sudo -n cat '/opt/aiperf-cifra/checkpoints/$AIPERF_CAMPAIGN_RESUME.json'" \
  </dev/null > generated/resume-checkpoint.json
python3 deploy/ci/campaign-plan.py --resume-file generated/resume-checkpoint.json
