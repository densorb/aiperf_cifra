#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${DEPLOY_BUNDLE_DIR:?Shared SSH template must provide its bundle directory}"
: "${HARBOR_REGISTRY:?Set HARBOR_REGISTRY}"
: "${HARBOR_PROJECT:?Set HARBOR_PROJECT}"
: "${IMAGE_NAME:?Set IMAGE_NAME}"
: "${APP_IMAGE:?Build must provide a digest reference}"
: "${CI_COMMIT_SHA:?Missing release revision}"
: "${CI_JOB_ID:?Missing release job ID}"
[[ ${CI_DEBUG_TRACE:-false} != true ]] || { echo 'Disable CI_DEBUG_TRACE' >&2; exit 1; }
repository="$HARBOR_REGISTRY/$HARBOR_PROJECT/$IMAGE_NAME"
[[ $APP_IMAGE == "$repository@sha256:"* && ${APP_IMAGE##*@sha256:} =~ ^[0-9a-f]{64}$ ]] || {
  echo 'APP_IMAGE does not match the configured repository and digest format' >&2; exit 1;
}
[[ $CI_COMMIT_SHA =~ ^[0-9a-f]{40}$ && $CI_JOB_ID =~ ^[0-9]+$ ]] || { echo 'Invalid release identity' >&2; exit 1; }
[[ $repository =~ ^[a-zA-Z0-9._:/-]+$ ]] || { echo 'Invalid repository characters' >&2; exit 1; }
cp deploy/cifra48/compose.yaml deploy/cifra48/run-mock.sh deploy/cifra48/deploy.sh "$DEPLOY_BUNDLE_DIR/"
printf 'APP_IMAGE=%s\n' "$APP_IMAGE" > "$DEPLOY_BUNDLE_DIR/release.env"
printf 'RELEASE_ID=%s-%s\n' "$CI_COMMIT_SHA" "$CI_JOB_ID" > "$DEPLOY_BUNDLE_DIR/release-id.env"
mkdir -m 700 "$DEPLOY_BUNDLE_DIR/docker-config"
python3 - <<'PY'
import base64
import json
import os
from pathlib import Path
user = os.environ['HARBOR_ROBOT_USER']
token = os.environ['HARBOR_ROBOT_TOKEN']
auth = base64.b64encode((user + ':' + token).encode()).decode()
target = Path(os.environ['DEPLOY_BUNDLE_DIR']) / 'docker-config/config.json'
target.write_text(json.dumps({'auths': {os.environ['HARBOR_REGISTRY']: {'auth': auth}}}))
target.chmod(0o600)
PY
