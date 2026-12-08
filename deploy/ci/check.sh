#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
buildctl --addr "$BUILDKIT_HOST" build --frontend dockerfile.v0 \
  --local context=. --local dockerfile=deploy/cifra48 \
  --opt filename=Dockerfile --opt target=check-artifacts --opt platform=linux/amd64 \
  --output type=local,dest=artifacts/cifra48-check
