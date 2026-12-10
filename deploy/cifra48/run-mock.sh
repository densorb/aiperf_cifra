#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=/opt/aiperf-cifra
run_id=${1:?Usage: run-mock.sh RUN_ID}
expected_image=${2:-}
[[ $run_id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,80}$ ]] || { echo 'Invalid run ID' >&2; exit 2; }
exec 9>"$root/benchmark.lock"
flock -n 9 || { echo 'Benchmark environment is busy' >&2; exit 1; }
release=$(readlink -f "$root/current")
[[ $release == "$root/releases/"* ]] || { echo 'Invalid active release path' >&2; exit 1; }
if [[ -n $expected_image ]]; then
  actual_image=$(sed -n 's/^APP_IMAGE=//p' "$release/release.env")
  [[ $actual_image == "$expected_image" ]] || { echo 'Active image differs from this pipeline build' >&2; exit 1; }
fi
export AIPERF_RESULTS_DIR="$root/results"
docker compose --project-name aiperf-cifra --env-file "$release/release.env" \
  -f "$release/compose.yaml" run --rm --user "$(id -u):$(id -g)" benchmark \
  mock --experiment cifra48/experiments/mock-smoke.toml --output "/results/$run_id"
