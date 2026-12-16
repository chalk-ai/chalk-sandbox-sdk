#!/usr/bin/env bash
#
# Shared harness for running a benchmark and uploading pyperf results.
#
# Usage:
#   .buildkite/run-benchmark.sh \
#     --environment meta-ci --suite "Sandbox TTI Benchmarks" \
#     --case  "sandbox-tti" \
#     -- python -m sandbox_benchmark.pyperf_adapter --mode all --iterations 20
#
# The command after -- must write pyperf JSON to the path in
# $CHALK_BENCHMARK_PYPERF_OUTPUT (set automatically by this script).
#
set -euo pipefail

ENVIRONMENT=""
SUITE_NAME=""
CASE_NAME=""
TAGS=""
BENCHMARK_CMD=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --environment) ENVIRONMENT="$2"; shift 2 ;;
    --suite) SUITE_NAME="$2"; shift 2 ;;
    --case)  CASE_NAME="$2";  shift 2 ;;
    --tags)  TAGS="$2";       shift 2 ;;
    --)      shift; BENCHMARK_CMD=("$@"); break ;;
    *)       echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$SUITE_NAME" || -z "$CASE_NAME" || ${#BENCHMARK_CMD[@]} -eq 0 ]]; then
  echo "Usage: $0 [--environment <env>] --suite <name> --case <name> [--tags <t1,t2>] -- <command...>" >&2
  exit 1
fi

if [[ -n "$ENVIRONMENT" ]]; then
  source .buildkite/select-env-file.sh "$ENVIRONMENT"
  source .buildkite/setup-benchmark-env.sh
  SUITE_NAME="$SUITE_NAME ($ENVIRONMENT)"
  TAGS="${TAGS:+$TAGS,}$ENVIRONMENT"
fi

: "${BENCHMARK_RESULTS_URL:?must be set}"

# Download benchmark-runner binary from GCS
BENCHMARK_RUNNER="${BENCHMARK_RUNNER:-/tmp/benchmark-runner}"
if [[ ! -x "$BENCHMARK_RUNNER" ]]; then
  echo "--- :rust: Download benchmark-runner"
  ARTIFACT_BUCKET="${ARTIFACT_GCS_BUCKET:-chalk-ci-artifact-cache}"
  gcloud storage cp "gs://${ARTIFACT_BUCKET}/benchmark_runner/latest/benchmark-runner" "$BENCHMARK_RUNNER"
  chmod +x "$BENCHMARK_RUNNER"
fi

PYPERF_OUTPUT="$(mktemp /tmp/benchmark-XXXXXX.json)"
cleanup() {
  rm -f "$PYPERF_OUTPUT"
}
trap cleanup EXIT
export CHALK_BENCHMARK_PYPERF_OUTPUT="$PYPERF_OUTPUT"

echo "--- :bar_chart: Run benchmark: ${CASE_NAME}"
BENCHMARK_EXIT=0
# Keep timing tables and SDK progress out of CI logs. Preserve stderr for failures.
if [[ "${BUILDKITE:-}" == "true" ]]; then
  "${BENCHMARK_CMD[@]}" >/dev/null || BENCHMARK_EXIT=$?
else
  "${BENCHMARK_CMD[@]}" || BENCHMARK_EXIT=$?
fi

if [[ ! -s "$PYPERF_OUTPUT" ]]; then
  echo "Benchmark produced no output at $PYPERF_OUTPUT" >&2
  exit 1
fi

UPLOAD_ARGS=(
  --mode upload-json
  --format pyperf
  --input-json-file "$PYPERF_OUTPUT"
  --suite-name "$SUITE_NAME"
  --case-name "$CASE_NAME"
  --results-url "$BENCHMARK_RESULTS_URL"
  --source ci
)
[[ -n "${BUILDKITE_BUILD_URL:-}" ]] && UPLOAD_ARGS+=(--triggered-by "$BUILDKITE_BUILD_URL")
[[ -n "$TAGS" ]] && UPLOAD_ARGS+=(--tags "$TAGS")

echo "--- :rocket: Upload results: ${CASE_NAME}"
"$BENCHMARK_RUNNER" "${UPLOAD_ARGS[@]}"

exit "$BENCHMARK_EXIT"
