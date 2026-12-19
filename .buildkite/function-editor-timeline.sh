#!/usr/bin/env bash
#
# Step command for .buildkite/function-editor-timeline.yml.
#
set -euo pipefail
unset VIRTUAL_ENV

TIMELINE_PATHS=(e2etests/ui .buildkite/function-editor-timeline.yml .buildkite/function-editor-timeline.sh)

if [[ "${BUILDKITE_PULL_REQUEST:-false}" != "false" ]]; then
  echo "--- :mag: Check whether this PR touches the timeline"
  base_branch="${BUILDKITE_PULL_REQUEST_BASE_BRANCH:-main}"
  # The checkout is shallow, so compare trees rather than looking for a merge base. When the
  # comparison itself fails, run the timeline rather than skip it.
  if git fetch --quiet --depth=1 origin "$base_branch" \
    && changed=$(git diff --name-only FETCH_HEAD HEAD -- "${TIMELINE_PATHS[@]}"); then
    if [[ -z "$changed" ]]; then
      echo "No function editor timeline changes in this PR; skipping."
      exit 0
    fi
    echo "Timeline files changed:"
    echo "$changed"
  else
    echo "Could not compare against $base_branch; running the timeline."
  fi
fi

echo "--- :gear: Install sops"
.buildkite/sops.sh install

echo "--- :key: Decrypt secrets"
source .buildkite/select-env-file.sh "staging/ftqa"
/tmp/sops --input-type dotenv --output-type dotenv -d "$ENV_FILE" > /tmp/test.env
set -a
source /tmp/test.env
set +a
rm /tmp/test.env
export CHALK_ACTIVE_ENVIRONMENT="$CHALK_ENVIRONMENT_ID"
: "${CHALK_STAGING_SITE_PASSWORD:?CHALK_STAGING_SITE_PASSWORD must be in $ENV_FILE}"
buildkite-agent redactor add <<<"$CHALK_STAGING_SITE_PASSWORD"

echo "--- :python: Bootstrap toolchain"
source .buildkite/install-uv.sh
echo "--- :package: Sync locked dependencies"
uv sync --locked --reinstall-package chalkcompute

echo "--- :playwright: Install Chromium"
run_playwright() {
  uv run --with "playwright==${PLAYWRIGHT_VERSION}" "$@"
}
if ! run_playwright python -m playwright install --with-deps chromium; then
  echo "Installing system dependencies failed; trying the browser alone."
  run_playwright python -m playwright install chromium
fi

TIMELINE_CMD=(
  uv run --with "playwright==${PLAYWRIGHT_VERSION}"
  python e2etests/ui/function_editor_timeline.py
  --login buildkite-oidc
  --output function-editor-timeline.json
  --artifacts-dir function-editor-timeline-artifacts
)

# Only main builds feed the tracked series; PR and ad hoc branch runs just report.
if [[ "${BUILDKITE_BRANCH:-}" == "main" && "${BUILDKITE_PULL_REQUEST:-false}" == "false" ]]; then
  .buildkite/run-benchmark.sh \
    --suite "Function Editor Timeline (staging/ftqa)" \
    --case "function-editor-timeline" \
    --tags "function-editor,ui,compute,staging/ftqa" \
    -- "${TIMELINE_CMD[@]}"
else
  echo "--- :stopwatch: Run function editor timeline"
  "${TIMELINE_CMD[@]}"
fi
