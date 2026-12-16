# Function deployment latency

Run from the SDK root with Chalk credentials in the environment.

```bash
uv run python -m e2etests.function.benchmarks.deploy --trials 3
```

To use the repository's meta-ci test environment, run `just env meta-ci` once
and add `--env-file .env.meta-ci` after `uv run`.

Each trial creates two new functions in sequence. The cold deployment writes
a fresh random nonce into the first image layer after `Image.debian_slim()`,
before the SDK installs the function runtime. That build step also generates a
random ID inside the builder. The first remote call reads both values from the
image. The warm deployment uses the same image specification under a new name
and must return the same nonce and build ID. Each function is deleted after its
call, including on failure.

Cold means a new image specification and new marker layer. The base image,
package downloads, function source and worker caches can still be warm. The
marker verifies reuse of its layer, not placement on a particular worker.
Keep the source tree stable during the run because the SDK packages the
top-level `e2etests` directory with the probe.

| Metric prefix | What the timer covers |
| --- | --- |
| `cold-deploy` / `warm-deploy` | Synchronous `deploy()` through replica readiness, including source preparation, authentication, image resolution or build, registration and startup |
| `cold-first-call` / `warm-first-call` | First `remote()` after readiness |
| `cold-deploy-to-response` / `warm-deploy-to-response` | Start of deployment through receipt of the verified result |

The CLI prints medians and writes each sample in seconds to a timestamped
pyperf JSON file under `benchmark-results/`. Use `--output path.json` to select
a file. Buildkite sets `CHALK_BENCHMARK_PYPERF_OUTPUT` for the shared uploader.
The volume harness adds a status record and retains completed samples if a
later deployment fails. Function results skip the volume-specific archive.

## Buildkite and Grafana

The daily sandbox benchmark pipeline runs three pairs each on `staging/ftqa`
and `meta-ci` at 6 am Pacific on `main`. The [justfile](justfile) selects the
environment and passes the pyperf file to the shared benchmark runner.
The runner uploads the suite
`Function Deployment Benchmarks (<environment>)` and case `function-deploy`
to the benchmark results server, including a status row on failure.

Import [function-deploy-benchmarks.json](grafana/function-deploy-benchmarks.json)
in Grafana under **Dashboards > New > Import**. It uses the same PostgreSQL
data source as the volume dashboard (`benchmark-pg`). Select an environment and
time range to see uploaded CI jobs. Local JSON files stay on disk.

The latency tiles show the latest successful job in the selected range.
Each chart point summarizes one successful job. With three pairs, the p95
is sensitive to a single slow deployment. The success rate includes all jobs
that uploaded a status. The recent jobs table includes partial results and
links to Buildkite for individual trial timings and build logs.
