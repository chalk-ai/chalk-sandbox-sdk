# SDK benchmarks

[Buildkite](../../.buildkite/sandbox-benchmark.yml) runs the [shared recipes](justfile)
daily on `main` at 6 am Pacific. The compute and volume matrices use the same
command and environments. They have separate timeouts and notification policies.

Preview a job without installing dependencies, deploying or uploading anything.

```sh
just --justfile e2etests/benchmarks/justfile --list
just --justfile e2etests/benchmarks/justfile --dry-run function-deploy meta-ci
just --justfile e2etests/benchmarks/justfile --dry-run fio staging/ftqa
```

The CI recipes select credentials, prepare the environment, run a workload and
upload results as CI data. For local measurements follow the
[function](../function/benchmarks/README.md) or [volume](../volume/benchmarks/README.md)
instructions instead.

## Adding a case

1. Write a workload that returns pyperf JSON. Use [run_benchmark](harness.py)
   to write `CHALK_BENCHMARK_PYPERF_OUTPUT` and a status row. Raise
   `BenchmarkFailure` with partial results to preserve completed samples.
   The volume wrapper supplies its own archive and error handling.
2. Add a recipe to the relevant `ci.just` file. Import new recipe files in
   the shared justfile. Pass the suite title and tags without the environment.
   [run-benchmark.sh](../../.buildkite/run-benchmark.sh) appends the environment
   to both and uploads available results even on workload failure.
3. Add the recipe name to the appropriate pipeline matrix. Keep suite, case
   and run names stable for Grafana.

Buildkite omits workload stdout, including normal timing summaries. Errors on
stderr and overall job durations remain visible. The full pyperf document goes
to the benchmark runner. Keep measured samples out of source control and PR
descriptions.
