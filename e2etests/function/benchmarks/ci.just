function-deploy environment:
    .buildkite/run-benchmark.sh --environment {{quote(environment)}} \
      --suite "Function Deployment Benchmarks" --case function-deploy \
      --tags sandbox,compute,function,deploy \
      -- uv run python -m e2etests.function.benchmarks.deploy --trials 3
