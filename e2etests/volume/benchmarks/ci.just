fio environment:
    .buildkite/run-benchmark.sh --environment {{quote(environment)}} \
      --suite "Sandbox Volume FIO Benchmarks" --case volume-fio \
      --tags "sandbox,volume,fio" \
      -- uv run python -m e2etests.volume.benchmarks.cases.fio \
        --provider chalk

model-load environment:
    .buildkite/run-benchmark.sh --environment {{quote(environment)}} \
      --suite "Sandbox Volume Model Load Benchmarks" --case volume-model-load \
      --tags "sandbox,volume,fio,model-load" \
      -- uv run python -m e2etests.volume.benchmarks.cases.model_load \
        --shards 4 \
        --shard-size 256M \
        --block-size 16M \
        --jobs 1,4 \
        --cpu 2 \
        --memory 4Gi

model-download environment:
    .buildkite/run-benchmark.sh --environment {{quote(environment)}} \
      --suite "Sandbox Volume Model Download Benchmarks" --case volume-model-download \
      --tags "sandbox,volume,model-download" \
      -- uv run python -m e2etests.volume.benchmarks.cases.model_download \
        --large-shard-mib 1024 \
        --small-shard-mib 35 \
        --extent-mib 4 \
        --cpu 2 \
        --memory 4Gi

git-repo environment:
    .buildkite/run-benchmark.sh --environment {{quote(environment)}} \
      --suite "Sandbox Volume Git Repo Benchmarks" --case volume-git-repo \
      --tags "sandbox,volume,git-repo" \
      -- uv run python -m e2etests.volume.benchmarks.cases.git_repo \
        --repo-url https://github.com/vllm-project/vllm.git \
        --repo-ref 2cf0a6915ce544dc493a0990f2ea38d81601128a \
        --cpu 2 \
        --memory 4Gi \
        --timeout-secs 2700

api-throughput environment:
    .buildkite/run-benchmark.sh --environment {{quote(environment)}} \
      --suite "Sandbox Volume API Throughput Benchmarks" --case volume-api-throughput \
      --tags "sandbox,volume,api-throughput" \
      -- uv run python -m e2etests.volume.benchmarks.cases.api_throughput \
        --volumes 10000 \
        --files 5000 \
        --file-bytes 1 \
        --concurrency 32
