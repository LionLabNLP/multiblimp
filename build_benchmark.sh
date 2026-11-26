#!/usr/bin/env bash
# Pairs -> benchmark: run after setup.sh and cache_data.sh.
set -euo pipefail
cd "$(dirname "$0")"

# Decision trees, minimal pairs and pages for every scanned target (finished languages are skipped), then the indexes
(cd scripts/agreement_trees && python3 fit_all.py)

# Benchmark sample from the pairs (replaces output/benchmark on success, old one kept as output/benchmark_prev)
python3 scripts/benchmark/build_benchmark.py

# Overview indexes, dataset overview and the benchmark page
bash scripts/overview/run_all.sh
