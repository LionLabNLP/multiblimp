"""Sample the benchmark from the correct_swaps of the minimal pairs: up to --n_items pairs per language, balanced
across its conditions and over the markers listed in multiblimp.downsample.

Stage 2 of the benchmark: run after the pairs are built (and, for pair directories from before pair creation wrote the
written forms, after validate_surface.py). Writes two files per language: <Language>.parquet (the sentences, the
phenomenon and the balance markers) and features/<Language>.parquet (every column), both keyed by pair_id, plus
meta/<Language>.json (each condition's pipeline meta.json without its HTML examples); manifest.json records the
settings and the counts before and after, stats.json feeds render_page.py.

The benchmark is built in <out_dir>.tmp and replaces <out_dir> only once the build succeeded; the old one is kept as
<out_dir>_prev (one backup; --keep_prev refuses to overwrite it).

Usage (any directory):
  python3 build_benchmark.py --n_items 2000
"""
import argparse
import os
import shutil
import sys

_repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(_repo_root, "src"))

from agreement_trees.eval.benchmark import build_benchmark
from multiblimp.config import OUTPUT_BENCHMARK_DIR, OUTPUT_MINIMAL_PAIRS_DIR
from multiblimp.downsample import LEMMA_CAP, MAX_TOKENS, MIN_PAIRS, N_ITEMS

def check_replaceable(path: str) -> None:
    """Only a missing, empty or benchmark directory may be moved away or deleted."""
    if os.path.exists(path) and not (os.path.isdir(path) and (not os.listdir(path) or
                                     os.path.isfile(os.path.join(path, "manifest.json")))):
        sys.exit(f"{path} is not a benchmark directory (no manifest.json); not replacing it")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs_dir", default=OUTPUT_MINIMAL_PAIRS_DIR)
    parser.add_argument("--out_dir", default=OUTPUT_BENCHMARK_DIR)
    parser.add_argument("--langs", nargs="+", default=None)
    parser.add_argument("--conds", nargs="+", default=None)
    parser.add_argument("--n_items", type=int, default=N_ITEMS, help="pairs per language, across its conditions")
    parser.add_argument("--lemma_cap", type=float, default=LEMMA_CAP, help="largest share of a language's sample one lemma may take")
    parser.add_argument("--min_pairs", type=int, default=MIN_PAIRS, help="leave out languages with fewer pairs in total")
    parser.add_argument("--max_tokens", type=int, default=MAX_TOKENS, help="pairs whose sentence has more tokens are never drawn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no_replace", action="store_true",
                        help="write straight into --out_dir, keeping the files already there")
    parser.add_argument("--keep_prev", action="store_true", help="stop if <out_dir>_prev exists instead of overwriting it")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    tmp_dir, prev_dir = out_dir + ".tmp", out_dir + "_prev"
    if not args.no_replace:
        if (args.langs or args.conds) and os.path.exists(out_dir):
            sys.exit(f"--langs/--conds build only part of the benchmark and would replace all of {out_dir}: "
                     f"pass a new --out_dir (or --no_replace)")
        check_replaceable(out_dir)
        check_replaceable(prev_dir)
        if args.keep_prev and os.path.exists(out_dir) and os.path.exists(prev_dir):
            sys.exit(f"{prev_dir} exists; move it first (--keep_prev)")
        shutil.rmtree(tmp_dir, ignore_errors=True)   # partial output of an earlier failed build

    build_dir = out_dir if args.no_replace else tmp_dir
    manifest = build_benchmark(args.pairs_dir, build_dir, args.langs, args.conds, args.n_items, args.lemma_cap, args.seed,
                               args.min_pairs, args.max_tokens)
    if not args.no_replace:
        if not manifest["n_pairs"]:
            sys.exit(f"no pairs sampled; {out_dir} is unchanged")
        if os.path.exists(out_dir):
            shutil.rmtree(prev_dir, ignore_errors=True)
            os.rename(out_dir, prev_dir)
            print(f"previous benchmark moved to {prev_dir}")
        os.rename(tmp_dir, out_dir)
    print(f"benchmark written to {out_dir}")
