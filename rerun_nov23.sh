#!/usr/bin/env bash
# Full rebuild on the remote for everything changed since commit dc1a201 (2026-11-20): UniMorph fixes, UD table noise
# rows, ExtPos, strict lemmas and lemma inheritance, noun-phrase conjunct and ambiguity filters, cross-validation of
# small trees, swap-label benchmark conditions, benchmark exclusions. Needs the current code on the remote.
# Add a step here whenever a change is logged in the rerun list.
#
# Usage: ./rerun_nov23.sh [from_step]      (run on the remote, e.g. inside tmux/nohup; default from_step 1)
# A stopped run is resumed with the number of the step that stopped. By default step 3 re-extracts and step 6 refits
# everything; to keep what a stopped run of that step already finished, pass the flags empty:
#   CACHE_FLAGS= ./rerun_nov23.sh 3          FIT_FLAGS= ./rerun_nov23.sh 6
# Per-treebank trees are off by default now: FIT_FLAGS="-rf --per_treebank" builds them too.
# Before step 1 the old model scores are copied to output/model_results/scores_prev_nov23.
# Step 5 moves the old pairs, trees and pages to $PREV (default output/prev_nov23); nothing is deleted.
# Scoring (step 9) is only a template: fill in MODELS and uncomment.
set -euo pipefail
cd "$(dirname "$0")"

FROM=${1:-1}
CACHE_FLAGS=${CACHE_FLAGS-"--recache"}
FIT_FLAGS=${FIT_FLAGS-"-rf"}
PREV=${PREV:-output/prev_nov23}
CACHE_LOG=output/logs/cache_error_log.txt
SCORES=output/model_results/scores
SCORES_BACKUP=output/model_results/scores_prev_nov23

step() { (( FROM <= $1 )) || return 1; echo; echo "=== step $1: $2 ($(date '+%F %T'))"; }
die() { echo "$*" >&2; exit 1; }
log_lines() { if [ -f "$CACHE_LOG" ]; then wc -l < "$CACHE_LOG"; else echo 0; fi; }
new_errors() { if (( $(log_lines) > $1 )); then echo "--- new lines in $CACHE_LOG:"; tail -n +"$(($1 + 1))" "$CACHE_LOG"; fi; }

# checks before any long step runs
[[ $FROM =~ ^[1-8]$ ]] || die "from_step must be 1-8"
grep -q "^def fill_tree" src/agreement_trees/extract/process_treebank.py \
  && grep -q "^def swap_label" src/agreement_trees/eval/benchmark.py \
  || die "this checkout does not have the current code (fill_tree, swap_label)"
if (( FROM <= 5 )) && [ -e "$PREV" ]; then die "$PREV exists; move it first (or set PREV)"; fi
if (( FROM <= 7 )) && [ -e output/benchmark ] && [ -e output/benchmark_prev ]; then
  die "output/benchmark_prev exists; move it first (step 7 keeps the old benchmark there)"
fi

# the old model scores, on every run until the copy exists (never overwritten): the first scoring after the rebuild
# drops the scores of pairs no longer in the benchmark from each scores.parquet
if [ -d "$SCORES" ] && [ ! -e "$SCORES_BACKUP" ]; then
  rm -rf "$SCORES_BACKUP.tmp"
  cp -a "$SCORES" "$SCORES_BACKUP.tmp"; mv "$SCORES_BACKUP.tmp" "$SCORES_BACKUP"
  echo "model scores copied to $SCORES_BACKUP"
elif [ -e "$SCORES_BACKUP" ]; then
  echo "keeping the existing score backup $SCORES_BACKUP"
else
  echo "no model scores in $SCORES, nothing to back up"
fi

if step 1 "UniMorph fixes"; then
  # resources/unimorph/changelog.sh skips itself once .changelog_applied exists, so its changed lines are repeated
  # here (all safe to run again).
  um=resources/unimorph
  # Slovak needs the gender column merged into the features; a copy without it is broken and cannot be repaired here
  [ -f "$um/slk/slk" ] && grep -qE ';(MASC|FEM|NEUT)' <(head -n 200000 "$um/slk/slk") \
    || die "$um/slk/slk is missing or has no gender values; copy the fixed file from the local machine ($um/slk/slk)"
  # Swedish: MASC+FEM is common gender
  for f in swe/swe swe/swe.segmentations; do
    sed -E "s/MASC\+FEM/COMN/" "$um/$f" > "$um/$f.tmp"; mv "$um/$f.tmp" "$um/$f"
  done
  # French and Korean: these removals matched no tab under GNU grep
  for lemma in avoyr aveir savir saveir reçoivre estre mectre; do
    awk -F'\t' -v l="$lemma" '$1 != l' "$um/fra/fra" > "$um/fra/fra.tmp"; mv "$um/fra/fra.tmp" "$um/fra/fra"
  done
  awk -F'\t' '$1 != "estre"' "$um/fra/fra.segmentations" > "$um/fra/fra.segmentations.tmp"
  mv "$um/fra/fra.segmentations.tmp" "$um/fra/fra.segmentations"
  grep -vE $'^[^\t]+\t[^\t]+\t$' "$um/kor/kor" > "$um/kor/kor.tmp"; mv "$um/kor/kor.tmp" "$um/kor/kor"
fi

if step 2 "treebank pickles and lexicon tables"; then
  # UD tables first, since um2ud.py reads values from them. The noise_rows column counts the dropped rows.
  python3 scripts/data_caching/pickle_treebanks.py
  python3 scripts/data_caching/ud_tables.py
  python3 scripts/data_caching/um2ud.py
fi

if step 3 "extraction caches"; then
  # verb families and noun phrases (noun phrases capped at 10k sentences per treebank, agreement_config.json)
  before=$(log_lines)
  (cd scripts/agreement_trees && python3 cache_treebank_features.py $CACHE_FLAGS)
  new_errors "$before"
fi

if step 4 "agreement scan"; then
  (cd scripts/agreement_trees && python3 find_agreement_candidates.py)
fi

if step 5 "move old outputs to $PREV"; then
  # stale pairs and pages of languages that no longer qualify would otherwise stay in the benchmark and the indexes.
  # html/ is incomplete from here until step 8.
  mkdir -p "$PREV"
  for d in minimal_pairs decision_trees diagnostics; do
    if [ -d "output/$d" ]; then mv "output/$d" "$PREV/$d"; fi
  done
  if [ -d html/decision_trees ]; then mv html/decision_trees "$PREV/html_decision_trees"; fi
fi

if step 6 "trees, minimal pairs, pages"; then
  # stops here if a target fails (listed at the end); resume with FIT_FLAGS= ./rerun_nov23.sh 6, or go on with 7
  before=$(log_lines)
  (cd scripts/agreement_trees && python3 fit_all.py $FIT_FLAGS) \
    || { new_errors "$before"; die "step 6: fit_all.py failed (failed targets are listed above)"; }
  new_errors "$before"
fi

if step 7 "benchmark"; then
  # noun-phrase conditions are reinflected role + feature (ADJ_Gender, ...), source_target holds the pair-file name;
  # pair_id hashes the pair-file name as before. The old benchmark moves to output/benchmark_prev on success.
  python3 scripts/benchmark/build_benchmark.py --keep_prev
fi

if step 8 "benchmark checks, overview and benchmark pages"; then
  # no_swap_kind must be 0, and every noun-phrase phenomenon a ROLE_Feature label; pair ids that survive from the
  # previous benchmark keep their scores.
  python3 - <<'PY'
import glob, json, os
import pandas as pd

read = lambda d, cols: pd.concat([pd.read_parquet(f, columns=cols) for f in glob.glob(d + "/*.parquet")])
print("cleaning:", json.load(open("output/benchmark/manifest.json"))["cleaning"])
ph = read("output/benchmark", ["phenomenon", "source_target"])
print(ph[ph.source_target.str.contains("-")].groupby("phenomenon").source_target.agg(lambda x: sorted(set(x))).to_string())
if os.path.isdir("output/benchmark_prev"):
    old = set(read("output/benchmark_prev", ["pair_id"]).pair_id)
    new = set(read("output/benchmark", ["pair_id"]).pair_id)
    print(f"{len(new & old)} of {len(new)} pairs were in the previous benchmark, {len(new - old)} are new")
PY
  bash scripts/overview/run_all.sh
fi

echo
echo "=== done ($(date '+%F %T')). Check $CACHE_LOG for failed languages before scoring."

# 9. Scoring: a stored score counts for the same pair_id and sentence text, so only new or changed pairs are scored
#    (all languages) and scores of pairs no longer in the benchmark are dropped (no --rescore). eval_model.py also
#    relabels the stored scores' phenomenon to the new conditions. One call per model and dtype, as in eval.sh.
# MODELS=("org/model-a" "org/model-b")
# for m in "${MODELS[@]}"; do WAIT=1 ./eval.sh "$m" 0; done

# Locally afterwards: ./sync_and_refresh.sh. scripts/benchmark/analysis and plots still group on the old
# phenomenon names (R/Python); map them to the new labels (or to source_target) before trusting the output.
