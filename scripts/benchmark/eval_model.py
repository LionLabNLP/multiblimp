"""Score the benchmark pairs with a HuggingFace LM (lm-eval HFLM, autobatching).

Stage 4 of the benchmark: run after build_benchmark.py. Writes <results_dir>/<model>__<dtype>/scores.parquet
(the folder gets a __softmax_<dtype> suffix when --softmax_dtype is not float32; columns pair_id, lang, phenomenon,
text_hash, sen_logprob, wrong_logprob, delta; pairs already in it are not rescored, stored pairs no longer in the
benchmark are dropped, --rescore scores them again and can be resumed after an interruption) and accuracy.csv
(share of delta > 0 per lang x phenomenon over all stored scores, not only the pairs of this run, plus unweighted
macro rows: (lang, ALL) per language and (ALL, ALL) overall). Both files are overwritten.
--chat default|nosys scores each sentence as the user's message in the model's chat template (with the template's own
system prompt, or after an empty system message) instead of after BOS; only the sentence's tokens are scored, not the
end-of-turn marker. The folder gets a __chat or __chat_nosys suffix.
--chat assistant scores it as the model's reply to an empty user message (thinking off); suffix __assistant.

Usage (any directory):
  python3 eval_model.py --model Qwen/Qwen3-0.6B --device mps --langs French
"""
import argparse
import logging
import os
import sys

_repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(_repo_root, "src"))

from agreement_trees.eval.benchmark import cap_per_cond, load_benchmark
from agreement_trees.eval.score import CHAT_MODES, evaluate
from multiblimp.config import OUTPUT_BENCHMARK_DIR, OUTPUT_MODEL_SCORES_DIR

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--bench_dir", default=OUTPUT_BENCHMARK_DIR, help="build_benchmark.py output")
    parser.add_argument("--results_dir", default=OUTPUT_MODEL_SCORES_DIR)
    parser.add_argument("--langs", nargs="+", default=None)
    parser.add_argument("--phenomena", nargs="+", default=None, help="e.g. svNa spGa")
    parser.add_argument("--max_per_cond", type=int, default=0, help="extra cap per lang x phenomenon for quick tests; 0 = all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rescore", action="store_true", help="score the pairs again even if they have scores; resumable")
    parser.add_argument("--batch_size", default="auto:8")
    parser.add_argument("--max_batch_size", type=int, default=1024)
    parser.add_argument("--dtype", default="float32", help="bfloat16 weights flip about 2%% of the verdicts against float32 (Qwen3-0.6B); with --softmax_dtype bfloat16 it also gives ties")
    parser.add_argument("--softmax_dtype", default="float32", help="dtype of the log-softmax over the vocabulary")
    parser.add_argument("--device", default="cuda", help="cuda, mps or cpu")
    parser.add_argument("--parallelize", action="store_true", help="split the model over all visible GPUs (e.g. ./eval.sh <model> 0,1 --parallelize); slower than one GPU, only for models too big for one")
    parser.add_argument("--chat", choices=CHAT_MODES, default=None,
                        help="score sentences inside the chat template. As the user's message: default = with the template's own system prompt, nosys = after an empty system message. assistant = as the reply to an empty user message")
    parser.add_argument("--prefix_token", default=None,
                        help="token put before each sentence instead of BOS (else EOS), e.g. '<|im_end|>'; not with --chat")
    parser.add_argument("--hf_token", default="hf_token.txt", help="File containing an HF token")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, force=True)
    if os.path.exists(args.hf_token):
        with open(args.hf_token) as f:
            os.environ["HF_TOKEN"] = f.read().strip()

    whole = load_benchmark(args.bench_dir, columns=["pair_id", "phenomenon"])
    benchmark_ids = set(whole["pair_id"])
    phenomena = dict(zip(whole["pair_id"], whole["phenomenon"]))
    pairs = load_benchmark(args.bench_dir, args.langs, args.phenomena)
    if args.max_per_cond:
        pairs = cap_per_cond(pairs, args.max_per_cond, args.seed)

    scored, acc, out_dir = evaluate(args.model, pairs, args.results_dir, args.dtype, args.device,
                                    args.batch_size, args.max_batch_size, rescore=args.rescore, softmax_dtype=args.softmax_dtype,
                                    benchmark_ids=benchmark_ids, parallelize=args.parallelize, chat=args.chat, phenomena=phenomena,
                                    prefix_token=args.prefix_token)
    print(acc.to_string(index=False))
    macro = acc[(acc["lang"] == "ALL") & (acc["phenomenon"] == "ALL")]["accuracy"].iloc[0]
    print(f"Macro accuracy (mean over languages, as the (ALL, ALL) row): {macro:.3f}")
    print(f"Micro accuracy (all {len(scored)} stored pairs): {(scored['delta'] > 0).mean():.3f}  ({out_dir})")
