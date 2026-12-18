import hashlib
import os

import pandas as pd
from lm_eval.api.instance import Instance


def text_hash(sen: str, wrong_sen: str) -> str:
    return hashlib.sha1(f"{sen}\n{wrong_sen}".encode("utf-8")).hexdigest()[:12]


def load_tokenizer(model: str):
    """AutoTokenizer, falling back to the plain tokenizer.json when the model's tokenizer class fails to build
    (transformers 5 AlbertTokenizer on Goldfish models, whose [CLS]/[SEP] are added tokens)."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    try:
        return AutoTokenizer.from_pretrained(model)
    except TypeError:
        return PreTrainedTokenizerFast.from_pretrained(model)


def load_pretrained(model: str, dtype: str, device: str, parallelize: bool = False):
    """The model name for HFLM, or a loaded model when its config has no AutoModelForCausalLM class (multimodal
    checkpoints such as Apertus 1.5), which is loaded as a multimodal LM instead. parallelize: split the layers
    over all visible GPUs (never into CPU memory, see require_gpu_only) instead of putting the model on `device`."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model)
    if type(config) in AutoModelForCausalLM._model_mapping:
        return model
    import torch
    from transformers import AutoModelForMultimodalLM

    # follow the text model's tying setting: HFLM calls tie_weights(), which otherwise uses a missing top-level key's default (True)
    text_config = config.get_text_config(decoder=True)
    if text_config is not config and hasattr(text_config, "tie_word_embeddings"):
        config.tie_word_embeddings = text_config.tie_word_embeddings
    max_memory = None
    if parallelize:
        from accelerate.utils import get_max_memory

        # without a "cpu" budget, what the GPUs can't hold is mapped to "disk" and not read into RAM
        max_memory = get_max_memory()
        max_memory.pop("cpu", None)
    return AutoModelForMultimodalLM.from_pretrained(model, config=config, dtype=getattr(torch, dtype),
                                                    device_map="auto" if parallelize else {"": device},
                                                    max_memory=max_memory).eval()


def require_gpu_only(model):
    """Raise if the model's device map placed any module on the CPU or disk."""
    offloaded = [name for name, device in getattr(model, "hf_device_map", {}).items() if device in ("cpu", "disk")]
    if offloaded:
        raise RuntimeError(f"{len(offloaded)} modules don't fit on the visible GPUs and were placed on CPU or disk "
                           f"(e.g. {', '.join(offloaded[:3])}); use more GPUs")


CHAT_MODES = ("default", "nosys", "assistant")
_PLACEHOLDER = ""


def chat_prefix(tokenizer, mode: str) -> str:
    """The chat template's text up to where a user message's content starts, so the sentence is scored as the user's
    message. mode "default": the template as it is, including any system prompt it adds on its own; "nosys": after an
    empty system message, which keeps templates from adding their default system prompt (falls back to the plain user
    turn when the template rejects a system message).
    mode "assistant": instead, the text up to where the reply to an empty user message starts, with thinking switched
    off where the template has that switch, so the sentence is scored as the model's reply."""
    if mode not in CHAT_MODES:
        raise ValueError(f"chat mode must be one of {CHAT_MODES}, not {mode!r}")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("the tokenizer has no chat template")
    if mode == "assistant":
        return tokenizer.apply_chat_template([{"role": "user", "content": ""}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    user = [{"role": "user", "content": _PLACEHOLDER}]
    messages = user
    if mode == "nosys":
        try:
            tokenizer.apply_chat_template([{"role": "system", "content": ""}] + user, tokenize=False)
            messages = [{"role": "system", "content": ""}] + user
        except Exception as e:
            print(f"NOTE: the chat template rejects a system message ({type(e).__name__}: {e}); using the plain user turn")
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    if text.count(_PLACEHOLDER) != 1:
        raise ValueError(f"cannot find where the user message starts in the chat template output: {text!r}")
    return text[:text.index(_PLACEHOLDER)]


def score_sentences(lm, sentences: list[str], context: str = "") -> dict[str, float]:
    """Log-probability of each unique sentence given only BOS (context "") or given a chat prefix, via the batched
    loglikelihood of an lm-eval HFLM (the batch size is picked by its autobatching). The chat prefix is tokenized as
    rendered (no special tokens added) and the sentence on its own, as after BOS."""
    unique = list(dict.fromkeys(sentences))
    context_enc = lm.tokenizer.encode(context, add_special_tokens=False) if context else []
    too_long = (sum(len(context_enc) + len(lm.tok_encode(sen)) >= lm.max_length for sen in unique)
                if hasattr(lm, "tok_encode") else 0)
    if too_long:
        print(f"WARNING: {too_long} sentences reach the model's context length ({lm.max_length} tokens) and are truncated")
    if context:
        requests = [((context, sen), context_enc, lm.tokenizer.encode(sen, add_special_tokens=False)) for sen in unique]
        results = lm._loglikelihood_tokens(requests, disable_tqdm=True)
    else:
        requests = [Instance(request_type="loglikelihood", doc={}, arguments=("", sen), idx=0) for sen in unique]
        results = lm.loglikelihood(requests, disable_tqdm=True)
    return dict(zip(unique, (logprob for logprob, _ in results)))


def score_pairs(lm, pairs: pd.DataFrame, context: str = "") -> pd.DataFrame:
    """pair_id, lang, phenomenon, text_hash (of the two sentences scored), both log-probabilities and their delta (sen - wrong_sen)."""
    logprobs = score_sentences(lm, pairs["sen"].tolist() + pairs["wrong_sen"].tolist(), context)
    scores = pairs[["pair_id", "lang", "phenomenon"]].copy()
    scores["text_hash"] = [text_hash(s, w) for s, w in zip(pairs["sen"], pairs["wrong_sen"])]
    scores["sen_logprob"] = pairs["sen"].map(logprobs)
    scores["wrong_logprob"] = pairs["wrong_sen"].map(logprobs)
    scores["delta"] = scores["sen_logprob"] - scores["wrong_logprob"]
    return scores


def accuracy(scored: pd.DataFrame, by=("lang", "phenomenon")) -> pd.DataFrame:
    """Share of pairs with delta > 0 (ties count as wrong) per group, with the pair count."""
    return (
        scored.assign(correct=scored["delta"] > 0)
        .groupby(list(by))
        .agg(accuracy=("correct", "mean"), n=("correct", "size"))
        .reset_index()
    )


def add_macro(acc: pd.DataFrame) -> pd.DataFrame:
    """The lang x phenomenon table plus a (lang, ALL) row per language (unweighted mean over its phenomena) and one
    (ALL, ALL) row (unweighted mean over the languages' rows); n is the pair count summed over the rows' cells."""
    per_lang = (acc.groupby("lang").agg(accuracy=("accuracy", "mean"), n=("n", "sum")).reset_index()
                .assign(phenomenon="ALL"))
    overall = pd.DataFrame({"lang": ["ALL"], "phenomenon": ["ALL"], "accuracy": [per_lang["accuracy"].mean()],
                            "n": [per_lang["n"].sum()]})
    return pd.concat([acc, per_lang[acc.columns], overall[acc.columns]], ignore_index=True)


STORED_COLUMNS = ["pair_id", "lang", "phenomenon", "text_hash", "sen_logprob", "wrong_logprob", "delta"]


def _read_scores(path, empty: pd.DataFrame) -> pd.DataFrame:
    """The stored scores at `path`, or `empty` when there are none or the file lacks a current column (an older
    format): those pairs are then scored again and the file is replaced."""
    if not os.path.exists(path):
        return empty
    stored = pd.read_parquet(path)
    if not set(STORED_COLUMNS) <= set(stored.columns):
        print(f"NOTE: {path} is in an older format (missing {sorted(set(STORED_COLUMNS) - set(stored.columns))}); "
              f"its {len(stored)} scores are discarded and the pairs scored again")
        return empty
    return stored


def evaluate(model: str, pairs: pd.DataFrame, results_dir, dtype="float32", device="cuda", batch_size="auto:8",
             max_batch_size=1024, lm=None, rescore=False, softmax_dtype="float32", benchmark_ids=None,
             parallelize=False, chat=None, phenomena=None, prefix_token=None):
    """Score the pairs not yet in <results_dir>/<model>__<dtype>[__softmax_<dtype>][__chat|__chat_nosys|__assistant]/scores.parquet
    with an lm-eval HFLM
    and write the scores and accuracy.csv there. accuracy.csv covers every stored score of a benchmark pair, not only
    the pairs given here (lang x phenomenon cells, a (lang, ALL) macro row per language, an (ALL, ALL) macro row); it
    is overwritten on every run. A stored score counts only for the same pair_id and the same
    two sentences (text_hash); the scores are saved after each language. lm: an already loaded model (tests).
    rescore: score every given pair again. The new scores go to scores.rescore.parquet (saved after each language), so
    an interrupted rescore leaves scores.parquet untouched and the next --rescore picks up where it stopped; when it
    completes they replace the old scores and the staging file is removed.
    benchmark_ids: the pair_ids of the whole current benchmark; stored scores of other pairs are dropped from
    scores.parquet (None keeps them).
    phenomena: {pair_id: phenomenon} of the whole current benchmark; stored scores take the phenomenon named here, so a
    renamed condition needs no rescoring (pair_ids and sentences are what a stored score is tied to).
    parallelize: split one model over all visible GPUs (for models too big for one).
    chat: None scores each sentence after BOS; "default" or "nosys" scores it as the user's message in the model's
    chat template, "assistant" as the model's reply (see chat_prefix).
    prefix_token: with chat=None, the token put before each sentence instead of lm-eval's choice (BOS, else EOS).
    The folder name does not record it.
    Returns (stored scores of the benchmark pairs, accuracy table, output dir)."""
    if prefix_token is not None and chat is not None:
        raise ValueError("prefix_token cannot be combined with chat, which has its own prefix")
    suffix = "" if softmax_dtype == "float32" else f"__softmax_{softmax_dtype}"
    if chat is not None:
        if chat not in CHAT_MODES:
            raise ValueError(f"chat must be None or one of {CHAT_MODES}, not {chat!r}")
        suffix += {"default": "__chat", "nosys": "__chat_nosys", "assistant": "__assistant"}[chat]
    out_dir = os.path.join(results_dir, f"{model.replace('/', '__')}__{dtype}{suffix}")
    os.makedirs(out_dir, exist_ok=True)
    scores_path = os.path.join(out_dir, "scores.parquet")
    staging_path = os.path.join(out_dir, "scores.rescore.parquet")
    empty = pd.DataFrame(columns=STORED_COLUMNS)
    old = _read_scores(scores_path, empty)
    staged = _read_scores(staging_path, empty) if rescore else empty
    if benchmark_ids is not None:
        keep = old["pair_id"].isin(set(benchmark_ids))
        if not keep.all():
            print(f"dropping {int((~keep).sum())} stored scores of pairs no longer in the benchmark")
            old = old[keep].reset_index(drop=True)
            old.to_parquet(scores_path, index=False)
        staged = staged[staged["pair_id"].isin(set(benchmark_ids))].reset_index(drop=True)
    if phenomena is not None:
        renamed = old["pair_id"].map(phenomena).fillna(old["phenomenon"])
        if len(old) and (renamed != old["phenomenon"]).any():
            print(f"relabelling the phenomenon of {int((renamed != old['phenomenon']).sum())} stored scores")
            old = old.assign(phenomenon=renamed)
            old.to_parquet(scores_path, index=False)
        staged = staged.assign(phenomenon=staged["pair_id"].map(phenomena).fillna(staged["phenomenon"]))
    if not rescore and os.path.exists(staging_path):
        print(f"NOTE: an unfinished rescore is stored in {staging_path}; run with --rescore to finish it")
    current = pairs.assign(text_hash=[text_hash(s, w) for s, w in zip(pairs["sen"], pairs["wrong_sen"])])
    done = set(zip(staged["pair_id"], staged["text_hash"])) if rescore else set(zip(old["pair_id"], old["text_hash"]))
    todo = current[[key not in done for key in zip(current["pair_id"], current["text_hash"])]]
    print(f"{len(todo)} of {len(pairs)} pairs not scored yet")

    if len(todo):
        if lm is None:
            from lm_eval.models.huggingface import HFLM

            pretrained = load_pretrained(model, dtype, device, parallelize)
            lm = HFLM(pretrained=pretrained, tokenizer=load_tokenizer(model),
                      batch_size=batch_size, max_batch_size=max_batch_size, dtype=dtype, device=device,
                      softmax_dtype=softmax_dtype, parallelize=parallelize and isinstance(pretrained, str))
            if parallelize:
                require_gpu_only(lm.model)
        if prefix_token is not None:
            token_id = lm.tokenizer.convert_tokens_to_ids(prefix_token)
            if token_id is None or lm.tokenizer.convert_ids_to_tokens(token_id) != prefix_token:
                raise ValueError(f"the tokenizer has no token {prefix_token!r}")
            lm.custom_prefix_token_id = token_id
            print(f"prefix token: {prefix_token!r} (id {lm.prefix_token_id})")
        context = chat_prefix(lm.tokenizer, chat) if chat is not None else ""
        if context:
            print(f"chat prefix ({chat}): {context!r}")
        target = staged[~staged["pair_id"].isin(todo["pair_id"])] if rescore else old[~old["pair_id"].isin(todo["pair_id"])]
        for lang, chunk in todo.groupby("lang", sort=True):
            target = pd.concat([target, score_pairs(lm, chunk, context)], ignore_index=True)
            target.to_parquet(staging_path if rescore else scores_path, index=False)
            print(f"{lang}: {len(chunk)} pairs scored", flush=True)
        if rescore:
            staged = target
        else:
            old = target
    if rescore:
        old = pd.concat([old[~old["pair_id"].isin(staged["pair_id"])], staged], ignore_index=True)
        old.to_parquet(scores_path, index=False)
        if os.path.exists(staging_path):
            os.remove(staging_path)

    scored = old if benchmark_ids is None else old[old["pair_id"].isin(set(benchmark_ids))]
    ties = float((scored["delta"] == 0).mean())
    if ties > 0.005:
        print(f"WARNING: {ties:.1%} of the pairs have exactly equal scores; the dtype ({dtype}) is probably too coarse")
    acc = add_macro(accuracy(scored))
    acc.to_csv(os.path.join(out_dir, "accuracy.csv"), index=False)
    return scored, acc, out_dir
