"""Choose a fixed number of pairs per language from its correct_swaps tables, balanced across conditions.

Every condition (verb families, noun-phrase role pairs) contributes its share of the sample, and within a condition pairs are drawn greedily so that the balance features stay flat.
Reading and writing the tables is agreement_trees.eval.benchmark's job; this module only chooses rows."""
import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

N_ITEMS = 2000
LEMMA_CAP = 0.01
MAX_TOKENS = 100   # a pair whose sentence has more tokens is never drawn
MIN_PAIRS = 10   # a language with fewer pairs in total is left out of the benchmark
DISTANCE_BINS = (1, 2, 4, 8)   # upper bounds of the bins 1, 2, 3-4, 5-8; larger distances share the last bin
LENGTH_BINS = (40, 80, 140, 240)   # upper bounds, in characters of the written sentence, of the bins up to 40, 41-80, 81-140, 141-240; longer ones share the last bin

ATTRACTOR_COUNTS = ("attractors_congruent", "attractors_weakly_congruent", "attractors_incongruent")   # slot counts per bucket
ATTRACTOR_CLASSES = ("none", "congruent", "weakly_congruent", "incongruent")   # columns attractor_<class>, each binary
CATEGORICAL = ("feature_vals", "word_order", "swap_kind", "pos_head", "pos_dependent", "distance", "length", "leaf_id", "treebank")
SINGLE_VALUED = tuple(name for name in CATEGORICAL if name not in ("feature_vals", "swap_kind"))   # weighted; the others are handled separately
PASS_THROUGH = ("pair_key", "surface_status")
UNCERTAIN_SURFACE = ("uncontracted_unattested",)   # written form a guess never seen in the treebanks (the wordform_unattested tag)


def wordform_unattested(df: pd.DataFrame) -> pd.Series:
    """Per pair, whether its written form is a guess never seen in the treebanks (surface_status in UNCERTAIN_SURFACE).
    A tag for information only; sampling excludes only the pairs with a spacing artifact."""
    if "surface_status" not in df:
        return pd.Series(False, index=df.index)
    return df["surface_status"].isin(UNCERTAIN_SURFACE)
NO_LEMMA = {"", "_", "_missing"}


@dataclass
class Condition:
    name: str
    roles: tuple
    features: pd.DataFrame = None
    codes: dict = field(default_factory=dict)
    values: np.ndarray = None   # (pairs, alternatives) codes of the swap values a pair counts for, padded with 0
    shares: np.ndarray = None   # their weights per pair: 1 split over the alternatives (0 for padding)
    ambiguous: np.ndarray = None
    blocked: np.ndarray = None   # pairs never drawn: a spacing artifact (components of a span written as separate words) or a sentence over the token limit
    attractor_shares: np.ndarray = None   # (pairs, ATTRACTOR_CLASSES) weights: 1 split over the classes a pair belongs to
    attractor_unclassed: np.ndarray = None   # pairs in no class: their attractor counts are missing (a stale extraction cache)

    def __len__(self):
        return len(self.features)


def condition_roles(cond: str, deprel: str) -> tuple:
    """The two tokens of a pair: head and relation for the verb families, the role pair for noun phrases."""
    return ("head", deprel) if deprel else tuple(cond.split("_")[0].split("-"))


def value_alternatives(feature_vals: str) -> list:
    """The (original -> swapped) values a pair counts for: "Masc|Neut -> Fem" counts for Masc -> Fem and
    Neut -> Fem, one half each; the shares of a pair always sum to 1."""
    old, arrow, new = feature_vals.partition(" -> ")
    if not arrow:
        return [feature_vals]
    return [f"{o} -> {n}" for o in old.split("|") for n in new.split("|")]


def balance_columns(roles: tuple) -> list:
    """The source columns balance_features reads (those a table lacks are skipped)."""
    wanted = ["feature_vals", "leaf_id", "treebank", "sen_str", "sent_id", "tree_idx", "second_chance", "swap_kind",
              *ATTRACTOR_COUNTS, "spacing_artifact", "sen", *PASS_THROUGH]
    for role in roles:
        wanted += [f"{role}_idx", f"{role}_lemma", f"{role}_pos"]
    if _noun_phrase(roles):
        wanted += ["HEAD_idx", "HEAD_pos"]
    return list(dict.fromkeys(wanted))


def _noun_phrase(roles: tuple) -> bool:
    """Whether a pair's roles are a noun-phrase role pair rather than ("head", relation) of a verb family."""
    return roles[0] != "head"


def balance_features(df: pd.DataFrame, roles: tuple, name: str) -> pd.DataFrame:
    """The balance features of one condition's pairs (a frame with balance_columns), one row per pair."""
    role_a, role_b = roles
    n = len(df)

    def column(col, default=None):
        return df[col] if col in df else pd.Series(default, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["feature_vals"] = column("feature_vals", "?").astype(str)
    idx_a, idx_b = (pd.to_numeric(column(f"{r}_idx"), errors="coerce") for r in roles)
    out["swap_kind"] = column("swap_kind", "?").astype(str)
    if _noun_phrase(roles):   # the reinflected token against the noun head, which is never the one reinflected
        swapped = pd.Series(np.nan, index=df.index)
        for role, idx in zip(roles, (idx_a, idx_b)):
            swapped = swapped.mask(out["swap_kind"] == role, idx)
        head = pd.to_numeric(column("HEAD_idx"), errors="coerce")
        out["word_order"] = np.where(swapped.isna() | head.isna(), "?",
                                     np.where(swapped < head, "before_head", "after_head"))
    else:
        out["word_order"] = np.where(idx_a < idx_b, "a_first", "b_first")
    gap = (idx_a - idx_b).abs()
    out["distance"] = np.digitize(gap.fillna(DISTANCE_BINS[-1] + 1), DISTANCE_BINS, right=True)
    chars = df["sen_str"].astype(str).str.len() if "sen_str" in df else pd.Series(0, index=df.index)
    out["length"] = np.digitize(chars, LENGTH_BINS, right=True)
    out["pos_a"] = column(f"{role_a}_pos", role_a).astype(str)
    out["pos_b"] = column(f"{role_b}_pos", role_b).astype(str)
    # the tags the sampling balances: head and dependent of a verb family, only the noun head of a noun phrase
    out["pos_head"] = column("HEAD_pos", "?").astype(str) if _noun_phrase(roles) else out["pos_a"]
    out["pos_dependent"] = "–" if _noun_phrase(roles) else out["pos_b"]
    out["leaf_id"] = column("leaf_id", -1).fillna(-1).astype(int).astype(str)
    out["treebank"] = column("treebank", "?").astype(str)
    out["n_tokens"] = df["sen"].map(len).to_numpy() if "sen" in df else 0
    # attractor classes, binary and not exclusive: a pair belongs to every class it has an attractor of, and to none when
    # nothing carrying the feature sits between the two tokens. Missing counts (an extraction cache from before the
    # attractor slots) leave a pair in no class.
    counts = {name: pd.to_numeric(column(f"attractors_{name}"), errors="coerce").astype(float)
              for name in ("congruent", "weakly_congruent", "incongruent")}
    known = pd.concat(counts.values(), axis=1).notna().all(axis=1)
    out["attractor_none"] = known & (sum(c.fillna(0) for c in counts.values()) == 0)
    for name, count in counts.items():
        out[f"attractor_{name}"] = known & (count > 0)
    for key, role in (("lemma_a", role_a), ("lemma_b", role_b)):
        lemma = column(f"{role}_lemma", "").astype(object).fillna("").astype(str).str.lower()
        out[key] = lemma.where(~lemma.isin(NO_LEMMA), "")
    if "sen_str" in df:
        out["sentence"] = df["sen_str"].astype(str)
    elif "sent_id" in df:
        out["sentence"] = column("treebank", "").astype(str) + "/" + df["sent_id"].astype(str)
    else:
        out["sentence"] = [f"{name}/{i}" for i in range(n)]
    out["second_chance"] = column("second_chance", False).fillna(False).astype(bool)
    for col in PASS_THROUGH:
        if col in df:
            out[col] = df[col]
    out["wordform_unattested"] = wordform_unattested(out)
    out["spacing_artifact"] = column("spacing_artifact", False).fillna(False).astype(bool)
    return out


def _codes(values: pd.Series, vocabulary: dict = None):
    """Integer codes for `values`; with a vocabulary (shared across conditions) unseen values are added to it."""
    if vocabulary is None:
        codes, _ = pd.factorize(values)
        return codes.astype(np.int64)
    return np.fromiter((vocabulary.setdefault(v, len(vocabulary)) for v in values), dtype=np.int64, count=len(values))


def _encode_values(cond: Condition):
    vocabulary = {}
    alternatives = [value_alternatives(text) for text in cond.features["feature_vals"]]
    width = max(map(len, alternatives), default=1)
    cond.values = np.zeros((len(alternatives), width), dtype=np.int64)
    cond.shares = np.zeros((len(alternatives), width))
    for i, alts in enumerate(alternatives):
        for j, alt in enumerate(alts):
            cond.values[i, j] = vocabulary.setdefault(alt, len(vocabulary))
        cond.shares[i, :len(alts)] = 1 / len(alts)
    cond.ambiguous = cond.features["feature_vals"].str.contains("|", regex=False).to_numpy()
    return len(vocabulary)


def encode(conditions: list, max_tokens: int = MAX_TOKENS):
    """Integer-code the balance features; lemmas and sentences share one code space across the conditions."""
    lemmas, sentences = {"": 0}, {}
    for cond in conditions:
        f = cond.features
        cond.codes = {name: _codes(f[name]) for name in (*SINGLE_VALUED, "swap_kind")}
        cond.codes["lemma_a"] = _codes(f["lemma_a"], lemmas)
        cond.codes["lemma_b"] = _codes(f["lemma_b"], lemmas)
        cond.codes["sentence"] = _codes(f["sentence"], sentences)
        cond.blocked = f["spacing_artifact"].to_numpy(dtype=bool) | (f["n_tokens"].to_numpy() > max_tokens)
        classes = np.column_stack([f[f"attractor_{name}"].to_numpy(dtype=float) for name in ATTRACTOR_CLASSES])
        cond.attractor_shares = classes / np.maximum(classes.sum(axis=1, keepdims=True), 1)
        cond.attractor_unclassed = classes.sum(axis=1) == 0
    return len(lemmas), len(sentences)


def select_pairs(conditions: list, n_items: int, lemma_cap: float, rng: np.random.Generator, max_tokens: int = MAX_TOKENS):
    """{condition name: sorted row positions}, plus how far the limits had to be relaxed.

    Conditions are served round-robin (the one with the fewest pairs so far goes next, so the shares stay equal
    and a small condition simply runs out). Within a condition, a pair is drawn with probability proportional to the
    product over the balance features of 1 / (1 + times that feature value is already in the sample). Pairs with
    an ambiguous swap value (feature_vals like "Masc|Neut -> Fem") are drawn only once the condition has no other
    eligible pair; they count fractionally for each of their values. Of the pairs left, only those whose reinflected
    token (swap_kind) has been picked least so far are drawn from, so the two sides of a noun-phrase pair of two
    dependents stay even as far as the data allows.
    The attractor classes are binary and a pair can have several; it counts fractionally for each of its classes, like
    an ambiguous swap value (a pair in no class, because its counts are missing, gets the average attractor penalty of the others). Pairs with a spacing artifact (the swapped sentence spells the components of a span as separate words although one is
    bound, see agreement_trees.eval.surface) and pairs whose sentence has more than `max_tokens` tokens are never drawn. A lemma may appear in at most `lemma_cap` of the sample and a sentence once; if the quota cannot be
    filled, the lemma cap rises by one step at a time, and only then may sentences repeat. A language without enough
    pairs left ends below the quota."""
    n_lemmas, n_sentences = encode(conditions, max_tokens)
    n_values = [_encode_values(c) for c in conditions]
    most_per_sentence = int(sum(np.bincount(c.codes["sentence"], minlength=n_sentences) for c in conditions).max())
    step = max(1, int(np.ceil(lemma_cap * n_items)))
    cap, sentence_limit = step, 1
    lemma_count = np.zeros(n_lemmas, dtype=np.int64)
    sentence_count = np.zeros(n_sentences, dtype=np.int64)
    taken = [np.zeros(len(c), dtype=bool) for c in conditions]
    kind_count = [np.zeros(c.codes["swap_kind"].max() + 1, dtype=np.int64) for c in conditions]
    feature_count = [{name: np.zeros(c.codes[name].max() + 1, dtype=np.int64) for name in SINGLE_VALUED}
                     for c in conditions]
    value_count = [np.zeros(n) for n in n_values]
    attractor_count = [np.zeros(len(ATTRACTOR_CLASSES)) for _ in conditions]
    selected = np.zeros(len(conditions), dtype=np.int64)
    exhausted = np.zeros(len(conditions), dtype=bool)
    total = 0

    while total < n_items:
        open_conditions = np.flatnonzero(~exhausted)
        if not len(open_conditions):
            if cap < n_items:
                cap += step
            else:
                sentence_limit += 1
                if sentence_limit > most_per_sentence:
                    break
            exhausted[:] = False
            continue
        fewest = selected[open_conditions].min()
        c = int(rng.choice(open_conditions[selected[open_conditions] == fewest]))
        cond, codes = conditions[c], conditions[c].codes
        la, lb, sent = codes["lemma_a"], codes["lemma_b"], codes["sentence"]
        eligible = ~taken[c] & (sentence_count[sent] < sentence_limit) & ~cond.blocked
        if cap < n_items:
            eligible &= ((lemma_count[la] < cap) | (la == 0)) & ((lemma_count[lb] < cap) | (lb == 0))
        rows = np.flatnonzero(eligible)
        if not len(rows):
            exhausted[c] = True
            continue
        if not cond.ambiguous[rows].all():
            rows = rows[~cond.ambiguous[rows]]
        kinds = codes["swap_kind"][rows]
        rows = rows[kind_count[c][kinds] == kind_count[c][kinds].min()]   # the reinflected side picked least so far
        log_weight = np.zeros(len(rows))
        log_weight -= np.log1p((cond.shares[rows] * value_count[c][cond.values[rows]]).sum(axis=1))
        attractor_penalty = np.log1p(cond.attractor_shares[rows] @ attractor_count[c])
        unclassed = cond.attractor_unclassed[rows]
        if unclassed.any() and not unclassed.all():
            attractor_penalty[unclassed] = attractor_penalty[~unclassed].mean()   # neither favoured nor penalised
        log_weight -= attractor_penalty
        for name in SINGLE_VALUED:
            log_weight -= np.log1p(feature_count[c][name][codes[name][rows]])
        for lemma_codes in (la, lb):
            log_weight -= np.log1p(np.where(lemma_codes[rows] == 0, 0, lemma_count[lemma_codes[rows]]))
        weight = np.exp(log_weight - log_weight.max())
        row = int(rng.choice(rows, p=weight / weight.sum()))

        taken[c][row] = True
        kind_count[c][codes["swap_kind"][row]] += 1
        for name in SINGLE_VALUED:
            feature_count[c][name][codes[name][row]] += 1
        np.add.at(value_count[c], cond.values[row], cond.shares[row])
        attractor_count[c] += cond.attractor_shares[row]
        for lemma in {la[row], lb[row]} - {0}:
            lemma_count[lemma] += 1
        sentence_count[sent[row]] += 1
        selected[c] += 1
        total += 1

    chosen = {cond.name: np.flatnonzero(taken[i]) for i, cond in enumerate(conditions)}
    return chosen, {"lemma_cap_count": int(cap), "sentence_limit": int(sentence_limit)}


def language_seed(lang: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}/{lang}".encode()).digest()[:8], "big")
