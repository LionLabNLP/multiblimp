import functools
import os
import pickle
import re
from glob import glob
import urllib.request
from pathlib import Path

from conllu import parse_incr
from indic_transliteration.sanscript import IAST, DEVANAGARI, transliterate
from unidecode import unidecode
from bs4 import BeautifulSoup

from .config import RESOURCE_DIR, UD_PATH
from .excluded_treebanks import is_treebank_excluded, is_treebank_row_excluded, split_treebank_folder
from .script_log import append_log
from .validation import dropped_sentence_lines, sentence_start_lines
from .languages import FLATTEN_SPAN_LANGS, HIEROGLYPH_LANGS, hiero_signs, sent_id_prefix_keep
from .span_flatten import flatten_spans

_SENT_ID_PREFIX_RE = re.compile(r"^[a-z]+")
BLOCKED_FEATURES = {"ExtPos"}   # removed from every token on load


def drop_blocked_features(treebank):
    for tree in treebank:
        for tok in tree:
            feats = tok.get("feats")
            if feats and not BLOCKED_FEATURES.isdisjoint(feats):
                tok["feats"] = {f: v for f, v in feats.items() if f not in BLOCKED_FEATURES} or None
    return treebank


def has_typo(item):
    is_reparandum = item["deprel"] == "reparandum"

    feats = item.get("feats") or {}
    feats_has_typo = feats.get("Typo", "No") == "Yes"
    feats_has_style = "Style" in feats
    feats_has_foreign = "Foreign" in feats

    misc = item.get("misc") or {}
    misc_has_correction = any("Correct" in misc_key for misc_key in misc.keys())

    if (
        is_reparandum
        or feats_has_typo
        or feats_has_style
        or feats_has_foreign
        or misc_has_correction
    ):
        return True

    return False


def to_hieroglyphs(treebank):
    """Forms replaced by the signs in MISC Hiero (layout and editorial marks dropped). Sentences with a word
    whose signs are lost, unencoded (UC_No) or not written are left out; punctuation keeps its form."""
    kept = []
    for tree in treebank:
        forms = []
        for tok in tree:
            if tok["upos"] == "PUNCT":
                forms.append(tok["form"])
                continue
            hiero = (tok["misc"] or {}).get("Hiero") or ""
            signs = hiero_signs(hiero)
            if not signs or "UC_No" in hiero:
                break
            forms.append(signs)
        else:
            for tok, form in zip(tree, forms):
                tok["form"] = form
            kept.append(tree)
    return kept


def tree_is_malformed(tree):
    for item in tree:
        if has_typo(item):
            return True

    if all(item["form"] == "_" for item in tree):
        return True

    return False


def _flagged_sentences(trees, filename: str, dropped_lines: set[int]) -> list[bool]:
    """Which parsed trees of the file are sentences the validator flagged (their first token line is in
    dropped_lines). Matched by position in the file; if the parser and the line scan disagree on the number
    of sentences, by sent_id instead."""
    if not dropped_lines:
        return [False] * len(trees)
    starts = sentence_start_lines(filename)
    if len(starts) == len(trees):
        return [start in dropped_lines for start in starts]
    rel_path = "/".join(filename.split("/")[-2:])
    append_log("validation_filter_fallback", f"{rel_path}\t{len(starts)} sentences by line scan, {len(trees)} parsed; matched by sent_id")
    index = _index(rel_path)
    flagged = []
    for tree in trees:
        entry = index.get(tree.metadata.get("sent_id"))
        flagged.append(entry is not None and entry[1] in dropped_lines)
    return flagged


def _iter_treebank_dirs(resource_dir: str, ud_dir: str):
    for path in sorted(glob(os.path.join(resource_dir, ud_dir, "UD_*"))):
        if not os.path.isdir(path):
            continue
        folder = os.path.basename(path)
        language, treebank_id = split_treebank_folder(folder)
        yield path, folder, language, treebank_id


def _read_readme(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def _read_genre(readme_text: str) -> set[str]:
    match = re.search(r"^genre:\s*(.*)$", readme_text, re.I | re.M)
    if not match:
        return set()
    return set(match.group(1).strip().rstrip(".").lower().split())


def _summary_section(readme_text: str) -> str:
    lines = readme_text.splitlines()
    header_idx = [i for i, line in enumerate(lines) if line.startswith("# ")]
    start = next(
        (i for i in header_idx if lines[i].removeprefix("#").strip().lower() == "summary"),
        header_idx[0] if header_idx else None,
    )
    if start is None:
        return readme_text
    end = next((i for i in header_idx if i > start), len(lines))
    return "\n".join(lines[start:end])


def _exclude_sections(readme_text: str, excluded_names: set[str]) -> str:
    lines = readme_text.splitlines()
    header_idx = [i for i, line in enumerate(lines) if line.startswith("# ")]
    kept = lines[: header_idx[0]] if header_idx else lines
    for pos, start in enumerate(header_idx):
        name = lines[start].removeprefix("#").strip().lower()
        end = header_idx[pos + 1] if pos + 1 < len(header_idx) else len(lines)
        if name not in excluded_names:
            kept += lines[start:end]
    return "\n".join(kept)


def flag_treebanks(
    flag_type: str,
    resource_dir: str | None = None,
    ud_dir: str | None = None,
) -> dict[str, list[str]]:
    """
    Flag treebanks matching a given category, either by scraping UD or by
    scanning a local UD release checkout.

    Args:
        flag_type: One of:
            "words removed" (scraped: treebanks where the underlying text
                has been removed, detected via a data-hint marker on the
                treebank header itself).
            "sign language" (scraped: treebanks whose language is a sign
                language, detected via the "Sign Language" text on the
                parent language header, since individual sign language
                treebank rows carry no distinguishing marker of their own).
            "old variant" (local: treebanks of a historical language variety
                that UD filed as a treebank *within* the modern language's
                folder -- e.g. UD_Swedish-Old, UD_Italian-Old,
                UD_Guarani-OldTuDeT -- rather than granting it its own
                top-level language, unlike e.g. UD_Old_English-Cairo, which
                is a genuine top-level "Old_English" language and is not
                flagged).
            "poetry only" (local: treebanks whose README "Genre:" field is
                exclusively "poetry", e.g. UD_Russian-Poetry).
            "learner" (local: treebanks whose README "Genre:" field is
                exclusively "learner-essays", e.g. UD_Swedish-SweLL; a
                multi-genre treebank that merely includes some learner
                essays among other genres, e.g. UD_Yiddish-YiTB, is not
                flagged).
            "twitter" (local: treebanks built from tweets, detected via
                "twitter"/"tweet" appearing in the README's opening summary
                section, e.g. UD_Italian-TWITTIRO).
            "code switching" (local: treebanks whose text is described as
                code-switched, detected via "code-switch(ing)" appearing in
                a non-negated sentence of the README (outside the
                Changelog section, and not paired with "removed"/"excluded"
                -- which marks code-switching as something filtered *out*
                of the corpus rather than a property of it), e.g.
                UD_Telugu_English-TECT).
        resource_dir: Directory containing the UD release checkout. Only
            used for the local flag types; defaults to ".".
        ud_dir: Path to the UD release folder relative to resource_dir.
            Only used for the local flag types; defaults to UD_PATH.

    Returns:
        Dict mapping language_name -> [treebank_names]
    """
    flag_type = flag_type.strip().lower()
    local_flag_types = ("old variant", "poetry only", "learner", "twitter", "code switching")
    if flag_type not in ("words removed", "sign language") + local_flag_types:
        raise ValueError(
            "flag_type must be one of "
            f'{("words removed", "sign language") + local_flag_types}, got {flag_type!r}'
        )

    results = {}

    if flag_type in local_flag_types:
        if resource_dir is None:
            resource_dir = "."
        if ud_dir is None:
            ud_dir = UD_PATH

        if flag_type == "old variant":
            for _, folder, language, treebank_id in _iter_treebank_dirs(resource_dir, ud_dir):
                if language.startswith("Old_"):
                    continue  # genuine top-level Old_X language, not nested under a modern one
                if treebank_id.startswith("Old"):
                    results.setdefault(language, []).append(folder)

        elif flag_type == "poetry only":
            for path, folder, language, _ in _iter_treebank_dirs(resource_dir, ud_dir):
                genre = _read_genre(_read_readme(os.path.join(path, "README.md")))
                if genre == {"poetry"}:
                    results.setdefault(language, []).append(folder)

        elif flag_type == "learner":
            for path, folder, language, _ in _iter_treebank_dirs(resource_dir, ud_dir):
                genre = _read_genre(_read_readme(os.path.join(path, "README.md")))
                if genre == {"learner-essays"}:
                    results.setdefault(language, []).append(folder)

        elif flag_type == "twitter":
            for path, folder, language, _ in _iter_treebank_dirs(resource_dir, ud_dir):
                readme_text = _read_readme(os.path.join(path, "README.md"))
                if re.search(r"twitter|tweet", _summary_section(readme_text), re.I):
                    results.setdefault(language, []).append(folder)

        elif flag_type == "code switching":
            for path, folder, language, _ in _iter_treebank_dirs(resource_dir, ud_dir):
                readme_text = _read_readme(os.path.join(path, "README.md"))
                text = _exclude_sections(readme_text, {"changelog"})
                cs_sentences = [
                    s for s in re.split(r"(?<=[.!?])\s+", text)
                    if re.search(r"code[- ]switch", s, re.I)
                ]
                if not cs_sentences:
                    continue
                if any(re.search(r"remov|exclud", s, re.I) for s in cs_sentences):
                    continue  # code-switching was filtered out of the corpus, not a property of it
                results.setdefault(language, []).append(folder)

        return results

    fp = urllib.request.urlopen("https://universaldependencies.org")
    html_str = fp.read().decode("utf8")
    fp.close()

    soup = BeautifulSoup(html_str, features="html.parser")

    def name_of(header) -> str:
        try:
            return header.select_one("span.doublewidespan").get_text(strip=True)
        except AttributeError:
            return "UNKNOWN"

    if flag_type == "words removed":
        marker = 'span[data-hint="Underlying text not included"]'

        for treebank_header in soup.select("div.ui-accordion-header"):
            if treebank_header.select_one("span.flagspan img") is not None:
                continue  # skip language-level headers
            if treebank_header.select_one(marker) is None:
                continue

            try:
                lang_header = (
                    treebank_header
                    .find_parent("div", class_="ui-accordion-content")
                    .find_previous_sibling("div", class_="ui-accordion-header")
                )
                language_name = name_of(lang_header)
            except AttributeError:
                language_name = None

            results.setdefault(language_name, []).append(name_of(treebank_header))

    elif flag_type=="sign language":  # "sign language"
        for lang_header in soup.select("div.ui-accordion-header"):
            if lang_header.select_one("span.flagspan img") is None:
                continue  # skip treebank-level headers

            is_sign_language = any(
                span.get_text(strip=True) == "Sign Language"
                for span in lang_header.select("span.triplewidespan")
            )
            if not is_sign_language:
                continue

            language_name = name_of(lang_header).replace(" Sign Language", "")

            try:
                treebank_headers = lang_header.find_next_sibling(
                    "div", class_="ui-accordion-content"
                ).select("div.ui-accordion-header")
            except AttributeError:
                treebank_headers = []

            results.setdefault(language_name, []).extend(
                name_of(tb) for tb in treebank_headers
            )
        for name in list(results.keys()):
            if name is None:
                continue
            alt = name.replace(" ", "_") if " " in name else name.replace("_", " ")
            if alt != name:
                results.setdefault(alt, results[name])

    return results


class Treebank:
    def __new__(
        cls,
        lang: str,
        remove_diacritics: bool = False,
        verbose: bool = False,
        load_from_pickle: bool = False,
        resource_dir: str | None = None,
        use_selected_treebanks: bool = True,
        remove_typo: bool = True,
        pickle_path: str = "ud/ud_pickles",
        only_excluded: bool = False,
        drop_validation_errors: bool = True,
    ):
        if resource_dir is None:
            resource_dir = "."

        # Pickles are built without excluded treebanks, but the exclusion list
        # can grow after a pickle was built, so rows are re-filtered on load.
        if load_from_pickle and not only_excluded:
            pickle_path = os.path.join(resource_dir, pickle_path, f"{lang}.pickle")
            if os.path.exists(pickle_path):
                with open(pickle_path, "rb") as f:
                    treebank = pickle.load(f)
                if use_selected_treebanks:
                    # keyed on the row's own embedded language, which can differ
                    # from the pickle's (e.g. Turkish_German-SAGT in Turkish's pickle)
                    treebank = [
                        tree for tree in treebank
                        if not is_treebank_row_excluded(tree.metadata.get("treebank", "").split("/")[0])
                    ]
                return drop_blocked_features(treebank)
            append_log("missing_pickles", f"{lang}\t{pickle_path}")

        treebank_glob = os.path.join(resource_dir, UD_PATH, f"UD_{lang}-*/*.conllu")
        treebank_paths = glob(treebank_glob)

        if only_excluded:
            treebank_paths = [
                p for p in treebank_paths
                if is_treebank_excluded(lang, Path(p).parent.name.rsplit("-", 1)[-1])
            ]
        elif use_selected_treebanks:
            treebank_paths = [
                p for p in treebank_paths
                if not is_treebank_excluded(lang, Path(p).parent.name.rsplit("-", 1)[-1])
            ]

        if verbose:
            print("Loading:\n", "\n".join(treebank_paths))

        treebank = []
        dropped_by_folder = {}
        for filename in treebank_paths:
            file_treebank_id = Path(filename).parent.name.rsplit("-", 1)[-1]
            keep_prefixes = sent_id_prefix_keep(lang, file_treebank_id)
            with open(filename, encoding="utf-8") as f:
                file_trees = list(parse_incr(f))
            folder = Path(filename).parent.name
            flagged = [False] * len(file_trees)
            if drop_validation_errors:
                if folder not in dropped_by_folder:
                    dropped_by_folder[folder] = dropped_sentence_lines(folder)
                flagged = _flagged_sentences(file_trees, filename, dropped_by_folder[folder].get(Path(filename).name, set()))
                if any(flagged):
                    append_log("validation_dropped", f"{lang}\t{folder}/{Path(filename).name}\t{sum(flagged)}")
            for tree, is_flagged in zip(file_trees, flagged):
                if is_flagged:
                    continue
                if keep_prefixes is not None:
                    prefix_match = _SENT_ID_PREFIX_RE.match(tree.metadata.get("sent_id", ""))
                    if not prefix_match or prefix_match.group(0) not in keep_prefixes:
                        continue
                tree.metadata["treebank"] = "/".join(filename.split("/")[-2:])
                treebank.append(tree)

        if remove_typo:
            treebank = [tree for tree in treebank if not tree_is_malformed(tree)]

        if lang in FLATTEN_SPAN_LANGS:
            treebank = [flatten_spans(tree) for tree in treebank]
        else:
            for tree in treebank:
                remove_items = [tok for tok in tree if isinstance(tok["id"], tuple)]
                for item in remove_items:
                    tree.remove(item)

        # Some noisier treebanks (e.g. Runyankore) have real tokens with a
        # missing HEAD ("_", parsed as None) rather than a proper int --
        # invalid per the UD spec outside of MWT/empty-node lines, which are
        # already stripped above. Such tokens can't be placed in the
        # dependency tree at all, so drop the whole sentence rather than let
        # None reach downstream head/child comparisons.
        treebank = [tree for tree in treebank if all(tok["head"] is not None for tok in tree)]

        if remove_diacritics:
            for tree in treebank:
                for item in tree:
                    item["form"] = unidecode(item["form"])
                    item["lemma"] = unidecode(item["lemma"])

        if lang == "Sanskrit":
            for tree in treebank:
                for item in tree:
                    item["form"] = transliterate(item["form"], IAST, DEVANAGARI)
                    item["lemma"] = transliterate(item["lemma"], IAST, DEVANAGARI)

        if lang in HIEROGLYPH_LANGS:
            treebank = to_hieroglyphs(treebank)

        if lang == "Ancient_Hebrew":

            def remove_hebrew_cantillation(text):
                # https://stackoverflow.com/q/44479533/351197
                pattern = r"[\u0591-\u05AF\u05BE\u05C0\u05C3]"
                return re.sub(pattern, "", text)

            for tree in treebank:
                for item in tree:
                    item["form"] = remove_hebrew_cantillation(item["form"])
                    item["lemma"] = remove_hebrew_cantillation(item["lemma"])

        return drop_blocked_features(treebank)


# ---- line numbers in the UD .conllu files, for locating an extracted instance in its source file ----
@functools.lru_cache(maxsize=64)
def _index(rel_path: str) -> dict:
    """{sent_id: (first line of the sentence block, first token line, raw token ids or None)}.
    Raw ids are kept only for sentences whose token lines are not plainly 1..n (multiword
    ranges, empty nodes), where a token's line is not first + id - 1."""
    out = {}
    path = os.path.join(RESOURCE_DIR, UD_PATH, rel_path)
    if not os.path.exists(path):
        return out
    sent_id = block = first_token = None
    ids = []

    def close():
        if sent_id is not None and first_token is not None:
            plain = ids == [str(i) for i in range(1, len(ids) + 1)]
            out.setdefault(sent_id, (block, first_token, None if plain else tuple(ids)))

    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                close()
                sent_id = block = first_token = None
                ids = []
                continue
            if block is None:
                block = n
            if line.startswith("#"):
                if line.startswith("# sent_id"):
                    sent_id = line.split("=", 1)[1].strip()
                continue
            if first_token is None:
                first_token = n
            ids.append(line.split("\t", 1)[0])
    close()
    return out


def sentence_line(rel_path: str, sent_id: str) -> int | None:
    """First line of the sentence's block (its comment header) in the file."""
    entry = _index(rel_path).get(sent_id)
    return entry[0] if entry else None


def token_line(rel_path: str, sent_id: str, token_id) -> int | None:
    """Line of the token with this id (an int, or a "1-2" / "8.1" string) in the file."""
    entry = _index(rel_path).get(sent_id)
    if entry is None:
        return None
    _, first, ids = entry
    if ids is None:
        return first + int(token_id) - 1 if isinstance(token_id, int) else None
    key = str(token_id)
    return first + ids.index(key) if key in ids else None
