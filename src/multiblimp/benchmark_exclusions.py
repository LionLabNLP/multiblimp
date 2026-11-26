"""Conditions left out of a language's benchmark sample, set by hand (language folder name -> conditions, e.g.
{"Wolof": ["HEAD-DET_P"]}; "*" applies to every language). The pairs stay in the pairs directory; build_benchmark
skips them before sampling, so the language refills from its other conditions, and counts them as config_excluded."""

# From the manual review of conditions whose pairs do not test agreement.
benchmark_exclusions: dict = {
    "*": ["HEAD-DET_P", "HEAD-PRON_P"],   # Person on possessives and reflexives
    "Ancient_Hebrew": ["NUM-PRON_N", "svHebBinyan"],
    "Basque": ["svCase"],
    "Chintang": ["HEAD-PRON_C"],
    "Estonian": ["svVoice"],
    "Korean": ["svPolite"],   # speech level, not agreement (PUD marks Polite=Form on nouns)
    "Latvian": ["DET-ADJ_Deg"],
    "Old_Norse": ["svCase", "svVoice", "saVoice", "sxsupNa"],
    "Old_Occitan": ["DET-ADP_Polarity"],
    "Tamil": ["sxgerCase"],
    "Turkish": ["sxvnounCase"],
    "Welsh": ["HEAD-ADJ_Mutation", "HEAD-ADP_Mutation"],
    "Western_Armenian": ["HEAD-PRON_Def"],
}
