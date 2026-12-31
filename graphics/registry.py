"""Row identities and stable visual encodings for the published comparison set."""

from pathlib import Path
import numpy as np
import pandas as pd
from paired_inputs import METHODS

BASE = Path(__file__).resolve().parent
CONFIG = list(METHODS)
DISPLAY = [
    "Entropy",
    "LogPPL",
    "Log-Rank",
    "LRR",
    "IRM",
    "Fast",
    "Binoculars",
    "Fast (1)",
    "TempTest",
    "NTS",
    "Joint",
    "TORC",
]
LABEL = dict(zip(CONFIG, DISPLAY))
COLOR = dict(
    zip(
        CONFIG,
        (
            "#914c71",
            "#7b7b51",
            "#986c44",
            "#416f7d",
            "#626574",
            "#674494",
            "#197456",
            "#506679",
            "#9c6099",
            "#c65a15",
            "#8c8f9d",
            "#165491",
        ),
    )
)
MARK = dict(zip(CONFIG, ("^", "o", "s", "h", "v", "D", "^", "X", "P", "s", "d", "o")))
DOMAIN = ["news", "books", "wiki", "abstracts", "reddit", "recipes", "poetry", "reviews"]
DN = ["News", "Books", "Wiki", "Abstr.", "Reddit", "Recipes", "Poetry", "Reviews"]
HART = ["arxiv", "writing", "news", "essay"]
HN = ["arXiv", "Writing", "News", "Essay"]
TASKS = ["R2", "H3", "H2", "H1"]
TASK = {"R2": "RAID", "H3": "L3", "H2": "L2", "H1": "L1", "matched": "Matched", "parent": "Parents"}
GEN = {
    "gpt2": "GPT-2",
    "llama-chat": "Llama-chat",
    "mistral": "Mistral",
    "mistral-chat": "Mistral-chat",
    "mpt": "MPT",
    "mpt-chat": "MPT-chat",
    "cohere": "Cohere",
    "cohere-chat": "Cohere-chat",
    "chatgpt": "ChatGPT",
    "gpt3": "GPT-3",
    "gpt4": "GPT-4",
}
OPS = {
    "none": "None",
    "zero_width_space": "Zero width",
    "homoglyph": "Homoglyph",
    "whitespace": "Whitespace",
    "insert_paragraphs": "Paragraphs",
    "perplexity_misspelling": "Misspelling",
    "number": "Number",
    "alternative_spelling": "Spelling",
    "article_deletion": "No article",
    "upper_lower": "Case",
    "paraphrase": "Paraphrase",
    "synonym": "Synonym",
}
LANG = {"en": "English", "fr": "French", "es": "Spanish", "zh": "Chinese", "ar": "Arabic"}
MODEL = {
    "Meta-Llama-3.3-70B-Instruct": "Llama 3.3",
    "chatgpt-4o-latest": "ChatGPT-4o",
    "claude-3-5-sonnet-20241022": "Claude 3.5",
    "gemini-1.5-flash-latest": "Gemini 1.5",
}


def data(stem):
    return pd.read_csv(BASE / "data" / (stem + ".csv"))


def comparison(view, group, labels, stat="auc"):
    raw = data("panel_comparisons")
    part = raw[(raw.split == view) & (raw.category == group)]
    frame = part.pivot(index="stratum", columns="method", values=stat).loc[labels, CONFIG]
    assert frame.shape == (len(labels), 12) and np.isfinite(frame.to_numpy()).all()
    return frame


def rank_gap(frame):
    other = frame.drop(columns="tdp")
    rank = other.gt(frame.tdp, axis=0).sum(axis=1) + 1
    gap = 100 * (frame.tdp - other.max(axis=1))
    return rank, gap, other.idxmax(axis=1)
