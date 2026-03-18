"""
data_utils.py
-------------
Data loading, text cleaning, source filtering, and precomputed evaluation
utilities for the Fake News Classifier Auditor.

Supports:
  - Loading processed CSV splits (train / val / test)
  - Curated sample articles for demo
  - Configurable text preprocessing (URL removal, handle stripping, etc.)
  - Source-aware article selection and filtering
  - Loading precomputed evaluation artifacts
"""

from __future__ import annotations
import json
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
PRECOMPUTED_DIR = os.path.join(os.path.dirname(__file__), "data", "precomputed")

# ---------------------------------------------------------------------------
# Sample articles per dataset
# ---------------------------------------------------------------------------
SAMPLE_ARTICLES: dict[str, list[dict]] = {
    "LIAR (Short Claims)": [
        {
            "label": "FAKE",
            "title": "False claim — viral statistic",
            "text": (
                "The United States spends more money on foreign aid than it does "
                "on Social Security, Medicare, and Medicaid combined. This shocking "
                "revelation is being hidden from the American people by the mainstream "
                "media, according to a viral post circulating on Facebook."
            ),
        },
        {
            "label": "REAL",
            "title": "True — verified policy fact",
            "text": (
                "The Affordable Care Act, signed into law in 2010, extended health "
                "insurance coverage to millions of previously uninsured Americans "
                "through a combination of Medicaid expansion and subsidised marketplace "
                "plans.  The Supreme Court upheld the individual mandate in 2012."
            ),
        },
        {
            "label": "FAKE",
            "title": "Manipulated quote",
            "text": (
                "Senator John Smith stated in a secret recording that he supports "
                "abolishing all border controls and giving free housing to every "
                "illegal immigrant.  The recording was obtained exclusively by "
                "TruthBombers News and has not been verified by any other outlet."
            ),
        },
        {
            "label": "REAL",
            "title": "True — scientific consensus",
            "text": (
                "NASA and NOAA scientists confirmed that 2023 was the warmest year "
                "on record globally, surpassing the previous record set in 2016.  "
                "The analysis draws on surface temperature data collected at thousands "
                "of weather stations and ocean buoys worldwide."
            ),
        },
    ],

    "ISOT (Full Articles)": [
        {
            "label": "FAKE",
            "title": "Deep-state conspiracy article",
            "text": (
                "BREAKING: High-level whistleblower reveals that a shadow government "
                "operating from underground bunkers beneath Washington D.C. has been "
                "controlling every US election since 1988.  The operative, who spoke "
                "on condition of anonymity, claims to possess documents proving that "
                "voting machines are pre-programmed weeks before election day. "
                "Intelligence sources say the mainstream media is paid to suppress "
                "this information.  Share this before it gets deleted."
            ),
        },
        {
            "label": "REAL",
            "title": "Reuters — economic report",
            "text": (
                "The Federal Reserve raised its benchmark interest rate by 25 basis "
                "points on Wednesday, the tenth consecutive increase in its campaign "
                "to bring inflation down toward the 2 percent target.  Chair Jerome "
                "Powell said the committee would continue to monitor incoming data "
                "closely and remained committed to restoring price stability while "
                "sustaining a strong labour market."
            ),
        },
        {
            "label": "FAKE",
            "title": "Health misinformation",
            "text": (
                "Doctors are hiding the cure for cancer because pharmaceutical "
                "companies profit from treating symptoms rather than curing disease. "
                "A simple combination of baking soda and lemon juice, taken three "
                "times daily, has been shown in secret clinical trials to eliminate "
                "all forms of cancer within 30 days.  Big Pharma lobbied the FDA to "
                "ban these findings from being published."
            ),
        },
        {
            "label": "REAL",
            "title": "AP — international news",
            "text": (
                "World leaders gathered in Geneva for the annual climate summit, "
                "where representatives from over 190 countries reviewed progress "
                "toward the emissions-reduction pledges made at COP26.  The UN "
                "Secretary-General urged wealthier nations to accelerate financing "
                "for developing countries transitioning to renewable energy sources."
            ),
        },
    ],

    "WELFake (Mixed)": [
        {
            "label": "FAKE",
            "title": "Election fraud claim",
            "text": (
                "Thousands of ballots were found in a dumpster outside a Michigan "
                "counting centre — every single one marked for the Democratic "
                "candidate.  Poll watchers were forcibly removed before the "
                "suspicious bags were brought inside.  Eyewitnesses say officials "
                "refused to let anyone verify the chain of custody of these ballots. "
                "The mainstream media refuses to cover this explosive story."
            ),
        },
        {
            "label": "REAL",
            "title": "BBC News — technology",
            "text": (
                "Apple announced its latest chip architecture at its annual developer "
                "conference, promising a significant leap in machine-learning "
                "performance while reducing power consumption by up to 40 percent "
                "compared with the previous generation.  The new silicon is expected "
                "to appear in consumer devices shipping later this year."
            ),
        },
        {
            "label": "FAKE",
            "title": "Vaccine misinformation",
            "text": (
                "A leaked internal memo from a major vaccine manufacturer confirms "
                "that the mRNA COVID-19 vaccine permanently alters human DNA and "
                "causes infertility in 60 percent of recipients.  The memo was "
                "suppressed by regulators after intense lobbying.  Thousands of "
                "doctors who tried to speak out have reportedly lost their medical "
                "licences.  Forward this to everyone you know."
            ),
        },
        {
            "label": "REAL",
            "title": "The Guardian — environment",
            "text": (
                "A new study published in Nature Climate Change found that Arctic "
                "sea ice is melting three times faster than the global average, "
                "with near-total summer ice loss projected before 2050 under "
                "current emissions trajectories.  The findings are based on "
                "satellite observations spanning four decades combined with "
                "high-resolution climate models."
            ),
        },
    ],
}

def get_datasets() -> list[str]:
    """Return available dataset names."""
    return list(SAMPLE_ARTICLES.keys())

def get_articles(dataset: str) -> list[dict]:
    """Return the list of sample articles for a given dataset name."""
    return SAMPLE_ARTICLES.get(dataset, [])

def article_display_name(article: dict) -> str:
    """Short label for a selectbox entry."""
    icon = "🔴" if article["label"] == "FAKE" else "🟢"
    return f"{icon} {article['title']}"


# ---------------------------------------------------------------------------
# Processed CSV helpers (train / val / test from preprocess.py)
# ---------------------------------------------------------------------------

def load_split(split: str = "test") -> pd.DataFrame:
    """Load a processed CSV split ('train', 'val', or 'test')."""
    path = os.path.join(DATA_DIR, f"{split}.csv")
    return pd.read_csv(path)


def get_random_articles(split: str = "test", n: int = 1, seed: int = 43) -> list[dict]:
    """Return *n* random articles from a processed split as dicts."""
    df = load_split(split)
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    articles = []
    for _, row in sample.iterrows():
        label = "FAKE" if row["label"] == 1 else "REAL"
        text = str(row["text"])
        source = str(row.get("source", ""))
        title = f"{source} — {text[:60]}…" if len(text) > 60 else f"{source} — {text}"
        articles.append({"label": label, "title": title, "text": text, "source": source})
    return articles


def get_random_articles_filtered(
    split: str = "test",
    n: int = 10,
    seed: int = 43,
    source: str | None = None,
    label: int | None = None,
) -> list[dict]:
    """Load articles with optional source and label filtering."""
    df = load_split(split)
    if source is not None and "source" in df.columns:
        df = df[df["source"] == source]
    if label is not None:
        df = df[df["label"] == label]
    if len(df) == 0:
        return []
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    articles = []
    for _, row in sample.iterrows():
        lbl = "FAKE" if row["label"] == 1 else "REAL"
        text = str(row["text"])
        src = str(row.get("source", ""))
        title = f"{src} — {text[:60]}…" if len(text) > 60 else f"{src} — {text}"
        articles.append({"label": lbl, "title": title, "text": text, "source": src})
    return articles


def get_sources(split: str = "test") -> list[str]:
    """Return unique source names in the split."""
    df = load_split(split)
    if "source" in df.columns:
        return sorted(df["source"].dropna().unique().tolist())
    return []


# ---------------------------------------------------------------------------
# Text cleaning helpers — configurable preprocessing pipeline
# ---------------------------------------------------------------------------
import re as _re

# Patterns that embed source / outlet names or datelines into article text.
_SOURCE_PATTERNS: list[tuple[_re.Pattern, str]] = [
    # Datelines: "CITY (Reuters) -", "CITY (AP) —", etc.
    (_re.compile(
        r"^[A-Z][A-Z /,]+\s*\((?:Reuters|AP|Associated Press)\)\s*[-–—]\s*",
        _re.MULTILINE,
    ), ""),
    # Inline source tags: "(Reuters)", "(AP)"
    (_re.compile(r"\((?:Reuters|AP|Associated Press)\)", _re.IGNORECASE), ""),
    # Common fake-news outlet signatures
    (_re.compile(r"\b21st Century Wire\b", _re.IGNORECASE), ""),
    (_re.compile(r"\bYourNewsWire\b", _re.IGNORECASE), ""),
    (_re.compile(r"\bNewspunch\b", _re.IGNORECASE), ""),
    (_re.compile(r"\bInfowars\b", _re.IGNORECASE), ""),
    (_re.compile(r"\bBreitbart(?:\s+News)?\b", _re.IGNORECASE), ""),
    (_re.compile(r"\bNatural\s*News\b", _re.IGNORECASE), ""),
    # "Via <Source>" at end of sentence / paragraph
    (_re.compile(r"\bVia\s+(?:Reuters|AP|YourNewsWire|Newspunch)\b", _re.IGNORECASE), ""),
]

# Additional cleaning patterns
_URL_PATTERN = _re.compile(r"https?://\S+|www\.\S+", _re.IGNORECASE)
_EMAIL_PATTERN = _re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HANDLE_PATTERN = _re.compile(r"@[A-Za-z0-9_]+")
_BYLINE_PATTERN = _re.compile(
    r"(?:^|\n)\s*(?:By|BY|by)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\s*(?:[,\n|]|$)",
    _re.MULTILINE,
)
_MULTI_SPACE = _re.compile(r"  +")
_MULTI_NEWLINE = _re.compile(r"\n{3,}")


def clean_text(
    text: str,
    strip_sources: bool = True,
    strip_urls: bool = True,
    strip_emails: bool = True,
    strip_handles: bool = True,
    strip_bylines: bool = True,
    normalize_whitespace: bool = True,
) -> str:
    """Apply configurable text cleaning pipeline.

    Returns the cleaned text. Each step can be toggled independently.
    """
    if strip_sources:
        for pattern, repl in _SOURCE_PATTERNS:
            text = pattern.sub(repl, text)

    if strip_urls:
        text = _URL_PATTERN.sub("", text)

    if strip_emails:
        text = _EMAIL_PATTERN.sub("", text)

    if strip_handles:
        text = _HANDLE_PATTERN.sub("", text)

    if strip_bylines:
        text = _BYLINE_PATTERN.sub(" ", text)

    if normalize_whitespace:
        text = _MULTI_SPACE.sub(" ", text)
        text = _MULTI_NEWLINE.sub("\n\n", text)

    return text.strip()


def strip_source_tags(text: str) -> str:
    """Remove embedded source / outlet names and datelines from *text*.

    This prevents the model from using the source name as a shortcut
    signal for its FAKE/REAL prediction.
    """
    return clean_text(text, strip_sources=True, strip_urls=False,
                      strip_emails=False, strip_handles=False,
                      strip_bylines=False, normalize_whitespace=True)


def truncate_text(text: str, max_words: int = 400) -> str:
    """Truncate *text* to at most *max_words* words.

    Tries to cut at the last sentence-ending punctuation within the limit
    so the text reads naturally.
    """
    words = text.split()
    if len(words) <= max_words:
        return text

    truncated = " ".join(words[:max_words])
    last_period = max(truncated.rfind(". "), truncated.rfind(".\n"),
                      truncated.rfind("? "), truncated.rfind("! "))
    if last_period > len(truncated) // 2:
        return truncated[: last_period + 1]
    return truncated + " …"


# ---------------------------------------------------------------------------
# Precomputed evaluation loading
# ---------------------------------------------------------------------------

def load_precomputed_evaluation() -> dict | None:
    """Load precomputed evaluation artifacts if available.

    Returns a dict with keys: predictions, probabilities, true_labels,
    sources, metrics, per_source_metrics, confusion_matrix, etc.
    Returns None if no precomputed data exists.
    """
    path = os.path.join(PRECOMPUTED_DIR, "evaluation.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_precomputed_embeddings() -> dict | None:
    """Load precomputed embeddings if available.

    Returns a dict with keys: embeddings (2D array), labels, sources,
    predicted_labels, confidences.
    """
    path = os.path.join(PRECOMPUTED_DIR, "embeddings.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_precomputed_interesting_articles() -> dict | None:
    """Load precomputed interesting-article indices if available."""
    path = os.path.join(PRECOMPUTED_DIR, "interesting_articles.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
