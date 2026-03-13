"""
data_utils.py
-------------
Curated sample articles representing the three datasets mentioned in the
project brief (LIAR, ISOT, WELFake).  These are representative *examples*
for demonstration purposes — they are NOT the full datasets.

Full datasets:
  - LIAR    : https://huggingface.co/datasets/liar
  - ISOT    : https://www.uvic.ca/engineering/ece/isot/datasets/
  - WELFake : https://huggingface.co/datasets/WELFake
"""

from __future__ import annotations
<<<<<<< HEAD
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
=======
>>>>>>> 8026d7b66beff3dc481f8eff7375889d8a1aa64c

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
<<<<<<< HEAD
    return f"{icon} {article['title']}"


# ---------------------------------------------------------------------------
# Processed CSV helpers (train / val / test from preprocess.py)
# ---------------------------------------------------------------------------

def load_split(split: str = "test") -> pd.DataFrame:
    """Load a processed CSV split ('train', 'val', or 'test')."""
    path = os.path.join(DATA_DIR, f"{split}.csv")
    return pd.read_csv(path)


def get_random_articles(split: str = "test", n: int = 8, seed: int = 42) -> list[dict]:
    """Return *n* random articles from a processed split as dicts."""
    df = load_split(split)
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    articles = []
    for _, row in sample.iterrows():
        label = "FAKE" if row["label"] == 1 else "REAL"
        text = str(row["text"])
        source = str(row.get("source", ""))
        title = f"{source} — {text[:60]}…" if len(text) > 60 else f"{source} — {text}"
        articles.append({"label": label, "title": title, "text": text})
    return articles
=======
    return f"{icon} {article['title']}"
>>>>>>> 8026d7b66beff3dc481f8eff7375889d8a1aa64c
