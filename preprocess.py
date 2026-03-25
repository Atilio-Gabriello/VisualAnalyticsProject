"""
Preprocess and combine the ISOT, LIAR, and WELFake datasets into a single
unified dataset with a 75 / 15 / 10 train / validation / test split.

Only columns that exist across ALL three datasets are kept (text, label).
Label mapping: 0 = real, 1 = fake.

Usage:
    python preprocess.py
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_DIR = os.path.join(DATA_DIR, "processed")


# ── helpers ──────────────────────────────────────────────────────────────────

def load_isot() -> pd.DataFrame:
    """Load ISOT Fake / True CSVs and return a unified DataFrame."""
    fake = pd.read_csv(os.path.join(DATA_DIR, "ISOT", "Fake.csv"))
    true = pd.read_csv(os.path.join(DATA_DIR, "ISOT", "True.csv"))

    fake["label"] = 1  # fake
    true["label"] = 0  # real

    df = pd.concat([fake, true], ignore_index=True)
    df["source"] = "ISOT"
    return df[["text", "label", "source"]]


def load_liar() -> pd.DataFrame:
    """Load all LIAR splits and binarise the 6-class label.

    Mapping:
        real  (0): true, mostly-true, half-true
        fake  (1): barely-true, false, pants-fire
    """
    parts = []
    for fname in ("train.tsv", "valid.tsv", "test.tsv"):
        path = os.path.join(DATA_DIR, "LIAR", fname)
        parts.append(pd.read_csv(path, sep="\t", header=None))

    df = pd.concat(parts, ignore_index=True)

    real_labels = {"true", "mostly-true", "half-true"}
    df["label"] = df[1].apply(lambda x: 0 if x in real_labels else 1)

    df = df.rename(columns={2: "text"})
    df["source"] = "LIAR"
    return df[["text", "label", "source"]]


def load_welfake() -> pd.DataFrame:
    """Load the WELFake dataset (label already 0/1)."""
    df = pd.read_csv(os.path.join(DATA_DIR, "Welfake", "WELFake_Dataset.csv"))

    # WELFake: 0 = real, 1 = fake – already matches our convention
    df["source"] = "WELFake"
    return df[["text", "label", "source"]]


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Loading datasets …")
    isot = load_isot()
    liar = load_liar()
    welfake = load_welfake()

    print(f"  ISOT:    {len(isot):>7,} rows")
    print(f"  LIAR:    {len(liar):>7,} rows")
    print(f"  WELFake: {len(welfake):>7,} rows")

    combined = pd.concat([isot, liar, welfake], ignore_index=True)

    # Drop rows with missing text
    before = len(combined)
    combined = combined.dropna(subset=["text"])
    after = len(combined)
    if before != after:
        print(f"  Dropped {before - after} rows with missing text.")

    # Drop rows with empty / whitespace-only text
    before = len(combined)
    combined = combined[combined["text"].astype(str).str.strip().astype(bool)]
    after = len(combined)
    if before != after:
        print(f"  Dropped {before - after} rows with empty text.")

    # Drop duplicate texts
    before = len(combined)
    combined = combined.drop_duplicates(subset=["text"])
    after = len(combined)
    if before != after:
        print(f"  Dropped {before - after} duplicate texts.")

    print(f"  Combined: {len(combined):>7,} rows")
    print(f"  Label distribution:\n{combined['label'].value_counts().to_string()}")

    # Stratified split: 75 % train, 15 % val, 10 % test
    train, temp = train_test_split(
        combined, test_size=0.25, random_state=42, stratify=combined["label"]
    )
    val, test = train_test_split(
        temp, test_size=0.4, random_state=42, stratify=temp["label"]
    )

    print(f"\n  Train: {len(train):>7,}  ({len(train)/len(combined)*100:.1f}%)")
    print(f"  Val:   {len(val):>7,}  ({len(val)/len(combined)*100:.1f}%)")
    print(f"  Test:  {len(test):>7,}  ({len(test)/len(combined)*100:.1f}%)")

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
    val.to_csv(os.path.join(OUTPUT_DIR, "val.csv"), index=False)
    test.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)
    print(f"\nSaved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
