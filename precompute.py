"""
precompute.py
-------------
Offline script to precompute evaluation artifacts so the Streamlit app
can load them instantly without running inference in the UI.

Computes and saves:
  - Per-sample predictions, probabilities, true labels, sources
  - Overall metrics (accuracy, precision, recall, F1)
  - Per-source metrics
  - Confusion matrix data
  - False positives / false negatives indices
  - Article-level embeddings (for clustering)
  - Interesting article flags (misclassified, low-confidence, etc.)

Usage:
    python precompute.py [--n_samples 500] [--split test] [--skip_embeddings]

The results are saved to data/precomputed/ as JSON files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

import data_utils as du
import model_utils as mu


PRECOMPUTED_DIR = os.path.join(os.path.dirname(__file__), "data", "precomputed")


def precompute_evaluation(
    split: str = "test",
    n_samples: int = 500,
    seed: int = 42,
) -> dict:
    """Run model inference on test samples and compute evaluation metrics."""
    print(f"Loading model: {mu.DEFAULT_MODEL_NAME}")
    tokenizer, model = mu.load_model.__wrapped__(mu.DEFAULT_MODEL_NAME)

    print(f"Loading {split} split…")
    df = du.load_split(split)
    if n_samples < len(df):
        df = df.sample(n=n_samples, random_state=seed)
    df = df.reset_index(drop=True)

    label_map = mu._resolve_label_map(model)
    fake_class_id = mu.get_fake_class_id(model)

    print(f"Running inference on {len(df)} samples…")
    predictions = []
    probabilities = []
    fake_probs = []
    true_labels = []
    sources = []
    texts_preview = []

    start_time = time.time()
    for i, (_, row) in enumerate(df.iterrows()):
        text = str(row["text"])
        result = mu.analyze_article(text, tokenizer, model)

        # Map model label to dataset convention (0=REAL, 1=FAKE)
        pred_dataset = 1 if result["label"] == "FAKE" else 0
        predictions.append(pred_dataset)
        probabilities.append(result["probs"])
        fake_probs.append(result["probs"][fake_class_id])
        true_labels.append(int(row["label"]))
        sources.append(str(row.get("source", "")))
        texts_preview.append(text[:200])

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            remaining = (len(df) - i - 1) / rate if rate > 0 else 0
            print(f"  {i+1}/{len(df)} ({rate:.1f} samples/sec, "
                  f"~{remaining:.0f}s remaining)")

    elapsed = time.time() - start_time
    print(f"Inference complete in {elapsed:.1f}s")

    y_true = true_labels
    y_pred = predictions

    # Overall metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    # Per-source metrics
    per_source = {}
    unique_sources = sorted(set(sources))
    for src in unique_sources:
        if not src:
            continue
        src_mask = [s == src for s in sources]
        src_true = [y for y, m in zip(y_true, src_mask) if m]
        src_pred = [y for y, m in zip(y_pred, src_mask) if m]
        if not src_true:
            continue
        src_cm = confusion_matrix(src_true, src_pred, labels=[0, 1]).tolist()
        per_source[src] = {
            "n": len(src_true),
            "accuracy": accuracy_score(src_true, src_pred),
            "precision": precision_score(src_true, src_pred, zero_division=0),
            "recall": recall_score(src_true, src_pred, zero_division=0),
            "f1": f1_score(src_true, src_pred, zero_division=0),
            "confusion_matrix": src_cm,
            "n_real": sum(1 for y in src_true if y == 0),
            "n_fake": sum(1 for y in src_true if y == 1),
        }

    # FP / FN indices
    fp_indices = [i for i, (yt, yp) in enumerate(zip(y_true, y_pred))
                  if yt == 0 and yp == 1]
    fn_indices = [i for i, (yt, yp) in enumerate(zip(y_true, y_pred))
                  if yt == 1 and yp == 0]

    # Low-confidence indices (confidence < 0.7)
    confidences = [max(p) for p in probabilities]
    low_conf_indices = [i for i, c in enumerate(confidences) if c < 0.7]

    print(f"\nResults:")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1:        {f1:.4f}")
    print(f"  FP: {len(fp_indices)}, FN: {len(fn_indices)}, "
          f"Low-conf: {len(low_conf_indices)}")
    for src, m in per_source.items():
        print(f"  {src}: n={m['n']}, acc={m['accuracy']:.4f}, f1={m['f1']:.4f}")

    return {
        "split": split,
        "n_samples": len(df),
        "seed": seed,
        "model_name": mu.DEFAULT_MODEL_NAME,
        "predictions": predictions,
        "probabilities": probabilities,
        "fake_probs": fake_probs,
        "true_labels": true_labels,
        "sources": sources,
        "texts_preview": texts_preview,
        "metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        },
        "confusion_matrix": cm,
        "per_source_metrics": per_source,
        "fp_indices": fp_indices,
        "fn_indices": fn_indices,
        "low_conf_indices": low_conf_indices,
        "confidences": confidences,
    }


def precompute_embeddings(
    split: str = "test",
    n_samples: int = 500,
    seed: int = 42,
) -> dict:
    """Compute article-level CLS embeddings and reduce to 2D with t-SNE."""
    print(f"Loading model for embeddings…")
    tokenizer, model = mu.load_model.__wrapped__(mu.DEFAULT_MODEL_NAME)

    print(f"Loading {split} split…")
    df = du.load_split(split)
    if n_samples < len(df):
        df = df.sample(n=n_samples, random_state=seed)
    df = df.reset_index(drop=True)

    fake_class_id = mu.get_fake_class_id(model)

    print(f"Computing embeddings for {len(df)} samples…")
    embeddings = []
    labels = []
    sources = []
    predicted_labels = []
    confidences = []
    texts_preview = []

    for i, (_, row) in enumerate(df.iterrows()):
        text = str(row["text"])
        emb = mu.get_article_embedding(text, tokenizer, model)
        embeddings.append(emb.tolist())
        labels.append(int(row["label"]))
        sources.append(str(row.get("source", "")))

        result = mu.analyze_article(text, tokenizer, model)
        predicted_labels.append(1 if result["label"] == "FAKE" else 0)
        confidences.append(result["confidence"])
        texts_preview.append(text[:200])

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(df)}")

    # t-SNE reduction
    print("Running t-SNE…")
    from sklearn.manifold import TSNE
    emb_array = np.array(embeddings)
    perplexity = min(30, len(embeddings) - 1)
    tsne = TSNE(n_components=2, random_state=seed, perplexity=perplexity)
    coords_2d = tsne.fit_transform(emb_array).tolist()

    print("Embeddings complete.")
    return {
        "split": split,
        "n_samples": len(df),
        "seed": seed,
        "coords_2d": coords_2d,
        "true_labels": labels,
        "predicted_labels": predicted_labels,
        "sources": sources,
        "confidences": confidences,
        "texts_preview": texts_preview,
    }


def precompute_interesting_articles(
    eval_data: dict,
) -> dict:
    """Identify interesting articles from evaluation data."""
    n = eval_data["n_samples"]
    predictions = eval_data["predictions"]
    true_labels = eval_data["true_labels"]
    confidences = eval_data["confidences"]
    sources = eval_data["sources"]

    misclassified = [i for i in range(n) if predictions[i] != true_labels[i]]
    low_confidence = [i for i in range(n) if confidences[i] < 0.7]
    high_confidence_wrong = [
        i for i in misclassified if confidences[i] > 0.8
    ]
    liar_indices = [i for i in range(n) if sources[i] == "LIAR"]
    liar_misclassified = [i for i in liar_indices if predictions[i] != true_labels[i]]

    return {
        "misclassified": misclassified,
        "low_confidence": low_confidence,
        "high_confidence_wrong": high_confidence_wrong,
        "fp_indices": eval_data["fp_indices"],
        "fn_indices": eval_data["fn_indices"],
        "liar_indices": liar_indices,
        "liar_misclassified": liar_misclassified,
        "source_indices": {
            src: [i for i in range(n) if sources[i] == src]
            for src in sorted(set(sources)) if src
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Precompute evaluation artifacts")
    parser.add_argument("--n_samples", type=int, default=500,
                        help="Number of samples to evaluate")
    parser.add_argument("--split", type=str, default="test",
                        help="Dataset split to use")
    parser.add_argument("--skip_embeddings", action="store_true",
                        help="Skip embedding computation (faster)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(PRECOMPUTED_DIR, exist_ok=True)

    # Evaluation
    print("=" * 60)
    print("PRECOMPUTING EVALUATION")
    print("=" * 60)
    eval_data = precompute_evaluation(
        split=args.split, n_samples=args.n_samples, seed=args.seed
    )
    eval_path = os.path.join(PRECOMPUTED_DIR, "evaluation.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_data, f)
    print(f"Saved evaluation to {eval_path}")

    # Interesting articles
    interesting = precompute_interesting_articles(eval_data)
    int_path = os.path.join(PRECOMPUTED_DIR, "interesting_articles.json")
    with open(int_path, "w", encoding="utf-8") as f:
        json.dump(interesting, f)
    print(f"Saved interesting articles to {int_path}")

    # Embeddings
    if not args.skip_embeddings:
        print("\n" + "=" * 60)
        print("PRECOMPUTING EMBEDDINGS")
        print("=" * 60)
        emb_data = precompute_embeddings(
            split=args.split, n_samples=args.n_samples, seed=args.seed
        )
        emb_path = os.path.join(PRECOMPUTED_DIR, "embeddings.json")
        with open(emb_path, "w", encoding="utf-8") as f:
            json.dump(emb_data, f)
        print(f"Saved embeddings to {emb_path}")
    else:
        print("\nSkipping embedding computation (--skip_embeddings)")

    print("\nDone! Precomputed artifacts saved to:", PRECOMPUTED_DIR)


if __name__ == "__main__":
    main()
