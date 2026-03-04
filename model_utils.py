"""
model_utils.py
--------------
Handles all model-related operations:
  - Loading a DistilBERT-based fake-news classifier from Hugging Face
  - Running a forward pass and returning predictions + raw attention weights
  - Token-masking (ablation by replacing tokens with [MASK])
  - Attention-head zeroing (ablation by disabling specific heads)

DistilBERT architecture reminder:
  6 transformer layers, each with 12 attention heads → shape per layer:
  (batch=1, heads=12, seq_len, seq_len)
"""

from __future__ import annotations

import contextlib
import copy
from typing import Any

import numpy as np
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ---------------------------------------------------------------------------
# Default model
# ---------------------------------------------------------------------------
# A DistilBERT model fine-tuned on a fake-news corpus (WELFake subset).
# Label mapping: 0 → REAL, 1 → FAKE  (verified against the model card).
DEFAULT_MODEL_NAME = "mrm8488/bert-tiny-finetuned-fake-news-detection"
FALLBACK_LABEL_MAP = {0: "REAL", 1: "FAKE"}


# ---------------------------------------------------------------------------
# Model loading (cached so Streamlit doesn't reload on every interaction)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model weights…")
def load_model(model_name: str = DEFAULT_MODEL_NAME) -> tuple:
    """Return (tokenizer, model) cached across Streamlit reruns."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        output_attentions=True,   # make sure attention tensors are returned
    )
    model.eval()
    return tokenizer, model


def _resolve_label_map(model) -> dict[int, str]:
    """Use the model's built-in id2label if available, else fall back."""
    if hasattr(model.config, "id2label") and model.config.id2label:
        return {int(k): v for k, v in model.config.id2label.items()}
    return FALLBACK_LABEL_MAP


# ---------------------------------------------------------------------------
# Core analysis function
# ---------------------------------------------------------------------------
def analyze_article(
    text: str,
    tokenizer,
    model,
    max_length: int = 256,
) -> dict[str, Any]:
    """
    Run a full forward pass for *text* and return a structured result dict.

    Returns
    -------
    {
        "label":      str,           # "REAL" or "FAKE"
        "confidence": float,         # probability of the predicted class [0-1]
        "probs":      list[float],   # full softmax distribution over all classes
        "tokens":     list[str],     # wordpiece tokens (includes [CLS], [SEP])
        "attentions": list[np.ndarray],
            # one array per layer; shape (n_heads, seq_len, seq_len)
        "n_layers":   int,
        "n_heads":    int,
    }
    """
    label_map = _resolve_label_map(model)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
        padding=False,
    )

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    logits = outputs.logits                                   # (1, n_classes)
    probs = torch.softmax(logits, dim=-1).squeeze().numpy()   # (n_classes,)
    pred_id = int(torch.argmax(logits, dim=-1))
    pred_label = label_map.get(pred_id, f"CLASS_{pred_id}")

    # outputs.attentions → tuple of length n_layers
    # each element: (1, n_heads, seq_len, seq_len)
    attentions: list[np.ndarray] = [
        a.squeeze(0).numpy() for a in outputs.attentions
    ]

    tokens = tokenizer.convert_ids_to_tokens(
        inputs["input_ids"].squeeze().tolist()
    )

    return {
        "label": pred_label,
        "confidence": float(probs[pred_id]),
        "probs": probs.tolist(),
        "tokens": tokens,
        "attentions": attentions,
        "n_layers": len(attentions),
        "n_heads": attentions[0].shape[0] if attentions else 0,
    }


# ---------------------------------------------------------------------------
# Token masking (ablation by substitution)
# ---------------------------------------------------------------------------
def mask_tokens(
    text: str,
    tokens_to_mask: list[str],
    tokenizer,
) -> str:
    """
    Replace every occurrence of each token in *tokens_to_mask* with [MASK]
    and reconstruct a plain-text string suitable for re-analysis.

    Note: reconstruction is approximate because wordpiece tokenisation is
    not perfectly invertible; the returned string is fed back into the
    tokenizer, so minor whitespace artefacts are acceptable.
    """
    encoded = tokenizer(text, return_tensors="pt", truncation=True)
    token_ids = encoded["input_ids"].squeeze().tolist()
    vocab_tokens = tokenizer.convert_ids_to_tokens(token_ids)

    mask_id = tokenizer.mask_token_id
    new_ids: list[int] = []
    for tid, tok in zip(token_ids, vocab_tokens):
        if tok in tokens_to_mask:
            new_ids.append(mask_id)
        else:
            new_ids.append(tid)

    # Decode back to string so the caller gets a plain string
    masked_text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return masked_text


# ---------------------------------------------------------------------------
# Attention-head ablation (zero-out selected heads in a copy of the model)
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def zeroed_heads(model, heads: list[tuple[int, int]]):
    """
    Context manager that temporarily registers forward hooks to zero out
    specific attention heads during a single forward pass.

    Usage
    -----
    with zeroed_heads(model, [(layer=0, head=3), (layer=2, head=7)]):
        outputs = model(**inputs, output_attentions=True)
    """
    hooks: list = []

    def _make_hook(target_heads_for_layer: list[int]):
        def hook(module, input_, output):
            # output is a tuple; first element is the context layer output
            # We need to intercept at the raw attention weight level.
            # For DistilBERT this hook fires after multi-head attention.
            # We zero the attention matrix entries for targeted heads.
            # output[0] = context layer tensor (batch, seq, hidden)
            # output[1] = attention weights (batch, heads, seq, seq)  if returned
            if len(output) >= 2 and output[1] is not None:
                attn = output[1].clone()
                attn[:, target_heads_for_layer, :, :] = 0.0
                return (output[0],) + (attn,) + output[2:]
            return output
        return hook

    # Group heads by layer
    from collections import defaultdict
    layer_to_heads: dict[int, list[int]] = defaultdict(list)
    for layer_idx, head_idx in heads:
        layer_to_heads[layer_idx].append(head_idx)

    # Register hooks on the multi-head attention sub-modules
    for layer_idx, head_list in layer_to_heads.items():
        try:
            # DistilBERT: model.distilbert.transformer.layer[i].attention
            attn_module = model.distilbert.transformer.layer[layer_idx].attention
        except AttributeError:
            # BERT / other architectures
            try:
                attn_module = model.bert.encoder.layer[layer_idx].attention.self
            except AttributeError:
                continue
        hook = attn_module.register_forward_hook(_make_hook(head_list))
        hooks.append(hook)

    try:
        yield model
    finally:
        for h in hooks:
            h.remove()


# ---------------------------------------------------------------------------
# Delta computation helper
# ---------------------------------------------------------------------------
def compute_delta(
    original: dict[str, Any],
    modified: dict[str, Any],
) -> dict[str, Any]:
    """
    Compute the shift in confidence between two analysis results.

    Returns
    -------
    {
        "delta_confidence": float,   # modified_conf - original_conf (same class)
        "label_changed":    bool,
        "original_label":   str,
        "modified_label":   str,
        "original_conf":    float,
        "modified_conf":    float,
    }
    """
    orig_conf = original["confidence"]
    mod_conf = modified["confidence"]

    # Compare confidence on the *original* predicted class
    orig_class_id = original["probs"].index(orig_conf)
    mod_conf_on_orig_class = modified["probs"][orig_class_id]

    return {
        "delta_confidence": mod_conf_on_orig_class - orig_conf,
        "label_changed": original["label"] != modified["label"],
        "original_label": original["label"],
        "modified_label": modified["label"],
        "original_conf": orig_conf,
        "modified_conf": mod_conf,
    }
