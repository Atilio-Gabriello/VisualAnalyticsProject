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
<<<<<<< HEAD
import logging
=======
>>>>>>> 8026d7b66beff3dc481f8eff7375889d8a1aa64c
from typing import Any

import numpy as np
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ---------------------------------------------------------------------------
# Default model
# ---------------------------------------------------------------------------
<<<<<<< HEAD
# A RoBERTa-base model fine-tuned for fake-news detection.
# Label mapping: 0 → FAKE, 1 → TRUE  (verified against the model card).
DEFAULT_MODEL_NAME = "hamzab/roberta-fake-news-classification"
FALLBACK_LABEL_MAP = {0: "FAKE", 1: "TRUE"}
=======
# A DistilBERT model fine-tuned on a fake-news corpus (WELFake subset).
# Label mapping: 0 → REAL, 1 → FAKE  (verified against the model card).
DEFAULT_MODEL_NAME = "mrm8488/bert-tiny-finetuned-fake-news-detection"
FALLBACK_LABEL_MAP = {0: "REAL", 1: "FAKE"}
>>>>>>> 8026d7b66beff3dc481f8eff7375889d8a1aa64c


# ---------------------------------------------------------------------------
# Model loading (cached so Streamlit doesn't reload on every interaction)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model weights…")
def load_model(model_name: str = DEFAULT_MODEL_NAME) -> tuple:
    """Return (tokenizer, model) cached across Streamlit reruns."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
<<<<<<< HEAD
    # Suppress the UNEXPECTED key warning for position_ids
    logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
=======
>>>>>>> 8026d7b66beff3dc481f8eff7375889d8a1aa64c
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        output_attentions=True,   # make sure attention tensors are returned
    )
<<<<<<< HEAD
    logging.getLogger("transformers.modeling_utils").setLevel(logging.WARNING)
=======
>>>>>>> 8026d7b66beff3dc481f8eff7375889d8a1aa64c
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
<<<<<<< HEAD


# ═══════════════════════════════════════════════════════════════════════════
#  PoC Backend Logic — Inference, Masking, Synonym Substitution
# ═══════════════════════════════════════════════════════════════════════════

import re  # needed for word-boundary synonym substitution
from nltk.corpus import wordnet as wn


# ── WordNet synonym / antonym lookup ──────────────────────────────────────

def get_synonyms(word: str, max_results: int = 10) -> list[str]:
    """Return a deduplicated list of WordNet synonyms for *word*."""
    synonyms: list[str] = []
    seen: set[str] = {word.lower()}
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            name = lemma.name().replace("_", " ")
            if name.lower() not in seen:
                seen.add(name.lower())
                synonyms.append(name)
            if len(synonyms) >= max_results:
                return synonyms
    return synonyms


def get_antonyms(word: str, max_results: int = 10) -> list[str]:
    """Return a deduplicated list of WordNet antonyms for *word*."""
    antonyms: list[str] = []
    seen: set[str] = {word.lower()}
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            for ant in lemma.antonyms():
                name = ant.name().replace("_", " ")
                if name.lower() not in seen:
                    seen.add(name.lower())
                    antonyms.append(name)
                if len(antonyms) >= max_results:
                    return antonyms
    return antonyms


def get_model_outputs(
    text: str,
    model,
    tokenizer,
    max_length: int = 512,
) -> tuple[float, tuple]:
    """
    Run a single forward pass on *text* and return the model's confidence
    that the article is **FAKE**, together with the raw attention weights.

    Parameters
    ----------
    text : str
        The raw article string (not yet tokenised).
    model : transformers.PreTrainedModel
        A fine-tuned BERT / DistilBERT sequence-classification model.
        Must have been loaded with ``output_attentions=True``.
    tokenizer : transformers.PreTrainedTokenizer
        The tokenizer that matches *model*.
    max_length : int, optional
        Maximum number of tokens (default 512).  Longer inputs are truncated.

    Returns
    -------
    fake_prob : float
        Softmax probability assigned to the **FAKE** class (label-id 1).
        A value close to 1.0 means the model is very confident the text is
        fabricated; close to 0.0 means it considers it real.
    attentions : tuple[torch.Tensor, ...]
        One tensor per transformer layer.  Each tensor has the shape
        ``(1, n_heads, seq_len, seq_len)`` — the raw attention weights
        before any aggregation.  For DistilBERT there are 6 layers;
        for BERT-base there are 12.

    Notes
    -----
    * Inference is wrapped in ``torch.no_grad()`` to save memory and
      prevent gradient computation — this is a read-only evaluation.
    * The label map is resolved dynamically from the model's config so
      the function is not hard-coded to a single checkpoint.
    """

    # --- 1. Tokenise the raw text into model-ready tensors ----------------
    #     return_tensors="pt"  → PyTorch tensors
    #     truncation=True      → clip to max_length
    #     padding=False        → no padding (single sample, variable length)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
        padding=False,
    )

    # --- 2. Forward pass with attention capture ---------------------------
    #     torch.no_grad() disables autograd — we only need inference here.
    #     output_attentions=True tells the model to return the full
    #     attention-weight tensors from every layer.
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    # --- 3. Extract the softmax probability for the FAKE class ------------
    #     outputs.logits has shape (1, n_classes).
    #     We apply softmax over the class dimension to get probabilities.
    logits = outputs.logits                                 # (1, n_classes)
    probs = torch.softmax(logits, dim=-1).squeeze()         # (n_classes,)

    # Resolve which index corresponds to "FAKE".
    # The model's id2label maps int → str, so we search for the FAKE entry.
    label_map = _resolve_label_map(model)                   # {0: "REAL", 1: "FAKE"}
    fake_class_id = next(
        (idx for idx, lbl in label_map.items() if lbl.upper() == "FAKE"),
        1,  # sensible default: index 1 is FAKE in most binary classifiers
    )

    fake_prob = float(probs[fake_class_id])                 # scalar float

    # --- 4. Collect attention tensors ------------------------------------
    #     outputs.attentions is a tuple of tensors, one per transformer layer.
    #     We return the tuple as-is to keep full fidelity for downstream
    #     visualisation (heatmaps, head-importance metrics, etc.).
    attentions = outputs.attentions                         # tuple of tensors

    return fake_prob, attentions


def mask_word(
    text: str,
    target_word: str,
    tokenizer,
) -> str:
    """
    Replace every occurrence of *target_word* in *text* with the literal
    string ``[MASK]`` — producing a new string ready for re-tokenisation.

    Parameters
    ----------
    text : str
        The original article text.
    target_word : str
        The word to mask out (matched with regex word boundaries so that
        e.g. "war" does not clobber "warning").
    tokenizer : transformers.PreTrainedTokenizer
        Used only to obtain the canonical mask-token string (``[MASK]``).

    Returns
    -------
    masked_text : str
        A copy of *text* where each whole-word occurrence of *target_word*
        has been replaced by ``[MASK]``.

    Design rationale
    ----------------
    We perform the substitution **before** tokenisation (i.e. on the raw
    string) rather than after.  This means:
      * The ``[MASK]`` token occupies the same positional slot the original
        word would have, preserving the sequence length and positional
        embeddings as closely as possible.
      * The tokenizer will later split ``[MASK]`` into a single special
        token (token-id 103 for BERT), so positional alignment is kept.
    """

    # Get the canonical mask-token string from the tokenizer.
    # For BERT/DistilBERT this is "[MASK]".
    mask_token = tokenizer.mask_token          # e.g. "[MASK]"

    # Build a regex that matches the *exact* word, respecting word
    # boundaries (\b) and ignoring case so "War" matches "war".
    pattern = re.compile(
        r"\b" + re.escape(target_word) + r"\b",
        re.IGNORECASE,
    )

    # Perform the substitution on the raw string.
    masked_text = pattern.sub(mask_token, text)

    return masked_text


def substitute_synonym(
    text: str,
    target_word: str,
    synonym: str,
) -> str:
    """
    Replace every whole-word occurrence of *target_word* in *text* with
    *synonym*, using regex word boundaries for precise matching.

    Parameters
    ----------
    text : str
        The original article text.
    target_word : str
        The word to replace (matched case-insensitively with ``\\b``).
    synonym : str
        The replacement word / phrase.

    Returns
    -------
    new_text : str
        A copy of *text* with all occurrences of *target_word* swapped
        for *synonym*.

    Notes
    -----
    * ``re.IGNORECASE`` ensures "Government", "government", and
      "GOVERNMENT" are all matched.
    * ``re.escape()`` guards against target words that happen to contain
      regex-special characters (e.g. periods, parentheses).
    * The substitution is done **before** tokenisation so the new word
      naturally flows through the tokenizer without any post-hoc patching.
    """

    # Compile a case-insensitive pattern anchored on word boundaries.
    pattern = re.compile(
        r"\b" + re.escape(target_word) + r"\b",
        re.IGNORECASE,
    )

    # Replace all matches with the provided synonym.
    new_text = pattern.sub(synonym, text)

    return new_text


def run_what_if_scenario(
    text: str,
    perturbation_type: str,
    target_word: str,
    model,
    tokenizer,
    synonym: str = "",
) -> dict:
    """
    The VA feedback loop: run the original text through inference, apply
    a perturbation (mask or synonym), re-run inference, and return the
    full before/after comparison including the delta.

    *target_word* can contain multiple words separated by commas
    (e.g. ``"conspiracy, chemicals, FACT"``).  Each word will be masked
    independently.  For synonym mode only the first word is replaced.
    """

    # --- 1. Inference on original text -----------------------------------
    original_fake_prob, original_attentions = get_model_outputs(
        text, model, tokenizer,
    )
    original_label = "FAKE" if original_fake_prob >= 0.5 else "REAL"

    # --- 2. Parse target words (support comma-separated list) ------------
    words = [w.strip() for w in target_word.split(",") if w.strip()]

    # --- 3. Apply the chosen perturbation --------------------------------
    if perturbation_type == "mask":
        new_text = text
        for w in words:
            new_text = mask_word(new_text, w, tokenizer)
    elif perturbation_type == "synonym":
        # Synonym only replaces the first word in the list
        new_text = substitute_synonym(text, words[0], synonym)
    else:
        raise ValueError(f"Unknown perturbation_type: {perturbation_type!r}")

    # --- 4. Inference on perturbed text ----------------------------------
    new_fake_prob, new_attentions = get_model_outputs(
        new_text, model, tokenizer,
    )
    new_label = "FAKE" if new_fake_prob >= 0.5 else "REAL"

    # --- 5. Compute the delta (shift in FAKE confidence) -----------------
    delta = new_fake_prob - original_fake_prob

    return {
        "original_text": text,
        "original_fake_prob": original_fake_prob,
        "original_label": original_label,
        "original_attentions": original_attentions,
        "new_text": new_text,
        "new_fake_prob": new_fake_prob,
        "new_label": new_label,
        "delta": delta,
        "perturbation_type": perturbation_type,
        "target_word": target_word,
    }
=======
>>>>>>> 8026d7b66beff3dc481f8eff7375889d8a1aa64c
