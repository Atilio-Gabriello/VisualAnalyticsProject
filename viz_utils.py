"""
viz_utils.py
------------
Pure visualisation helpers.  No Streamlit imports — keeps this layer testable
and reusable outside Streamlit.

Key outputs
-----------
- Plotly confidence gauge
- Plotly attention heatmap (layer x head view)
- HTML/CSS token-highlight block (the "attention map" over words)
- Plotly delta bar (original vs. modified confidence)
- Word-level importance bar chart (aggregated from subtokens)
- Word-level attention-coloured HTML
- Embedding / clustering scatter plot
- Source-wise metrics charts
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Stopwords & punctuation tokens to filter from importance views
# ---------------------------------------------------------------------------
STOPWORDS: set[str] = {
    # punctuation / sub-word artefacts
    ".", ",", ";", ":", "!", "?", "'", '"', "-", "--", "...", "(", ")",
    "[", "]", "{", "}", "/", "\\", "–", "—", "``", "''", "`",
    # RoBERTa byte-level tokens for punctuation
    "Ġ.", "Ġ,", "Ġ;", "Ġ:", "Ġ!", "Ġ?", "Ġ-", "Ġ(", "Ġ)", "Ġ/",
    # common English function / stop words
    "the", "a", "an", "and", "or", "but", "nor", "for", "yet", "so",
    "in", "on", "at", "to", "of", "by", "with", "from", "up", "out",
    "as", "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "can", "could", "must",
    "it", "its", "he", "she", "we", "they", "them", "his", "her",
    "our", "their", "my", "your", "this", "that", "these", "those",
    "i", "me", "you", "him", "us",
    "not", "no", "if", "then", "than", "also", "just", "about",
    "which", "who", "whom", "what", "when", "where", "how", "why",
    "all", "each", "every", "both", "few", "more", "most", "other",
    "some", "such", "only", "own", "same", "too", "very",
    "there", "here", "after", "before", "between", "into", "through",
    "during", "over", "under", "again", "further", "once",
}


def _is_stopword(token: str) -> bool:
    """Check if a token (raw or cleaned) is a stopword/punctuation."""
    cleaned = token.lstrip("\u0120#").lower()  # strip Ġ (RoBERTa) and ## (BERT)
    if cleaned in STOPWORDS:
        return True
    # Pure punctuation check
    if all(c in '.,;:!\'"?-–—()[]{}/<>\\`' for c in cleaned):
        return True
    return False


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
def _attention_colour(weight: float, label: str) -> str:
    """
    Map a normalised attention weight [0, 1] to a CSS rgba colour.
    Red tones for FAKE predictions, green tones for REAL.
    """
    if label == "FAKE":
        r, g, b = 220, 50, 50
    else:
        r, g, b = 30, 160, 80

    alpha = 0.08 + 0.82 * weight   # keep minimum visibility
    return f"rgba({r},{g},{b},{alpha:.2f})"


def _clean_token(token: str) -> str:
    """Strip leading wordpiece markers (Ġ for RoBERTa, ## for BERT-family) for display."""
    return token.lstrip("\u0120").lstrip("#")


# ---------------------------------------------------------------------------
# 1.  Confidence Gauge
# ---------------------------------------------------------------------------
def build_confidence_gauge(confidence: float, label: str) -> go.Figure:
    """
    Plotly indicator gauge showing prediction confidence.

    Parameters
    ----------
    confidence : float   Probability of the predicted class [0, 1].
    label      : str     "REAL" or "FAKE".
    """
    colour = "#e63946" if label == "FAKE" else "#2a9d8f"
    bg_colour = "#fff1f1" if label == "FAKE" else "#f0faf6"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(confidence * 100, 1),
            number={"suffix": "%", "font": {"size": 40}},
            title={
                "text": f"<b>{label}</b><br><span style='font-size:13px;color:gray'>Prediction Confidence</span>",
                "font": {"size": 18},
            },
            delta={
                "reference": 50,
                "increasing": {"color": colour},
                "decreasing": {"color": "#aaa"},
            },
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": colour, "thickness": 0.25},
                "bgcolor": "white",
                "borderwidth": 2,
                "bordercolor": colour,
                "steps": [
                    {"range": [0, 50], "color": "#f5f5f5"},
                    {"range": [50, 75], "color": "#ffe8cc"},
                    {"range": [75, 100], "color": "#ffcccc" if label == "FAKE" else "#ccf0e6"},
                ],
                "threshold": {
                    "line": {"color": colour, "width": 4},
                    "thickness": 0.8,
                    "value": confidence * 100,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor=bg_colour,
        height=280,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# 2.  Token Attention Highlight HTML
# ---------------------------------------------------------------------------
def build_attention_html(
    tokens: list[str],
    attention_weights: np.ndarray,
    label: str,
    show_special: bool = False,
    dim_stopwords: bool = False,
) -> str:
    """
    Build an HTML string where each token is wrapped in a <span> whose
    background colour reflects its aggregated attention weight.

    Parameters
    ----------
    tokens           : list[str]    Wordpiece tokens including [CLS]/[SEP].
    attention_weights: np.ndarray   1-D array of shape (seq_len,) — the weight
                                    assigned to each token (pre-normalised to [0,1]).
    label            : str          Used to choose colour scheme.
    show_special     : bool         Whether to render [CLS] and [SEP] tokens.
    """
    # Normalise to [0, 1]
    w = attention_weights.copy().astype(float)
    denom = w.max() - w.min()
    if denom > 1e-9:
        w = (w - w.min()) / denom
    else:
        w[:] = 0.5

    spans: list[str] = []
    for tok, weight in zip(tokens, w):
        if not show_special and tok in ("[CLS]", "[SEP]", "<s>", "</s>"):
            continue
        display = _clean_token(tok)
        is_stop = _is_stopword(tok)
        if dim_stopwords and is_stop:
            # Render stopwords in muted grey regardless of attention
            bg = "rgba(200,200,200,0.15)"
            border_col = bg
        else:
            bg = _attention_colour(float(weight), label)
            border_col = bg
        pct = int(weight * 100)
        span = (
            f'<span title="attention: {pct}%{" (stopword)" if is_stop else ""}" '
            f'style="background:{bg};border-radius:3px;padding:2px 6px;'
            f'margin:1px;display:inline-block;font-size:15px;color:#111;'
            f'border-bottom:2px solid {border_col};">'
            f"{display}</span>"
        )
        spans.append(span)

    body = " ".join(spans)
    html = (
        "<div style='line-height:2.4;font-family:Georgia,serif;"
        "padding:12px;background:#fafafa;border-radius:6px;"
        "border:1px solid #ddd;'>"
        + body
        + "</div>"
    )
    return html


# ---------------------------------------------------------------------------
# 3.  Per-layer / Per-head Attention Heatmap
# ---------------------------------------------------------------------------
def build_head_heatmap(
    attentions: list[np.ndarray],
    tokens: list[str],
    layer_idx: int,
    head_idx: int,
) -> go.Figure:
    """
    Full (seq_len × seq_len) attention matrix for a chosen layer and head.

    Parameters
    ----------
    attentions : list of np.ndarray   Each array: (n_heads, seq_len, seq_len).
    tokens     : list[str]
    layer_idx  : int
    head_idx   : int
    """
    matrix = attentions[layer_idx][head_idx]   # (seq_len, seq_len)
    clean_tokens = [_clean_token(t) for t in tokens]

    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=clean_tokens,
            y=clean_tokens,
            colorscale="Blues",
            showscale=True,
            hoverongaps=False,
            hovertemplate="From: <b>%{y}</b><br>To: <b>%{x}</b><br>Weight: %{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Attention Heatmap — Layer {layer_idx + 1}, Head {head_idx + 1}",
        xaxis={"title": "Key token", "tickangle": -45},
        yaxis={"title": "Query token", "autorange": "reversed"},
        height=500,
        margin=dict(l=80, r=20, t=60, b=100),
        font={"size": 11},
    )
    return fig


# ---------------------------------------------------------------------------
# 4.  Layer × Head summary heatmap  (mean attention entropy per head)
# ---------------------------------------------------------------------------
def build_layer_head_summary(attentions: list[np.ndarray]) -> go.Figure:
    """
    Grid of (n_layers × n_heads) cells.
    Cell colour = mean attention weight over all (query, key) pairs
    for that layer/head — a quick overview of which heads are "active."
    """
    n_layers = len(attentions)
    n_heads = attentions[0].shape[0]

    grid = np.zeros((n_layers, n_heads))
    for l_idx, attn in enumerate(attentions):
        for h_idx in range(n_heads):
            mat = attn[h_idx]
            # Use max-minus-min spread as a simple activity metric
            grid[l_idx, h_idx] = float(mat.max() - mat.min())

    fig = go.Figure(
        go.Heatmap(
            z=grid,
            x=[f"H{h+1}" for h in range(n_heads)],
            y=[f"L{l+1}" for l in range(n_layers)],
            colorscale="Viridis",
            colorbar={"title": "Activity"},
            hovertemplate="Layer %{y}, Head %{x}<br>Activity: %{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Layer × Head Activity Overview (max−min spread)",
        xaxis_title="Attention Head",
        yaxis_title="Transformer Layer",
        height=320,
        margin=dict(l=60, r=20, t=60, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# 5.  Delta / What-If confidence bar
# ---------------------------------------------------------------------------
def build_delta_bar(
    original_conf: float,
    modified_conf: float,
    original_label: str,
    modified_label: str,
) -> go.Figure:
    """
    Side-by-side horizontal bars showing original vs. modified confidence,
    with an annotation marking the delta.
    """
    orig_colour = "#e63946" if original_label == "FAKE" else "#2a9d8f"
    mod_colour = "#e63946" if modified_label == "FAKE" else "#2a9d8f"
    delta = modified_conf - original_conf
    delta_text = f"Δ = {delta:+.1%}"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=f"Original ({original_label})",
            x=[original_conf],
            y=["Confidence"],
            orientation="h",
            marker_color=orig_colour,
            opacity=0.7,
            text=[f"{original_conf:.1%}"],
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"Modified ({modified_label})",
            x=[modified_conf],
            y=["Confidence"],
            orientation="h",
            marker_color=mod_colour,
            opacity=0.95,
            text=[f"{modified_conf:.1%}"],
            textposition="inside",
        )
    )
    fig.update_layout(
        barmode="overlay",
        title=f"What-If Confidence Shift   {delta_text}",
        xaxis={"range": [0, 1], "tickformat": ".0%"},
        height=160,
        margin=dict(l=10, r=10, t=50, b=10),
        legend={"orientation": "h", "y": -0.3},
        font={"size": 12},
    )
    return fig


# ---------------------------------------------------------------------------
# 6.  Aggregate attention weight per token (used by the highlight map)
# ---------------------------------------------------------------------------
def aggregate_attention(
    attentions: list[np.ndarray],
    layer_idx: int | None = None,
    head_idx: int | None = None,
    aggregation: str = "mean",
) -> np.ndarray:
    """
    Collapse the full attention cube into a 1-D vector over tokens.

    Strategy
    --------
    1. Select layer(s) and head(s).
    2. For each selected (layer, head), take the *mean across query positions*
       → this gives how much each KEY token was attended to on average.
    3. Aggregate across selected (layer, head) pairs using `aggregation`.

    Parameters
    ----------
    attentions   : list of (n_heads, seq_len, seq_len)
    layer_idx    : if None, use all layers
    head_idx     : if None, use all heads
    aggregation  : "mean" | "max"

    Returns
    -------
    np.ndarray of shape (seq_len,) normalised to [0, 1]
    """
    selected: list[np.ndarray] = []

    for l_idx, layer_attn in enumerate(attentions):
        if layer_idx is not None and l_idx != layer_idx:
            continue
        n_heads = layer_attn.shape[0]
        for h_idx in range(n_heads):
            if head_idx is not None and h_idx != head_idx:
                continue
            # Mean across query dimension → shape (seq_len,)
            selected.append(layer_attn[h_idx].mean(axis=0))

    if not selected:
        seq_len = attentions[0].shape[-1]
        return np.ones(seq_len) / seq_len

    stacked = np.stack(selected, axis=0)   # (n_selected, seq_len)
    if aggregation == "max":
        agg = stacked.max(axis=0)
    else:
        agg = stacked.mean(axis=0)

    # Normalise to [0, 1]
    span = agg.max() - agg.min()
    if span > 1e-9:
        agg = (agg - agg.min()) / span
    return agg


# ---------------------------------------------------------------------------
# 7.  Word importance bar chart (top-N tokens by aggregated attention)
# ---------------------------------------------------------------------------
def build_word_importance_bar(
    tokens: list[str],
    weights: np.ndarray,
    top_n: int = 20,
    label: str = "FAKE",
    filter_stopwords: bool = True,
) -> go.Figure:
    """Horizontal bar chart of the top-N most-attended tokens."""
    special = {"[CLS]", "[SEP]", "<s>", "</s>", "<pad>"}
    pairs = [
        (_clean_token(t), float(w))
        for t, w in zip(tokens, weights)
        if t not in special
        and len(_clean_token(t)) >= 2
        and not (filter_stopwords and _is_stopword(t))
    ]
    # sort ascending for horizontal bars (bottom = highest)
    pairs.sort(key=lambda x: x[1])
    pairs = pairs[-top_n:]

    toks = [p[0] for p in pairs]
    vals = [p[1] for p in pairs]

    colour = "#e63946" if label == "FAKE" else "#2a9d8f"
    fig = go.Figure(
        go.Bar(
            x=vals, y=toks, orientation="h",
            marker_color=colour, opacity=0.85,
        )
    )
    fig.update_layout(
        title=f"Top-{top_n} Token Importance (Attention)",
        xaxis_title="Aggregated Attention Weight",
        yaxis_title="Token",
        height=max(300, top_n * 22),
        margin=dict(l=100, r=20, t=50, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# 8.  Confusion matrix heatmap
# ---------------------------------------------------------------------------
def build_confusion_matrix(
    cm: np.ndarray,
    labels: list[str] | None = None,
) -> go.Figure:
    """Annotated confusion-matrix heatmap from a sklearn-style matrix."""
    if labels is None:
        labels = [f"Class {i}" for i in range(cm.shape[0])]

    text = [[str(int(v)) for v in row] for row in cm]

    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale="Blues",
            showscale=True,
            text=text,
            texttemplate="%{text}",
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        yaxis_autorange="reversed",
        height=400,
        margin=dict(l=80, r=20, t=60, b=60),
    )
    return fig


# ---------------------------------------------------------------------------
# 9.  Leave-One-Out word importance bar chart
# ---------------------------------------------------------------------------
def build_loo_importance_bar(
    words: list[str],
    deltas: list[float],
    original_label: str,
    top_n: int = 25,
) -> go.Figure:
    """Horizontal bar chart showing confidence shift when each word is masked.

    *deltas* are signed: negative = masking moved prediction toward REAL,
    positive = masking moved prediction toward FAKE.
    Bars are sorted by absolute impact so the most influential words appear
    at the top.
    """
    # Pair, sort by absolute delta descending, take top_n
    pairs = sorted(
        zip(words, deltas), key=lambda p: abs(p[1]), reverse=True
    )[:top_n]
    # Reverse so largest bar is at the top of the horizontal chart
    pairs = pairs[::-1]

    labels = [p[0] for p in pairs]
    values = [p[1] for p in pairs]

    # Colour: red if masking increases FAKE confidence, green if decreases
    colours = ["#e63946" if v > 0 else "#2a9d8f" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values, y=labels, orientation="h",
            marker_color=colours, opacity=0.85,
        )
    )
    fig.update_layout(
        title=f"Top-{min(top_n, len(pairs))} Words by Masking Impact (LOO)",
        xaxis_title="Confidence Δ (FAKE prob shift when word is masked)",
        yaxis_title="Masked Word",
        height=max(350, min(top_n, len(pairs)) * 24),
        margin=dict(l=120, r=20, t=50, b=50),
    )
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
    return fig


# ---------------------------------------------------------------------------
# 10.  Cumulative masking line chart
# ---------------------------------------------------------------------------
def build_cumulative_masking_chart(
    words: list[str],
    fake_probs: list[float],
    original_fake_prob: float,
) -> go.Figure:
    """Line chart showing FAKE probability as words are cumulatively masked.

    Parameters
    ----------
    words : ordered list of words masked (most impactful first)
    fake_probs : FAKE probability after masking words[0..i] cumulatively
    original_fake_prob : baseline FAKE probability (no masking)
    """
    x_labels = ["(none)"] + [f"+{w}" for w in words]
    y_values = [original_fake_prob] + fake_probs

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(x_labels))),
        y=y_values,
        mode="lines+markers",
        marker=dict(size=7),
        line=dict(width=2.5),
        text=x_labels,
        hovertemplate="%{text}<br>FAKE prob: %{y:.4f}<extra></extra>",
    ))
    fig.add_hline(
        y=0.5, line_dash="dash", line_color="red", opacity=0.6,
        annotation_text="Decision boundary",
        annotation_position="top left",
    )
    fig.add_hline(
        y=original_fake_prob, line_dash="dot", line_color="gray", opacity=0.4,
        annotation_text="Original",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title="Cumulative Masking — FAKE Probability Curve",
        xaxis_title="Words masked (cumulative, most impactful first)",
        yaxis_title="P(FAKE)",
        yaxis_range=[-0.05, 1.05],
        xaxis=dict(
            tickvals=list(range(len(x_labels))),
            ticktext=x_labels,
            tickangle=45,
        ),
        height=420,
        margin=dict(l=60, r=20, t=50, b=100),
    )
    return fig


# ---------------------------------------------------------------------------
# 11.  Word Context Explorer — bidirectional attention for a selected token
# ---------------------------------------------------------------------------
def _find_token_indices(tokens: list[str], word: str) -> list[int]:
    """Return token indices whose cleaned text matches *word* (case-insensitive)."""
    word_low = word.lower()
    return [
        i for i, t in enumerate(tokens)
        if _clean_token(t).lower() == word_low
        and t not in ("[CLS]", "[SEP]", "<s>", "</s>", "<pad>")
    ]


def build_token_context_chart(
    tokens: list[str],
    attentions: list[np.ndarray],
    target_word: str,
    label: str,
    layer_idx: int | None = None,
    head_idx: int | None = None,
    aggregation: str = "mean",
    top_n: int = 20,
    filter_stopwords: bool = True,
) -> go.Figure | None:
    """Bi-directional attention bar chart for a selected token.

    Shows two horizontal bar series:
    - **Attends-to**: which other tokens the target word pays attention to
    - **Attended-by**: which other tokens pay attention to the target word

    Returns None if the target word is not found among the tokens.
    """
    indices = _find_token_indices(tokens, target_word)
    if not indices:
        return None

    # Collect per-token attention vectors across selected layers/heads
    attends_to_all: list[np.ndarray] = []   # target → others
    attended_by_all: list[np.ndarray] = []  # others → target

    for l_idx, layer_attn in enumerate(attentions):
        if layer_idx is not None and l_idx != layer_idx:
            continue
        n_heads = layer_attn.shape[0]
        for h_idx in range(n_heads):
            if head_idx is not None and h_idx != head_idx:
                continue
            mat = layer_attn[h_idx]  # (seq_len, seq_len)
            # Average across all token occurrences of target_word
            for idx in indices:
                attends_to_all.append(mat[idx])      # row: query=target
                attended_by_all.append(mat[:, idx])   # col: key=target

    if not attends_to_all:
        return None

    attends_to = np.stack(attends_to_all).mean(axis=0)
    attended_by = np.stack(attended_by_all).mean(axis=0)

    # Build pairs (token, score) filtering specials and optionally stopwords
    special = {"[CLS]", "[SEP]", "<s>", "</s>", "<pad>"}
    skip_indices = set(indices)  # exclude the target itself

    def _make_pairs(scores: np.ndarray) -> list[tuple[str, float]]:
        pairs = []
        for i, (tok, val) in enumerate(zip(tokens, scores)):
            if i in skip_indices or tok in special:
                continue
            if filter_stopwords and _is_stopword(tok):
                continue
            ct = _clean_token(tok)
            if len(ct) < 2:
                continue
            pairs.append((ct, float(val)))
        pairs.sort(key=lambda p: p[1], reverse=True)
        return pairs[:top_n]

    to_pairs = _make_pairs(attends_to)
    by_pairs = _make_pairs(attended_by)

    if not to_pairs and not by_pairs:
        return None

    # Build subplot with two horizontal bar charts
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            f'"{target_word}" attends to →',
            f'→ attend to "{target_word}"',
        ],
        horizontal_spacing=0.15,
    )

    colour_to = "#e63946" if label == "FAKE" else "#2a9d8f"
    colour_by = "#d4a017" if label == "FAKE" else "#457b9d"

    # Attends-to (left)
    if to_pairs:
        to_pairs_rev = to_pairs[::-1]
        fig.add_trace(
            go.Bar(
                x=[p[1] for p in to_pairs_rev],
                y=[p[0] for p in to_pairs_rev],
                orientation="h",
                marker_color=colour_to,
                opacity=0.85,
                name="Attends to",
                showlegend=False,
            ),
            row=1, col=1,
        )

    # Attended-by (right)
    if by_pairs:
        by_pairs_rev = by_pairs[::-1]
        fig.add_trace(
            go.Bar(
                x=[p[1] for p in by_pairs_rev],
                y=[p[0] for p in by_pairs_rev],
                orientation="h",
                marker_color=colour_by,
                opacity=0.85,
                name="Attended by",
                showlegend=False,
            ),
            row=1, col=2,
        )

    n_bars = max(len(to_pairs), len(by_pairs), 1)
    fig.update_layout(
        title=f'Context Attention for "{target_word}"',
        height=max(350, n_bars * 24),
        margin=dict(l=110, r=20, t=70, b=40),
    )
    return fig


def build_kwic_html(
    text: str,
    target_word: str,
    label: str,
    window: int = 80,
) -> str:
    """Key-Word-In-Context (KWIC) view: show each occurrence of *target_word*
    in its surrounding text with the keyword highlighted.

    Parameters
    ----------
    text        : original article text
    target_word : word to highlight
    label       : "FAKE" or "REAL" (determines highlight colour)
    window      : number of characters of context on each side
    """
    import re as _re
    pattern = _re.compile(
        r"\b" + _re.escape(target_word) + r"\b",
        _re.IGNORECASE,
    )
    matches = list(pattern.finditer(text))
    if not matches:
        return "<p style='color:gray;'>Word not found in article text.</p>"

    highlight_col = "#e63946" if label == "FAKE" else "#2a9d8f"
    rows: list[str] = []
    for m in matches:
        start = max(0, m.start() - window)
        end = min(len(text), m.end() + window)
        before = text[start:m.start()].replace("<", "&lt;")
        word = text[m.start():m.end()].replace("<", "&lt;")
        after = text[m.end():end].replace("<", "&lt;")
        prefix = "…" if start > 0 else ""
        suffix = "…" if end < len(text) else ""
        rows.append(
            f"<div style='padding:6px 10px;margin:4px 0;background:#fafafa;"
            f"border-left:3px solid {highlight_col};font-family:Georgia,serif;"
            f"font-size:14px;line-height:1.6;border-radius:3px;'>"
            f"{prefix}{before}"
            f"<span style='background:{highlight_col};color:white;padding:1px 5px;"
            f"border-radius:3px;font-weight:bold;'>{word}</span>"
            f"{after}{suffix}</div>"
        )
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# 12.  Word-level importance bar chart (aggregated from subtokens)
# ---------------------------------------------------------------------------
def build_word_importance_bar_aligned(
    word_weights: list[tuple[str, float]],
    top_n: int = 20,
    label: str = "FAKE",
    filter_stopwords: bool = True,
) -> go.Figure:
    """Horizontal bar chart of word-level importance (aggregated from subtokens).

    Parameters
    ----------
    word_weights : list of (word, weight) tuples from aggregate_word_weights
    """
    pairs = [
        (w, v) for w, v in word_weights
        if len(w.strip()) >= 2
        and not (filter_stopwords and _is_stopword(w))
    ]
    pairs.sort(key=lambda x: x[1])
    pairs = pairs[-top_n:]

    words = [p[0] for p in pairs]
    vals = [p[1] for p in pairs]

    colour = "#e63946" if label == "FAKE" else "#2a9d8f"
    fig = go.Figure(
        go.Bar(
            x=vals, y=words, orientation="h",
            marker_color=colour, opacity=0.85,
        )
    )
    fig.update_layout(
        title=f"Top-{top_n} Word Importance (Attention, word-level)",
        xaxis_title="Aggregated Attention Weight",
        yaxis_title="Word",
        height=max(300, min(top_n, len(pairs)) * 22),
        margin=dict(l=120, r=20, t=50, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# 13.  Word-level attention-coloured HTML
# ---------------------------------------------------------------------------
def build_word_attention_html(
    word_weights: list[tuple[str, float]],
    label: str,
    dim_stopwords: bool = False,
) -> str:
    """Build attention-coloured HTML at word level (not subtoken level).

    Parameters
    ----------
    word_weights : list of (word, weight) tuples from aggregate_word_weights
    """
    if not word_weights:
        return "<p style='color:gray;'>No word weights available.</p>"

    weights = [w for _, w in word_weights]
    w_min = min(weights)
    w_max = max(weights)
    denom = w_max - w_min
    if denom < 1e-9:
        norm_weights = [0.5] * len(weights)
    else:
        norm_weights = [(w - w_min) / denom for w in weights]

    spans: list[str] = []
    for (word, _), nw in zip(word_weights, norm_weights):
        is_stop = _is_stopword(word)
        if dim_stopwords and is_stop:
            bg = "rgba(200,200,200,0.15)"
            border_col = bg
        else:
            bg = _attention_colour(float(nw), label)
            border_col = bg
        pct = int(nw * 100)
        escaped_word = word.replace("<", "&lt;").replace(">", "&gt;")
        span = (
            f'<span title="attention: {pct}%{" (stopword)" if is_stop else ""}" '
            f'style="background:{bg};border-radius:3px;padding:2px 6px;'
            f'margin:1px;display:inline-block;font-size:15px;color:#111;'
            f'border-bottom:2px solid {border_col};">'
            f"{escaped_word}</span>"
        )
        spans.append(span)

    body = " ".join(spans)
    html = (
        "<div style='line-height:2.4;font-family:Georgia,serif;"
        "padding:12px;background:#fafafa;border-radius:6px;"
        "border:1px solid #ddd;'>"
        + body
        + "</div>"
    )
    return html


# ---------------------------------------------------------------------------
# 14.  Embedding / clustering scatter plot
# ---------------------------------------------------------------------------
def build_embedding_scatter(
    coords_2d: list[list[float]],
    color_values: list,
    color_label: str = "Label",
    texts: list[str] | None = None,
    sources: list[str] | None = None,
    title: str = "Article Embedding Scatter",
) -> go.Figure:
    """2D scatter plot of article embeddings colored by a categorical variable.

    Parameters
    ----------
    coords_2d : list of [x, y] pairs (from t-SNE or UMAP)
    color_values : list of category values for coloring (e.g. labels, sources)
    texts : hover text (article previews)
    """
    import plotly.express as px

    data = {
        "x": [c[0] for c in coords_2d],
        "y": [c[1] for c in coords_2d],
        color_label: [str(v) for v in color_values],
    }
    if texts:
        data["preview"] = [t[:150] + "…" if len(t) > 150 else t for t in texts]
    if sources:
        data["source"] = sources

    hover_data = {}
    if texts:
        hover_data["preview"] = True
    if sources:
        hover_data["source"] = True

    fig = px.scatter(
        data,
        x="x", y="y",
        color=color_label,
        hover_data=hover_data,
        title=title,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(
        xaxis_title="Dimension 1",
        yaxis_title="Dimension 2",
        height=550,
        margin=dict(l=50, r=20, t=60, b=50),
    )
    fig.update_traces(marker=dict(size=6, opacity=0.7))
    return fig


def build_embedding_scatter_continuous(
    coords_2d: list[list[float]],
    color_values: list[float],
    color_label: str = "Confidence",
    texts: list[str] | None = None,
    sources: list[str] | None = None,
    title: str = "Article Embedding Scatter",
) -> go.Figure:
    """2D scatter plot colored by a continuous variable (e.g. confidence)."""
    import plotly.express as px

    data = {
        "x": [c[0] for c in coords_2d],
        "y": [c[1] for c in coords_2d],
        color_label: color_values,
    }
    if texts:
        data["preview"] = [t[:150] + "…" if len(t) > 150 else t for t in texts]
    if sources:
        data["source"] = sources

    hover_data = {}
    if texts:
        hover_data["preview"] = True
    if sources:
        hover_data["source"] = True

    fig = px.scatter(
        data,
        x="x", y="y",
        color=color_label,
        hover_data=hover_data,
        title=title,
        color_continuous_scale="RdYlGn_r",
    )
    fig.update_layout(
        xaxis_title="Dimension 1",
        yaxis_title="Dimension 2",
        height=550,
        margin=dict(l=50, r=20, t=60, b=50),
    )
    fig.update_traces(marker=dict(size=6, opacity=0.7))
    return fig


# ---------------------------------------------------------------------------
# 15.  Source-wise metrics bar chart
# ---------------------------------------------------------------------------
def build_source_metrics_bar(per_source: dict) -> go.Figure:
    """Grouped bar chart showing accuracy/F1/precision/recall per source."""
    sources = list(per_source.keys())
    if not sources:
        fig = go.Figure()
        fig.update_layout(title="No source-level metrics available")
        return fig

    metrics = ["accuracy", "precision", "recall", "f1"]
    colours = ["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]

    fig = go.Figure()
    for metric, colour in zip(metrics, colours):
        fig.add_trace(go.Bar(
            name=metric.capitalize(),
            x=sources,
            y=[per_source[s].get(metric, 0) for s in sources],
            marker_color=colour,
            opacity=0.85,
        ))

    fig.update_layout(
        barmode="group",
        title="Per-Source Performance Metrics",
        xaxis_title="Source",
        yaxis_title="Score",
        yaxis_range=[0, 1.05],
        height=400,
        margin=dict(l=60, r=20, t=60, b=60),
    )
    return fig


# ---------------------------------------------------------------------------
# 16.  Confidence distribution histogram
# ---------------------------------------------------------------------------
def build_confidence_histogram(
    confidences: list[float],
    labels: list[str],
    title: str = "Confidence Distribution",
) -> go.Figure:
    """Overlapped histogram of model confidence for REAL vs FAKE predictions."""
    import plotly.express as px

    data = {"Confidence": confidences, "Predicted Label": labels}
    fig = px.histogram(
        data,
        x="Confidence",
        color="Predicted Label",
        nbins=30,
        barmode="overlay",
        opacity=0.7,
        title=title,
        color_discrete_map={"FAKE": "#e63946", "REAL": "#2a9d8f"},
    )
    fig.update_layout(
        height=350,
        margin=dict(l=50, r=20, t=60, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# 17.  Chunk probability bar chart
# ---------------------------------------------------------------------------
def build_chunk_probs_chart(
    chunk_probs: list[float],
    chunk_labels: list[str],
) -> go.Figure:
    """Bar chart showing per-chunk FAKE probability for chunked analysis."""
    colours = ["#e63946" if l == "FAKE" else "#2a9d8f" for l in chunk_labels]
    x_labels = [f"Chunk {i+1}" for i in range(len(chunk_probs))]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x_labels,
        y=chunk_probs,
        marker_color=colours,
        opacity=0.85,
        text=[f"{p:.1%}" for p in chunk_probs],
        textposition="auto",
    ))
    fig.add_hline(
        y=0.5, line_dash="dash", line_color="gray", opacity=0.5,
        annotation_text="Decision boundary",
    )
    fig.update_layout(
        title="Per-Chunk FAKE Probability",
        yaxis_title="P(FAKE)",
        yaxis_range=[0, 1.05],
        height=300,
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


# ---------------------------------------------------------------------------
# 18.  Inline diff HTML for text comparison
# ---------------------------------------------------------------------------
def build_diff_html(original: str, modified: str) -> str:
    """Build HTML showing inline diff between original and modified text.

    Changed words are highlighted: red strikethrough for removed,
    green bold for added/replaced.
    """
    import difflib

    orig_words = original.split()
    mod_words = modified.split()

    sm = difflib.SequenceMatcher(None, orig_words, mod_words)
    parts: list[str] = []

    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            parts.append(_html_escape(" ".join(orig_words[i1:i2])))
        elif op == "replace":
            old = _html_escape(" ".join(orig_words[i1:i2]))
            new = _html_escape(" ".join(mod_words[j1:j2]))
            parts.append(
                f'<span style="text-decoration:line-through;'
                f'padding:2px 4px;border-radius:3px;color:#e74c3c;font-weight:600;">{old}</span> '
                f'<span style="padding:2px 4px;border-radius:3px;'
                f'color:#27ae60;font-weight:700;text-decoration:underline;">{new}</span>'
            )
        elif op == "delete":
            old = _html_escape(" ".join(orig_words[i1:i2]))
            parts.append(
                f'<span style="text-decoration:line-through;'
                f'padding:2px 4px;border-radius:3px;color:#e74c3c;font-weight:600;">{old}</span>'
            )
        elif op == "insert":
            new = _html_escape(" ".join(mod_words[j1:j2]))
            parts.append(
                f'<span style="padding:2px 4px;border-radius:3px;'
                f'color:#27ae60;font-weight:700;text-decoration:underline;">{new}</span>'
            )

    body = " ".join(parts)
    return (
        '<div style="line-height:1.8;font-family:Georgia,serif;padding:12px;'
        'border-radius:6px;border:1px solid #555;font-size:14px;">'
        + body + '</div>'
    )


def _html_escape(text: str) -> str:
    """Escape HTML special characters."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
