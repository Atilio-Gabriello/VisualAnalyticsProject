"""
app.py
------
Fake News Classifier Auditor — Streamlit Visual Analytics Dashboard

Tabs:
  1. Model Info & Results — model card, predictions, attention maps
  2. What-If: Masking & Importance — mask words, see importance ranking
  3. Synonym Replacement — swap words with WordNet synonyms
  4. Antonym Replacement — swap words with WordNet antonyms
  5. Evaluation & Exploration — metrics, source analysis, embeddings, model info

Run with:
    streamlit run app.py
"""

import streamlit as st

# ── Page config must be the very first Streamlit call ────────────────────────
st.set_page_config(
    page_title="Fake News Classifier Auditor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

import re
import numpy as np
import pandas as pd
import torch

import data_utils as du
import model_utils as mu
import viz_utils as vz

# ── Load model once (cached by @st.cache_resource) ───────────────────────────
tokenizer, model = mu.load_model()


# ═════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═════════════════════════════════════════════════════════════════════════════
def _extract_words(text: str, exclude_stopwords: bool = False) -> list[str]:
    """Return unique words (>=2 chars) from raw text."""
    words = re.findall(r"[A-Za-z]{2,}", text)
    seen: set[str] = set()
    unique: list[str] = []
    for w in words:
        low = w.lower()
        if low not in seen:
            if exclude_stopwords and vz._is_stopword(w):
                continue
            seen.add(low)
            unique.append(w)
    return unique


def _extract_words_with_synonyms(text: str, exclude_stopwords: bool = False) -> list[str]:
    """Return unique words that have at least one WordNet synonym."""
    words = _extract_words(text, exclude_stopwords=exclude_stopwords)
    return [w for w in words if mu.get_synonyms(w, max_results=1)]


def _extract_words_with_antonyms(text: str, exclude_stopwords: bool = False) -> list[str]:
    """Return unique words that have at least one WordNet antonym."""
    words = _extract_words(text, exclude_stopwords=exclude_stopwords)
    return [w for w in words if mu.get_antonyms(w, max_results=1)]


@st.cache_data(show_spinner=False)
def _quick_classify(text: str) -> tuple[str, float]:
    """Return (predicted_label, confidence) for a single article. Cached."""
    tokenizer, model = mu.load_model()
    inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=False)
    probs = torch.softmax(outputs.logits, dim=-1).squeeze()
    pred_id = int(torch.argmax(probs))
    label_map = mu._resolve_label_map(model)
    return label_map.get(pred_id, f"CLASS_{pred_id}"), float(probs[pred_id])


# ═════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🔍 Classifier Auditor")
    st.caption("Visual Analytics · Master's Course")
    st.divider()

    # ── Data source ──────────────────────────────────────────────────────────
    st.subheader("📂 Test Articles")
    n_samples = st.slider("# articles to browse", 4, 50, 10)
    seed = st.number_input("Random seed", value=1, step=1)

    # Source filter
    available_sources = du.get_sources("test")
    source_filter = st.selectbox(
        "Filter by source",
        options=["All"] + available_sources,
        index=0,
        help="Show only articles from a specific dataset source.",
    )

    # Article filter mode
    filter_mode = st.selectbox(
        "Article filter",
        options=["All", "Low confidence", "Misclassified", "LIAR only",
                 "Has synonyms", "Has antonyms"],
        index=1,
        help="Filter to interesting subsets of articles.",
    )

    # Load articles — sample a larger pool when filtering so we have enough matches
    _src = None if source_filter == "All" else source_filter
    _pool_size = n_samples * 5 if filter_mode != "All" else n_samples
    _article_pool = du.get_random_articles_filtered(
        "test", n=_pool_size, seed=int(seed), source=_src
    )

    # Apply article-level filters
    if filter_mode == "All":
        articles = _article_pool[:n_samples]
    elif filter_mode == "LIAR only":
        articles = [a for a in _article_pool if a.get("source") == "LIAR"][:n_samples]
    elif filter_mode == "Has synonyms":
        articles = [a for a in _article_pool if _extract_words_with_synonyms(a["text"])][:n_samples]
    elif filter_mode == "Has antonyms":
        articles = [a for a in _article_pool if _extract_words_with_antonyms(a["text"])][:n_samples]
    elif filter_mode in ("Misclassified", "Low confidence"):
        with st.spinner("Classifying articles…"):
            for a in _article_pool:
                pred_label, confidence = _quick_classify(a["text"])
                a["pred_label"] = pred_label
                a["pred_confidence"] = confidence
        if filter_mode == "Misclassified":
            candidates = [a for a in _article_pool if a["pred_label"] != a["label"]]
            candidates.sort(key=lambda a: a["pred_confidence"], reverse=True)
            articles = candidates[:n_samples]
        else:  # Low confidence
            candidates = [a for a in _article_pool if a["pred_confidence"] < 0.7]
            candidates.sort(key=lambda a: a["pred_confidence"])
            articles = candidates[:n_samples]
    else:
        articles = _article_pool[:n_samples]

    if not articles:
        st.warning(f"No articles match filter '{filter_mode}'. Showing all.")
        articles = _article_pool[:n_samples]

    article_labels = [du.article_display_name(a) for a in articles]
    selected_article_idx = st.selectbox(
        "Article",
        options=range(len(articles)),
        format_func=lambda i: article_labels[i],
    )
    selected_article = articles[selected_article_idx]

    st.divider()
    st.subheader("✂️ Text Preprocessing")
    strip_sources = st.checkbox(
        "Strip source / outlet names",
        value=True,
        help="Remove datelines like 'WASHINGTON (Reuters) -' and outlet "
             "names that can leak FAKE/REAL signal to the model.",
    )
    strip_urls = st.checkbox("Strip URLs", value=True)
    strip_emails = st.checkbox("Strip emails", value=True)
    strip_handles = st.checkbox("Strip @handles", value=True)
    strip_bylines = st.checkbox("Strip bylines", value=True,
                                help="Remove 'By FirstName LastName' patterns.")

    use_chunking = st.checkbox(
        "Use chunked analysis for long texts",
        value=False,
        help="Split long texts into overlapping windows instead of truncating. "
             "Slower but more thorough for long articles.",
    )
    if use_chunking:
        chunk_agg = st.radio(
            "Chunk aggregation",
            ["mean", "max", "weighted_mean"],
            help="How to combine predictions across chunks.",
        )
    else:
        chunk_agg = "mean"

    max_words = st.slider(
        "Max words (for truncation mode)",
        100, 2000, 400, step=50,
        help="Truncate very long articles to this many words before "
             "analysis. RoBERTa's context window is 512 tokens "
             "(approx 350-400 words).",
    )

    if st.button("📋 Load Article", use_container_width=True):
        _loaded_text = selected_article["text"]
        _loaded_text = du.clean_text(
            _loaded_text,
            strip_sources=strip_sources,
            strip_urls=strip_urls,
            strip_emails=strip_emails,
            strip_handles=strip_handles,
            strip_bylines=strip_bylines,
        )
        if not use_chunking:
            _loaded_text = du.truncate_text(_loaded_text, max_words=max_words)
        st.session_state["article_text"] = _loaded_text
        st.session_state["main_text_area"] = _loaded_text
        st.session_state["article_source"] = selected_article.get("source", "")
        st.session_state["article_true_label"] = selected_article.get("label", "")
        st.session_state["result"] = None
        for key in ["masked_result", "syn_result", "ant_result",
                     "loo_words", "loo_deltas", "cum_words", "cum_probs",
                     "cum_orig_prob"]:
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    st.subheader("🎛️ Attention Options")
    aggregation_mode = st.radio("Aggregation", ["mean", "max"])
    show_special_tokens = st.checkbox("Show [CLS] / [SEP]", value=False)
    filter_stopwords = st.checkbox(
        "Filter stopwords & punctuation",
        value=True,
        help="Dim stopwords in attention maps and exclude them from "
             "importance charts and word selectors.",
    )
    use_word_alignment = st.checkbox(
        "Word-level alignment",
        value=True,
        help="Aggregate subtoken attention to word level for cleaner display. "
             "When off, shows raw subtoken-level importance.",
    )

    st.divider()
    st.caption(f"Model: `{mu.DEFAULT_MODEL_NAME}`")


# ═════════════════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALISATION
# ═════════════════════════════════════════════════════════════════════════════
if "article_text" not in st.session_state:
    st.session_state["article_text"] = selected_article["text"]
if "result" not in st.session_state:
    st.session_state["result"] = None


# ═════════════════════════════════════════════════════════════════════════════
#  HEADER
# ═════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <h1 style='margin-bottom:0'>🔍 Fake News Classifier Auditor</h1>
    <p style='color:gray;margin-top:4px'>
        Explore attention, mask tokens, and substitute words to understand
        how a RoBERTa transformer classifies fake news.
    </p>
    """,
    unsafe_allow_html=True,
)
st.divider()


# ─── Tab layout ─────────────────────────────────────────────────────────────
tab_info, tab_whatif, tab_synonym, tab_antonym, tab_eval = st.tabs([
    "📊 Model Info & Results",
    "🔬 What-If: Masking & Importance",
    "🔄 Synonym Replacement",
    "🔀 Antonym Replacement",
    "📈 Evaluation & Exploration",
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — MODEL INFO & RESULTS
# ══════════════════════════════════════════════════════════════════════════════
with tab_info:
    # ── Article analysis ──────────────────────────────────────────────────────
    st.subheader("Article Analysis")
    col_text, col_gauge = st.columns([3, 2], gap="large")

    with col_text:
        article_text = st.text_area(
            "Article text (edit freely)",
            value=st.session_state["article_text"],
            height=200,
            key="main_text_area",
        )
        st.session_state["article_text"] = article_text

        # Token count info
        token_count = mu.get_token_count(article_text, tokenizer)
        src_info = st.session_state.get("article_source", "")
        true_lbl = st.session_state.get("article_true_label", "")
        info_parts = [f"**Tokens:** {token_count}"]
        if token_count > 512:
            info_parts.append("⚠️ Exceeds 512 token limit")
            if use_chunking:
                info_parts.append("(chunking enabled)")
            else:
                info_parts.append("(will be truncated)")
        if src_info:
            info_parts.append(f"**Source:** {src_info}")
        if true_lbl:
            info_parts.append(f"**True label:** {true_lbl}")
        st.caption(" · ".join(info_parts))

        analyse_clicked = st.button(
            "▶ Run Analysis", type="primary", use_container_width=True
        )

    if analyse_clicked:
        with st.spinner("Running forward pass…"):
            if use_chunking and token_count > 512:
                result = mu.analyze_article_chunked(
                    article_text, tokenizer, model,
                    aggregation=chunk_agg,
                )
            else:
                result = mu.analyze_article(article_text, tokenizer, model)
                fake_id = mu.get_fake_class_id(model)
                result["fake_prob"] = result["probs"][fake_id]
                result["n_chunks"] = 1
                result["total_tokens"] = token_count
                result["truncated"] = token_count > 512
                result["chunk_probs"] = [result["probs"][fake_id]]
                result["chunk_labels"] = [result["label"]]
        st.session_state["result"] = result
        for key in ["masked_result", "syn_result", "ant_result",
                     "loo_words", "loo_deltas", "cum_words", "cum_probs",
                     "cum_orig_prob"]:
            st.session_state.pop(key, None)
        st.rerun()

    with col_gauge:
        st.markdown("**Prediction**")
        if st.session_state["result"] is not None:
            res = st.session_state["result"]
            st.plotly_chart(
                vz.build_confidence_gauge(res["confidence"], res["label"]),
                use_container_width=True,
            )
            c1, c2 = st.columns(2)
            c1.metric("Predicted Class", res["label"])
            c2.metric("Confidence", f"{res['confidence']:.2%}")

            # Chunk info
            n_chunks = res.get("n_chunks", 1)
            if n_chunks > 1:
                st.info(f"Analyzed in **{n_chunks} chunks** "
                        f"({res.get('total_tokens', '?')} total tokens)")
                st.plotly_chart(
                    vz.build_chunk_probs_chart(
                        res["chunk_probs"], res["chunk_labels"]
                    ),
                    use_container_width=True,
                )
            elif res.get("truncated"):
                st.warning(f"Text truncated from {res.get('total_tokens', '?')} "
                           f"to 512 tokens.")
        else:
            st.info("Press **▶ Run Analysis** to see the prediction.")

    # ── Attention highlight + layer×head grid ─────────────────────────────────
    if st.session_state["result"] is not None:
        res = st.session_state["result"]
        st.divider()
        st.subheader("Attention Highlight Map")

        col_l, col_h = st.columns(2)
        with col_l:
            layer_choice = st.selectbox(
                "Layer",
                ["All"] + [f"Layer {i+1}" for i in range(res["n_layers"])],
                key="info_layer",
            )
        with col_h:
            head_choice = st.selectbox(
                "Head",
                ["All"] + [f"Head {i+1}" for i in range(res["n_heads"])],
                key="info_head",
            )

        l_idx = None if layer_choice == "All" else int(layer_choice.split()[1]) - 1
        h_idx = None if head_choice == "All" else int(head_choice.split()[1]) - 1

        weights = vz.aggregate_attention(
            res["attentions"], l_idx, h_idx, aggregation=aggregation_mode
        )

        if use_word_alignment:
            alignment = mu.build_word_token_alignment(article_text, tokenizer)
            word_weights = mu.aggregate_word_weights(weights, alignment)
            html = vz.build_word_attention_html(
                word_weights, res["label"],
                dim_stopwords=filter_stopwords,
            )
        else:
            html = vz.build_attention_html(
                res["tokens"], weights, res["label"],
                show_special=show_special_tokens,
                dim_stopwords=filter_stopwords,
            )
        st.markdown(html, unsafe_allow_html=True)

        st.divider()
        st.subheader("Layer × Head Activity Overview")
        st.plotly_chart(
            vz.build_layer_head_summary(res["attentions"]),
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — WHAT-IF: MASKING & IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab_whatif:
    st.subheader("🔬 What-If: Word Masking & Importance")

    if st.session_state["result"] is None:
        st.warning("Run the analysis on the **Model Info & Results** tab first.")
    else:
        orig_res = st.session_state["result"]
        article_text = st.session_state["article_text"]

        # ── Word importance bar chart ─────────────────────────────────────────
        st.markdown("#### Word Importance (by Attention)")
        weights = vz.aggregate_attention(
            orig_res["attentions"], aggregation=aggregation_mode
        )

        if use_word_alignment:
            alignment = mu.build_word_token_alignment(article_text, tokenizer)
            word_weights = mu.aggregate_word_weights(weights, alignment)
            st.plotly_chart(
                vz.build_word_importance_bar_aligned(
                    word_weights, top_n=20, label=orig_res["label"],
                    filter_stopwords=filter_stopwords,
                ),
                use_container_width=True,
            )
        else:
            st.plotly_chart(
                vz.build_word_importance_bar(
                    orig_res["tokens"], weights, top_n=20, label=orig_res["label"],
                    filter_stopwords=filter_stopwords,
                ),
                use_container_width=True,
            )

        # ── Importance-coloured text ──────────────────────────────────────────
        st.markdown("#### Attention-Coloured Text")
        if use_word_alignment:
            alignment = mu.build_word_token_alignment(article_text, tokenizer)
            word_weights = mu.aggregate_word_weights(weights, alignment)
            html = vz.build_word_attention_html(
                word_weights, orig_res["label"],
                dim_stopwords=filter_stopwords,
            )
        else:
            html = vz.build_attention_html(
                orig_res["tokens"], weights, orig_res["label"],
                show_special=show_special_tokens,
                dim_stopwords=filter_stopwords,
            )
        st.markdown(html, unsafe_allow_html=True)

        st.divider()

        # ── Word Context Explorer ─────────────────────────────────────────────
        st.markdown("#### 🔍 Word Context Explorer")
        st.caption(
            "Select an important word to see **why** the model finds it "
            "important: its surrounding sentences (KWIC) and which other "
            "tokens it attends to / is attended by."
        )

        # Build a sorted list of content words by attention weight
        _ctx_pairs = [
            (vz._clean_token(t), float(w))
            for t, w in zip(orig_res["tokens"], weights)
            if t not in ("[CLS]", "[SEP]", "<s>", "</s>", "<pad>")
            and len(vz._clean_token(t)) >= 2
            and not (filter_stopwords and vz._is_stopword(t))
        ]
        _ctx_seen: set[str] = set()
        _ctx_words: list[str] = []
        for tok, _ in sorted(_ctx_pairs, key=lambda p: p[1], reverse=True):
            low = tok.lower()
            if low not in _ctx_seen:
                _ctx_seen.add(low)
                _ctx_words.append(tok)

        ctx_word = st.selectbox(
            "Word to inspect",
            options=_ctx_words[:50],
            key="ctx_word_select",
        )

        if ctx_word:
            # KWIC view — show the word in its original textual context
            st.markdown("**Keyword in Context (KWIC)**")
            kwic_html = vz.build_kwic_html(
                article_text, ctx_word, orig_res["label"],
            )
            st.markdown(kwic_html, unsafe_allow_html=True)

            # Bidirectional attention chart
            ctx_chart = vz.build_token_context_chart(
                orig_res["tokens"],
                orig_res["attentions"],
                ctx_word,
                orig_res["label"],
                aggregation=aggregation_mode,
                filter_stopwords=filter_stopwords,
            )
            if ctx_chart is not None:
                st.plotly_chart(ctx_chart, use_container_width=True)
            else:
                st.info("Token not found in the model's tokenised input.")

        st.divider()

        # ── Leave-One-Out word importance scan ───────────────────────────────
        st.markdown("#### 🔎 Leave-One-Out (LOO) Word Importance Scan")
        st.caption(
            "Automatically masks each word one at a time, re-runs inference, "
            "and measures the confidence shift — revealing which specific words "
            "actually influence the model's decision."
        )
        loo_top_n = st.slider(
            "Max words to scan", 20, 100, 40, step=10, key="loo_top_n",
            help="Limits the scan to the N most-attended words for speed.",
        )

        if st.button("▶ Run LOO Scan", type="primary", key="loo_run"):
            scan_words = _extract_words(article_text, exclude_stopwords=True)
            # Prioritise by attention weight so we scan content words first
            token_weight_map: dict[str, float] = {}
            clean_toks = [vz._clean_token(t) for t in orig_res["tokens"]]
            for ct, w in zip(clean_toks, weights):
                low = ct.lower()
                if low not in token_weight_map:
                    token_weight_map[low] = float(w)
            scan_words.sort(
                key=lambda w: token_weight_map.get(w.lower(), 0), reverse=True
            )
            scan_words = scan_words[:loo_top_n]

            orig_fake_prob = orig_res["probs"][
                next(
                    i for i, p in enumerate(
                        mu._resolve_label_map(model).values()
                    ) if p.upper() == "FAKE"
                )
            ]

            progress = st.progress(0, text="Scanning…")
            loo_words: list[str] = []
            loo_deltas: list[float] = []
            for idx, word in enumerate(scan_words):
                masked_text = mu.mask_word(article_text, word, tokenizer)
                if masked_text == article_text:
                    continue  # word not actually present (regex boundary miss)
                r = mu.analyze_article(masked_text, tokenizer, model)
                new_fake_prob = r["probs"][
                    next(
                        i for i, p in enumerate(
                            mu._resolve_label_map(model).values()
                        ) if p.upper() == "FAKE"
                    )
                ]
                loo_words.append(word)
                loo_deltas.append(new_fake_prob - orig_fake_prob)
                progress.progress(
                    (idx + 1) / len(scan_words),
                    text=f"Scanning… {idx+1}/{len(scan_words)}"
                )
            progress.empty()

            st.session_state["loo_words"] = loo_words
            st.session_state["loo_deltas"] = loo_deltas
            st.rerun()

        if "loo_words" in st.session_state and st.session_state["loo_words"]:
            loo_words = st.session_state["loo_words"]
            loo_deltas = st.session_state["loo_deltas"]

            # Summary stats
            abs_deltas = [abs(d) for d in loo_deltas]
            max_impact = max(abs_deltas)
            most_impactful = loo_words[abs_deltas.index(max_impact)]
            flips = sum(
                1 for d in loo_deltas
                if (orig_res["label"] == "FAKE" and d < -orig_res["confidence"] + 0.5)
                or (orig_res["label"] == "TRUE" and d > 0.5 - (1 - orig_res["confidence"]))
            )

            s1, s2, s3 = st.columns(3)
            s1.metric("Words scanned", len(loo_words))
            s2.metric("Most impactful word", most_impactful)
            s3.metric("Label-flipping words", flips)

            st.plotly_chart(
                vz.build_loo_importance_bar(
                    loo_words, loo_deltas, orig_res["label"], top_n=25
                ),
                use_container_width=True,
            )

            with st.expander("Full LOO results table"):
                import pandas as pd
                loo_df = pd.DataFrame({
                    "Word": loo_words,
                    "FAKE prob Δ": loo_deltas,
                    "|Δ|": abs_deltas,
                }).sort_values("|Δ|", ascending=False).reset_index(drop=True)
                st.dataframe(loo_df, use_container_width=True)

            # ── Cumulative masking ────────────────────────────────────────────
            st.divider()
            st.markdown("#### 📈 Cumulative Masking")
            st.caption(
                "Progressively masks the most impactful words (from LOO) "
                "one by one and plots the FAKE probability curve. Shows at "
                "what point the model starts to change its mind."
            )
            cum_n = st.slider(
                "Words to mask cumulatively", 5, min(30, len(loo_words)),
                min(15, len(loo_words)), key="cum_n",
            )

            if st.button("▶ Run Cumulative Masking", key="cum_run"):
                # Sort LOO words by absolute impact descending
                sorted_pairs = sorted(
                    zip(loo_words, loo_deltas),
                    key=lambda p: abs(p[1]), reverse=True,
                )[:cum_n]

                orig_fake_prob = orig_res["probs"][
                    next(
                        i for i, p in enumerate(
                            mu._resolve_label_map(model).values()
                        ) if p.upper() == "FAKE"
                    )
                ]

                cum_words: list[str] = []
                cum_probs: list[float] = []
                masked_text = article_text
                progress = st.progress(0, text="Cumulative masking…")
                for idx, (word, _) in enumerate(sorted_pairs):
                    masked_text = mu.mask_word(masked_text, word, tokenizer)
                    r = mu.analyze_article(masked_text, tokenizer, model)
                    new_fake_prob = r["probs"][
                        next(
                            i for i, p in enumerate(
                                mu._resolve_label_map(model).values()
                            ) if p.upper() == "FAKE"
                        )
                    ]
                    cum_words.append(word)
                    cum_probs.append(new_fake_prob)
                    progress.progress(
                        (idx + 1) / len(sorted_pairs),
                        text=f"Cumulative masking… {idx+1}/{len(sorted_pairs)}"
                    )
                progress.empty()
                st.session_state["cum_words"] = cum_words
                st.session_state["cum_probs"] = cum_probs
                st.session_state["cum_orig_prob"] = orig_fake_prob
                st.rerun()

            if "cum_words" in st.session_state and st.session_state["cum_words"]:
                st.plotly_chart(
                    vz.build_cumulative_masking_chart(
                        st.session_state["cum_words"],
                        st.session_state["cum_probs"],
                        st.session_state["cum_orig_prob"],
                    ),
                    use_container_width=True,
                )

        st.divider()

        # ── Word masking ─────────────────────────────────────────────────────
        st.markdown("#### Mask Words")
        st.caption(
            "Select words to replace with [MASK]. The model will re-classify "
            "the masked text, revealing which words drive its decision."
        )
        words = _extract_words(article_text, exclude_stopwords=filter_stopwords)
        selected_words = st.multiselect(
            "Words to mask",
            options=words,
            key="mask_words_select",
        )

        if st.button("▶ Run with Masked Words", type="primary", key="mask_run"):
            if not selected_words:
                st.warning("Select at least one word to mask.")
            else:
                masked_text = article_text
                for w in selected_words:
                    masked_text = mu.mask_word(masked_text, w, tokenizer)
                with st.spinner("Re-running with masked text…"):
                    masked_result = mu.analyze_article(masked_text, tokenizer, model)
                st.session_state["masked_result"] = masked_result
                st.session_state["masked_text"] = masked_text
                st.rerun()

        # ── Masked result display ─────────────────────────────────────────────
        if "masked_result" in st.session_state:
            mk_res = st.session_state["masked_result"]
            mk_delta = mu.compute_delta(orig_res, mk_res)

            st.divider()
            c1, c2, c3 = st.columns(3)
            c1.metric("Masked Prediction", mk_res["label"])
            c2.metric("Masked Confidence", f"{mk_res['confidence']:.2%}")
            c3.metric(
                "Confidence Δ",
                f"{mk_delta['delta_confidence']:+.2%}",
                delta="Label changed ⚠️" if mk_delta["label_changed"] else "Label stable",
            )

            st.plotly_chart(
                vz.build_delta_bar(
                    mk_delta["original_conf"],
                    mk_delta["modified_conf"],
                    mk_delta["original_label"],
                    mk_delta["modified_label"],
                ),
                use_container_width=True,
            )

            with st.expander("Masked text sent to model"):
                st.code(st.session_state.get("masked_text", ""), language="text")

            # Side-by-side attention maps
            with st.expander("Compare attention maps", expanded=True):
                a_col, b_col = st.columns(2)
                w_orig = vz.aggregate_attention(orig_res["attentions"])
                w_mod = vz.aggregate_attention(mk_res["attentions"])
                with a_col:
                    st.markdown("**Original attention**")
                    st.markdown(
                        vz.build_attention_html(
                            orig_res["tokens"], w_orig, orig_res["label"],
                            dim_stopwords=filter_stopwords,
                        ),
                        unsafe_allow_html=True,
                    )
                with b_col:
                    st.markdown("**Masked attention**")
                    st.markdown(
                        vz.build_attention_html(
                            mk_res["tokens"], w_mod, mk_res["label"],
                            dim_stopwords=filter_stopwords,
                        ),
                        unsafe_allow_html=True,
                    )


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — SYNONYM REPLACEMENT
# ══════════════════════════════════════════════════════════════════════════════
with tab_synonym:
    st.subheader("🔄 Synonym Replacement")
    st.caption(
        "Select a word, pick a system-recommended synonym, and see how the "
        "model's prediction changes."
    )

    if st.session_state["result"] is None:
        st.warning("Run the analysis on the **Model Info & Results** tab first.")
    else:
        orig_res = st.session_state["result"]
        article_text = st.session_state["article_text"]

        # Importance-coloured text
        weights = vz.aggregate_attention(
            orig_res["attentions"], aggregation=aggregation_mode
        )
        st.markdown("#### Attention-Coloured Text")
        if use_word_alignment:
            alignment = mu.build_word_token_alignment(article_text, tokenizer)
            word_weights_syn = mu.aggregate_word_weights(weights, alignment)
            st.markdown(
                vz.build_word_attention_html(
                    word_weights_syn, orig_res["label"],
                    dim_stopwords=filter_stopwords,
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                vz.build_attention_html(
                    orig_res["tokens"], weights, orig_res["label"],
                    show_special=show_special_tokens,
                    dim_stopwords=filter_stopwords,
                ),
                unsafe_allow_html=True,
            )

        st.divider()

        # Only show words that actually have synonyms
        with st.spinner("Finding words with synonyms…"):
            syn_words = _extract_words_with_synonyms(article_text, exclude_stopwords=filter_stopwords)

        if not syn_words:
            st.warning("No words in this article have WordNet synonyms.")
        else:
            st.caption(f"Showing {len(syn_words)} words with valid synonyms "
                       f"(out of {len(_extract_words(article_text, exclude_stopwords=filter_stopwords))} total words).")
            syn_target = st.selectbox("Word to replace", options=syn_words, key="syn_word")

            # Fetch synonyms (guaranteed to exist since we pre-filtered)
            synonyms = mu.get_synonyms(syn_target) if syn_target else []
            # Remove duplicates and the word itself
            synonyms = [s for s in synonyms if s.lower() != syn_target.lower()]
            if synonyms:
                syn_choice = st.selectbox(
                    "Recommended synonyms",
                    options=synonyms,
                    key="syn_choice",
                )

                if st.button("▶ Replace & Re-run", type="primary", key="syn_run"):
                    new_text = mu.substitute_synonym(article_text, syn_target, syn_choice)
                    with st.spinner("Re-running with synonym…"):
                        syn_result = mu.analyze_article(new_text, tokenizer, model)
                    st.session_state["syn_result"] = syn_result
                    st.session_state["syn_text"] = new_text
                    st.session_state["syn_word_used"] = syn_target
                    st.session_state["syn_replacement"] = syn_choice
                    st.rerun()
            else:
                st.info(
                    f"No usable synonyms for **{syn_target}** after filtering. "
                    "Try a different word."
                )

        # ── Synonym result display ────────────────────────────────────────────
        if "syn_result" in st.session_state:
            sr = st.session_state["syn_result"]
            sr_delta = mu.compute_delta(orig_res, sr)

            st.divider()
            st.markdown(
                f"**Replaced:** `{st.session_state['syn_word_used']}` → "
                f"`{st.session_state['syn_replacement']}`"
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("New Prediction", sr["label"])
            c2.metric("New Confidence", f"{sr['confidence']:.2%}")
            c3.metric(
                "Confidence Δ",
                f"{sr_delta['delta_confidence']:+.2%}",
                delta="Label changed ⚠️" if sr_delta["label_changed"] else "Label stable",
            )

            st.plotly_chart(
                vz.build_delta_bar(
                    sr_delta["original_conf"],
                    sr_delta["modified_conf"],
                    sr_delta["original_label"],
                    sr_delta["modified_label"],
                ),
                use_container_width=True,
            )

            with st.expander("Modified text"):
                st.code(st.session_state.get("syn_text", ""), language="text")

            # Side-by-side attention
            with st.expander("Compare attention maps", expanded=True):
                a_col, b_col = st.columns(2)
                w_orig = vz.aggregate_attention(orig_res["attentions"])
                w_mod = vz.aggregate_attention(sr["attentions"])
                with a_col:
                    st.markdown("**Original**")
                    st.markdown(
                        vz.build_attention_html(
                            orig_res["tokens"], w_orig, orig_res["label"],
                            dim_stopwords=filter_stopwords,
                        ),
                        unsafe_allow_html=True,
                    )
                with b_col:
                    st.markdown("**After synonym swap**")
                    st.markdown(
                        vz.build_attention_html(
                            sr["tokens"], w_mod, sr["label"],
                            dim_stopwords=filter_stopwords,
                        ),
                        unsafe_allow_html=True,
                    )


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — ANTONYM REPLACEMENT
# ══════════════════════════════════════════════════════════════════════════════
with tab_antonym:
    st.subheader("🔀 Antonym Replacement")
    st.caption(
        "Select a word, pick a system-recommended antonym, and see how the "
        "model's prediction changes."
    )

    if st.session_state["result"] is None:
        st.warning("Run the analysis on the **Model Info & Results** tab first.")
    else:
        orig_res = st.session_state["result"]
        article_text = st.session_state["article_text"]

        # Importance-coloured text
        weights = vz.aggregate_attention(
            orig_res["attentions"], aggregation=aggregation_mode
        )
        st.markdown("#### Attention-Coloured Text")
        if use_word_alignment:
            alignment = mu.build_word_token_alignment(article_text, tokenizer)
            word_weights_ant = mu.aggregate_word_weights(weights, alignment)
            st.markdown(
                vz.build_word_attention_html(
                    word_weights_ant, orig_res["label"],
                    dim_stopwords=filter_stopwords,
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                vz.build_attention_html(
                    orig_res["tokens"], weights, orig_res["label"],
                    show_special=show_special_tokens,
                    dim_stopwords=filter_stopwords,
                ),
                unsafe_allow_html=True,
            )

        st.divider()

        # Only show words that actually have antonyms
        with st.spinner("Finding words with antonyms…"):
            ant_words = _extract_words_with_antonyms(article_text, exclude_stopwords=filter_stopwords)

        if not ant_words:
            st.warning(
                "No words in this article have WordNet antonyms. "
                "Antonyms are sparser than synonyms — adjectives and adverbs work best."
            )
        else:
            st.caption(f"Showing {len(ant_words)} words with valid antonyms.")
            ant_target = st.selectbox("Word to replace", options=ant_words, key="ant_word")

            antonyms = mu.get_antonyms(ant_target) if ant_target else []
            antonyms = [a for a in antonyms if a.lower() != ant_target.lower()]
            if antonyms:
                ant_choice = st.selectbox(
                    "Recommended antonyms",
                    options=antonyms,
                    key="ant_choice",
                )

                if st.button("▶ Replace & Re-run", type="primary", key="ant_run"):
                    new_text = mu.substitute_synonym(article_text, ant_target, ant_choice)
                    with st.spinner("Re-running with antonym…"):
                        ant_result = mu.analyze_article(new_text, tokenizer, model)
                    st.session_state["ant_result"] = ant_result
                    st.session_state["ant_text"] = new_text
                    st.session_state["ant_word_used"] = ant_target
                    st.session_state["ant_replacement"] = ant_choice
                    st.rerun()
            else:
                st.info(f"No usable antonyms for **{ant_target}** after filtering.")

        # ── Antonym result display ────────────────────────────────────────────
        if "ant_result" in st.session_state:
            ar = st.session_state["ant_result"]
            ar_delta = mu.compute_delta(orig_res, ar)

            st.divider()
            st.markdown(
                f"**Replaced:** `{st.session_state['ant_word_used']}` → "
                f"`{st.session_state['ant_replacement']}`"
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("New Prediction", ar["label"])
            c2.metric("New Confidence", f"{ar['confidence']:.2%}")
            c3.metric(
                "Confidence Δ",
                f"{ar_delta['delta_confidence']:+.2%}",
                delta="Label changed ⚠️" if ar_delta["label_changed"] else "Label stable",
            )

            st.plotly_chart(
                vz.build_delta_bar(
                    ar_delta["original_conf"],
                    ar_delta["modified_conf"],
                    ar_delta["original_label"],
                    ar_delta["modified_label"],
                ),
                use_container_width=True,
            )

            with st.expander("Modified text"):
                st.code(st.session_state.get("ant_text", ""), language="text")

            # Side-by-side attention
            with st.expander("Compare attention maps", expanded=True):
                a_col, b_col = st.columns(2)
                w_orig = vz.aggregate_attention(orig_res["attentions"])
                w_mod = vz.aggregate_attention(ar["attentions"])
                with a_col:
                    st.markdown("**Original**")
                    st.markdown(
                        vz.build_attention_html(
                            orig_res["tokens"], w_orig, orig_res["label"],
                            dim_stopwords=filter_stopwords,
                        ),
                        unsafe_allow_html=True,
                    )
                with b_col:
                    st.markdown("**After antonym swap**")
                    st.markdown(
                        vz.build_attention_html(
                            ar["tokens"], w_mod, ar["label"],
                            dim_stopwords=filter_stopwords,
                        ),
                        unsafe_allow_html=True,
                    )


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — EVALUATION & EXPLORATION
# ══════════════════════════════════════════════════════════════════════════════
with tab_eval:
    st.subheader("📈 Evaluation & Exploration")
    st.caption(
        "Precomputed evaluation metrics, error analysis, embeddings, and model info. "
        "Run `python precompute.py` to generate the data files."
    )

    # ── Model card ────────────────────────────────────────────────────────────
    st.markdown("#### Model Architecture")
    col_info1, col_info2 = st.columns(2)
    with col_info1:
        label_map = mu._resolve_label_map(model)
        st.markdown(f"**Model:** `{mu.DEFAULT_MODEL_NAME}`")
        st.markdown(f"**Architecture:** RoBERTa-base (125M params)")
        st.markdown(f"**Max tokens:** 512")
        st.markdown(f"**Label map:** `{label_map}`")
    with col_info2:
        n_layers = model.config.num_hidden_layers
        n_heads = model.config.num_attention_heads
        hidden_size = model.config.hidden_size
        vocab_size = model.config.vocab_size
        st.markdown(f"**Layers:** {n_layers}")
        st.markdown(f"**Attention heads:** {n_heads}")
        st.markdown(f"**Hidden size:** {hidden_size}")
        st.markdown(f"**Vocab size:** {vocab_size:,}")

    st.divider()

    # ── Evaluation metrics ────────────────────────────────────────────────────
    eval_data = du.load_precomputed_evaluation()

    if eval_data is None:
        st.warning(
            "No precomputed evaluation found. Run:\n\n"
            "```bash\npython precompute.py --n_samples 500\n```\n\n"
            "to generate evaluation artifacts."
        )
    else:
        m = eval_data["metrics"]
        st.markdown(f"**Split:** {eval_data.get('split', 'test')}  ·  "
                    f"**Samples:** {eval_data.get('n_samples', '?')}")

        # ── Overall metrics ──────────────────────────────────────────────────
        st.markdown("#### Overall Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{m['accuracy']:.2%}")
        m2.metric("Precision", f"{m['precision']:.2%}")
        m3.metric("Recall", f"{m['recall']:.2%}")
        m4.metric("F1 Score", f"{m['f1']:.2%}")

        # ── Confusion matrix ─────────────────────────────────────────────────
        st.divider()
        col_cm, col_details = st.columns([1, 1])
        with col_cm:
            st.markdown("#### Confusion Matrix")
            cm = np.array(eval_data["confusion_matrix"])
            st.plotly_chart(
                vz.build_confusion_matrix(cm, labels=["REAL", "FAKE"]),
                use_container_width=True,
            )

        with col_details:
            st.markdown("#### Error Breakdown")
            fp_count = len(eval_data.get("fp_indices", []))
            fn_count = len(eval_data.get("fn_indices", []))
            low_conf_count = len(eval_data.get("low_conf_indices", []))
            e1, e2, e3 = st.columns(3)
            e1.metric("False Positives", fp_count,
                      help="REAL articles classified as FAKE")
            e2.metric("False Negatives", fn_count,
                      help="FAKE articles classified as REAL")
            e3.metric("Low Confidence", low_conf_count,
                      help="Predictions with confidence < 70%")

            # Confidence distribution
            if "confidences" in eval_data:
                pred_labels = [
                    "FAKE" if p == 1 else "REAL"
                    for p in eval_data["predictions"]
                ]
                st.plotly_chart(
                    vz.build_confidence_histogram(
                        eval_data["confidences"], pred_labels,
                    ),
                    use_container_width=True,
                )

        # ── Per-source metrics ────────────────────────────────────────────────
        per_source = eval_data.get("per_source_metrics", {})
        if per_source:
            st.divider()
            st.markdown("#### Per-Source Performance")
            st.plotly_chart(
                vz.build_source_metrics_bar(per_source),
                use_container_width=True,
            )

            with st.expander("Source details table"):
                rows = []
                for src, sm in per_source.items():
                    rows.append({
                        "Source": src,
                        "N": sm.get("n", 0),
                        "REAL": sm.get("n_real", 0),
                        "FAKE": sm.get("n_fake", 0),
                        "Accuracy": f"{sm.get('accuracy', 0):.2%}",
                        "Precision": f"{sm.get('precision', 0):.2%}",
                        "Recall": f"{sm.get('recall', 0):.2%}",
                        "F1": f"{sm.get('f1', 0):.2%}",
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

            # LIAR-specific diagnostics
            liar_metrics = per_source.get("LIAR")
            if liar_metrics:
                st.divider()
                st.markdown("#### LIAR Dataset Diagnostics")
                st.caption(
                    "The LIAR dataset contains short political statements with "
                    "6-way labels collapsed to binary. Performance is typically "
                    "lower due to short text and ambiguous labelling."
                )
                l1, l2, l3, l4 = st.columns(4)
                l1.metric("LIAR Accuracy", f"{liar_metrics['accuracy']:.2%}")
                l2.metric("LIAR F1", f"{liar_metrics['f1']:.2%}")
                l3.metric("LIAR REAL samples", liar_metrics.get("n_real", 0))
                l4.metric("LIAR FAKE samples", liar_metrics.get("n_fake", 0))

        # ── FP/FN examples ────────────────────────────────────────────────────
        st.divider()
        st.markdown("#### Error Examples")
        error_type = st.radio(
            "Show examples of:",
            ["False Positives (REAL→FAKE)", "False Negatives (FAKE→REAL)"],
            key="eval_error_type",
            horizontal=True,
        )

        if error_type.startswith("False Positive"):
            err_indices = eval_data.get("fp_indices", [])
        else:
            err_indices = eval_data.get("fn_indices", [])

        if not err_indices:
            st.info("No errors of this type found.")
        else:
            n_show = min(5, len(err_indices))
            st.caption(f"Showing {n_show} of {len(err_indices)} errors.")
            for idx in err_indices[:n_show]:
                preview = eval_data["texts_preview"][idx]
                true_lbl = "REAL" if eval_data["true_labels"][idx] == 0 else "FAKE"
                pred_lbl = "FAKE" if eval_data["predictions"][idx] == 1 else "REAL"
                conf = eval_data["confidences"][idx]
                src = eval_data["sources"][idx] or "unknown"
                with st.expander(
                    f"[{src}] True={true_lbl} → Pred={pred_lbl} "
                    f"(conf={conf:.1%})"
                ):
                    st.text(preview)

    # ── Embedding Explorer ────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### Embedding Explorer")
    st.caption(
        "Article-level CLS embeddings reduced to 2D with t-SNE."
    )

    emb_data = du.load_precomputed_embeddings()

    if emb_data is None:
        st.info(
            "No precomputed embeddings found. Run "
            "`python precompute.py` to generate embedding data."
        )
    else:
        st.markdown(f"**Samples:** {emb_data.get('n_samples', '?')}  ·  "
                    f"**Split:** {emb_data.get('split', 'test')}")

        coords_2d = emb_data["coords_2d"]
        true_labels = emb_data["true_labels"]
        pred_labels = emb_data["predicted_labels"]
        sources = emb_data.get("sources", [])
        confidences = emb_data.get("confidences", [])
        texts_preview = emb_data.get("texts_preview", [])

        true_label_names = ["REAL" if l == 0 else "FAKE" for l in true_labels]
        pred_label_names = ["REAL" if l == 0 else "FAKE" for l in pred_labels]

        # Colour mode selection
        color_mode = st.radio(
            "Color by:",
            ["True Label", "Predicted Label", "Source", "Confidence"],
            key="embed_color",
            horizontal=True,
        )

        if color_mode == "True Label":
            fig = vz.build_embedding_scatter(
                coords_2d, true_label_names,
                color_label="True Label",
                texts=texts_preview,
                sources=sources,
                title="Article Embeddings — Colored by True Label",
            )
        elif color_mode == "Predicted Label":
            fig = vz.build_embedding_scatter(
                coords_2d, pred_label_names,
                color_label="Predicted Label",
                texts=texts_preview,
                sources=sources,
                title="Article Embeddings — Colored by Predicted Label",
            )
        elif color_mode == "Source":
            fig = vz.build_embedding_scatter(
                coords_2d, sources,
                color_label="Source",
                texts=texts_preview,
                title="Article Embeddings — Colored by Source",
            )
        else:  # Confidence
            fig = vz.build_embedding_scatter_continuous(
                coords_2d, confidences,
                color_label="Confidence",
                texts=texts_preview,
                sources=sources,
                title="Article Embeddings — Colored by Confidence",
            )

        st.plotly_chart(fig, use_container_width=True)

        # Misclassified overlay
        with st.expander("Highlight misclassified articles"):
            misclassified = [
                i for i in range(len(true_labels))
                if true_labels[i] != pred_labels[i]
            ]
            st.caption(
                f"**{len(misclassified)}** articles were misclassified "
                f"out of **{len(true_labels)}** total."
            )
            if misclassified:
                mis_coords = [coords_2d[i] for i in misclassified]
                mis_colors = [
                    "FP (REAL→FAKE)" if true_labels[i] == 0 else "FN (FAKE→REAL)"
                    for i in misclassified
                ]
                mis_texts = [texts_preview[i] for i in misclassified] if texts_preview else None
                st.plotly_chart(
                    vz.build_embedding_scatter(
                        mis_coords, mis_colors,
                        color_label="Error Type",
                        texts=mis_texts,
                        title="Misclassified Articles Only",
                    ),
                    use_container_width=True,
                )


# ═════════════════════════════════════════════════════════════════════════════
#  FOOTER
# ═════════════════════════════════════════════════════════════════════════════
st.sidebar.divider()
st.sidebar.markdown(
    "<small>Visual Analytics · Master's Prototype · 2026</small>",
    unsafe_allow_html=True,
)
