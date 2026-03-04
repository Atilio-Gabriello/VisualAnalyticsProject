"""
app.py
------
Fake News Classifier Auditor — Streamlit Visual Analytics Dashboard

Four tabs:
  1. Model Info & Results — model card, predictions, evaluation metrics
  2. What-If: Masking & Importance — mask words, see importance ranking
  3. Synonym Replacement — swap words with WordNet synonyms
  4. Antonym Replacement — swap words with WordNet antonyms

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

import data_utils as du
import model_utils as mu
import viz_utils as vz

# ── Load model once (cached by @st.cache_resource) ───────────────────────────
tokenizer, model = mu.load_model()


# ═════════════════════════════════════════════════════════════════════════════
#  HELPER: extract clean words from article text
# ═════════════════════════════════════════════════════════════════════════════
def _extract_words(text: str, exclude_stopwords: bool = False) -> list[str]:
    """Return unique words (≥2 chars) from raw text."""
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
    seed = st.number_input("Random seed", value=42, step=1)
    articles = du.get_random_articles("test", n=n_samples, seed=int(seed))

    article_labels = [du.article_display_name(a) for a in articles]
    selected_article_idx = st.selectbox(
        "Article",
        options=range(len(articles)),
        format_func=lambda i: article_labels[i],
    )
    selected_article = articles[selected_article_idx]

    if st.button("📋 Load Article", use_container_width=True):
        st.session_state["article_text"] = selected_article["text"]
        st.session_state["main_text_area"] = selected_article["text"]
        st.session_state["result"] = None
        st.session_state.pop("masked_result", None)
        st.session_state.pop("syn_result", None)
        st.session_state.pop("ant_result", None)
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
tab_info, tab_whatif, tab_synonym, tab_antonym = st.tabs([
    "📊 Model Info & Results",
    "🔬 What-If: Masking & Importance",
    "🔄 Synonym Replacement",
    "🔀 Antonym Replacement",
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — MODEL INFO & RESULTS
# ══════════════════════════════════════════════════════════════════════════════
with tab_info:
    # ── Model card ────────────────────────────────────────────────────────────
    st.subheader("Model Card")
    info_col1, info_col2 = st.columns(2, gap="large")
    with info_col1:
        st.markdown(
            f"""
| Property | Value |
|----------|-------|
| **Model** | `{mu.DEFAULT_MODEL_NAME}` |
| **Architecture** | RoBERTa-base |
| **Layers** | 12 |
| **Attention Heads** | 12 per layer |
| **Max Tokens** | 512 |
| **Labels** | 0 → FAKE, 1 → TRUE |
| **Task** | Binary fake-news classification |
"""
        )
    with info_col2:
        st.markdown(
            """
**Datasets used for training the combined splits:**
- **ISOT** — 44,898 articles (Fake.csv + True.csv)
- **LIAR** — 12,791 statements (6-class → binarised)
- **WELFake** — 72,134 articles

Combined total: ~129 k rows (75 / 15 / 10 split).
"""
        )

    st.divider()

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
        analyse_clicked = st.button(
            "▶ Run Analysis", type="primary", use_container_width=True
        )

    if analyse_clicked:
        with st.spinner("Running forward pass…"):
            result = mu.analyze_article(article_text, tokenizer, model)
        st.session_state["result"] = result
        # clear dependent results
        st.session_state.pop("masked_result", None)
        st.session_state.pop("syn_result", None)
        st.session_state.pop("ant_result", None)
        st.rerun()

    with col_gauge:
        st.markdown("**Prediction**")
        if st.session_state["result"] is not None:
            res = st.session_state["result"]
            st.plotly_chart(
                vz.build_confidence_gauge(res["confidence"], res["label"]),
                use_container_width=True,
            )
            st.metric("Predicted Class", res["label"])
            st.metric("Confidence", f"{res['confidence']:.2%}")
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

    # ── Evaluation on test set ────────────────────────────────────────────────
    st.divider()
    st.subheader("Evaluation on Test Set")
    st.caption(
        "Run the model on a sample of the processed test split to compute "
        "accuracy, precision, recall, F1, and a confusion matrix."
    )
    eval_n = st.slider("Number of test samples", 50, 500, 100, step=50, key="eval_n")

    if st.button("▶ Evaluate", key="eval_btn"):
        test_df = du.load_split("test")
        sample = test_df.sample(n=min(eval_n, len(test_df)), random_state=42)

        progress = st.progress(0, text="Evaluating…")
        preds: list[int] = []
        total = len(sample)
        for i, (_, row) in enumerate(sample.iterrows()):
            r = mu.analyze_article(str(row["text"]), tokenizer, model)
            preds.append(0 if r["label"] == "FAKE" else 1)
            progress.progress((i + 1) / total, text=f"Evaluating… {i+1}/{total}")
        progress.empty()

        y_true = sample["label"].tolist()
        y_pred = preds

        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix,
        )

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{acc:.2%}")
        m2.metric("Precision", f"{prec:.2%}")
        m3.metric("Recall", f"{rec:.2%}")
        m4.metric("F1 Score", f"{f1:.2%}")

        st.plotly_chart(
            vz.build_confusion_matrix(cm, labels=["REAL (0)", "FAKE (1)"]),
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
        st.plotly_chart(
            vz.build_word_importance_bar(
                orig_res["tokens"], weights, top_n=20, label=orig_res["label"],
                filter_stopwords=filter_stopwords,
            ),
            use_container_width=True,
        )

        # ── Importance-coloured text ──────────────────────────────────────────
        st.markdown("#### Attention-Coloured Text")
        html = vz.build_attention_html(
            orig_res["tokens"], weights, orig_res["label"],
            show_special=show_special_tokens,
            dim_stopwords=filter_stopwords,
        )
        st.markdown(html, unsafe_allow_html=True)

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
        st.markdown(
            vz.build_attention_html(
                orig_res["tokens"], weights, orig_res["label"],
                show_special=show_special_tokens,
                dim_stopwords=filter_stopwords,
            ),
            unsafe_allow_html=True,
        )

        st.divider()

        words = _extract_words(article_text, exclude_stopwords=filter_stopwords)
        syn_target = st.selectbox("Word to replace", options=words, key="syn_word")

        # Fetch synonyms
        synonyms = mu.get_synonyms(syn_target) if syn_target else []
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
                f"No synonyms found for **{syn_target}** in WordNet. "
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
        st.markdown(
            vz.build_attention_html(
                orig_res["tokens"], weights, orig_res["label"],
                show_special=show_special_tokens,
                dim_stopwords=filter_stopwords,
            ),
            unsafe_allow_html=True,
        )

        st.divider()

        words = _extract_words(article_text, exclude_stopwords=filter_stopwords)
        ant_target = st.selectbox("Word to replace", options=words, key="ant_word")

        # Fetch antonyms
        antonyms = mu.get_antonyms(ant_target) if ant_target else []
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
            st.info(
                f"No antonyms found for **{ant_target}** in WordNet. "
                "Antonyms are sparser than synonyms — try a different word "
                "(adjectives and adverbs work best)."
            )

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


# ═════════════════════════════════════════════════════════════════════════════
#  FOOTER
# ═════════════════════════════════════════════════════════════════════════════
st.sidebar.divider()
st.sidebar.markdown(
    "<small>Visual Analytics · Master's Prototype · 2026</small>",
    unsafe_allow_html=True,
)
