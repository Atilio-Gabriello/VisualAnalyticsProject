# Poster Presentation — Fake News Classifier Auditor

---

## Abstract

Fake news detection models based on deep learning achieve high accuracy, but their decision-making process remains opaque. This project presents a **Visual Analytics (VA) system** that opens the black box of a pre-trained RoBERTa transformer for fake news classification. Built with Streamlit and Plotly, the interactive dashboard lets users inspect attention patterns at word, layer, and head level; perform what-if experiments through word masking, synonym, and antonym replacement; and explore model errors across three benchmark datasets (ISOT, LIAR, WELFake). By combining attention visualisation, leave-one-out ablation, cumulative masking, lexical substitution, and embedding-space exploration, the system enables **human-in-the-loop auditing** — helping analysts understand *why* the model labels an article as fake or real, where it fails, and how robust its predictions are to small textual changes.

---

## 1. Problem Statement

The proliferation of online misinformation has made automated fake news detection a pressing societal challenge. Models based on large language models (LLMs) such as RoBERTa can classify news articles with high accuracy, yet they operate as **black boxes**: a user receives a label and a confidence score, but no explanation of *which words or patterns drove the decision*.

This lack of transparency undermines trust, hinders error diagnosis, and makes it difficult to assess whether the model has learned meaningful linguistic cues or simply memorised dataset-specific artefacts (e.g., outlet names, formatting quirks).

**Our goal** is to design and build an interactive Visual Analytics system that:

- **Explains** individual predictions through multi-level attention visualisation (word, layer, head).
- **Tests robustness** by letting users mask, replace, or rephrase words and instantly see how the prediction changes.
- **Diagnoses weaknesses** by showing per-source evaluation metrics, error breakdowns, and embedding clusters — revealing where and why the model struggles.

The system targets data scientists, journalists, and fact-checkers who need to **audit** a classifier before trusting or deploying it.

---

## 2. Dataset & Model Overview

### Datasets

Three widely-used fake news benchmarks are combined into a single unified corpus:

| Dataset | Content type | Original labels | Articles |
|---------|-------------|----------------|----------|
| **ISOT** | Full-length news articles | Binary (Real / Fake) | ~44 000 |
| **LIAR** | Short political claims | 6-class → binarised | ~12 800 |
| **WELFake** | Mixed-length articles | Binary (Real / Fake) | ~72 000 |

- LIAR's six fine-grained labels (*true, mostly-true, half-true, barely-true, false, pants-fire*) are collapsed to binary: the first three become REAL, the rest FAKE.
- After deduplication and empty-text removal, the corpus is split **75 / 15 / 10** (train / validation / test), stratified by label.

### Model

| Property | Value |
|----------|-------|
| Checkpoint | `hamzab/roberta-fake-news-classification` |
| Architecture | RoBERTa-base (125 M parameters) |
| Layers × Heads | 12 × 12 (144 attention heads) |
| Hidden size | 768 |
| Max tokens | 512 |

For articles exceeding the 512-token limit, a **chunked analysis** pipeline splits the text into overlapping windows (stride = 256) and aggregates predictions via mean, max, or weighted-mean pooling.

---

## 3. VA Design Summary

The dashboard (Streamlit) is organised into **five tabs** with a global sidebar for article selection, text pre-processing, and attention settings.

### Tab 1 — Model Info & Results
- **Confidence gauge** (speedometer) showing the prediction and probability.
- **Attention highlight map**: coloured word backgrounds proportional to attention weight, with layer/head selectors.
- **Word Context Explorer**: select a high-attention word → see it in context (KWIC) and its bidirectional attention partners.

### Tab 2 — What-If: Masking & Importance
- **Word importance bar chart** ranked by aggregated attention.
- **Attention-coloured text** for at-a-glance identification of important tokens.
- **LOO scan**: automatically masks each top word, plots the confidence shift (Δ fake probability).
- **Cumulative masking**: progressively masks the most impactful words and charts the probability trajectory towards the decision boundary.
- **Manual masking**: select arbitrary words → re-run inference → view prediction delta, text diff, and side-by-side attention maps.

### Tab 3 — Synonym Replacement
- Replace words with WordNet synonyms → measure if the prediction changes. Reveals whether the model relies on specific lexical choices.

### Tab 4 — Antonym Replacement
- Same workflow with antonyms — a direct adversarial test (e.g., *"true"* → *"false"*).

### Tab 5 — Evaluation & Exploration
- **Overall metrics**: Accuracy, Precision, Recall, F1.
- **Confusion matrix** heatmap.
- **Confidence histogram** coloured by predicted label.
- **Per-source breakdown**: comparative metrics table and bar chart for ISOT / LIAR / WELFake, exposing dataset-specific weaknesses.
- **Embedding Explorer**: t-SNE scatter of CLS embeddings colourable by true label, predicted label, source, or confidence, with misclassified article overlay.

*(Screenshots of each tab should be placed alongside these descriptions on the poster.)*

---

## 4. Key Findings & Insights

1. **Attention highlights meaningful cues.** High-attention words frequently correspond to sensationalist language ("shocking", "revealed", "breaking"), named entities, and source tags — aligning with known fake-news linguistic markers.

2. **LIAR is the hardest source.** Short political claims lack the stylistic cues present in full articles. Per-source evaluation shows significantly lower F1 on LIAR compared to ISOT and WELFake, confirming that claim-level fact-checking remains challenging for style-based models.

3. **Single words can flip predictions.** The LOO scan and manual masking reveal that removing one or two high-importance words (e.g., an outlet name, a loaded adjective) can change the label — exposing fragile decision boundaries.

4. **Synonym robustness varies.** Replacing a content word with a close synonym sometimes shifts confidence by 10–20 percentage points, indicating that the model is sensitive to surface lexical variation rather than deep semantic meaning.

5. **Embedding clusters reveal source bias.** The t-SNE projection shows clear clustering by data source more than by label, suggesting the model partially memorises dataset-specific artefacts rather than generalising across different news formats.

6. **Low-confidence predictions concentrate at source boundaries.** Articles from LIAR and WELFake cross-domain overlap regions in embedding space tend to have lower prediction confidence, highlighting where human review is most needed.

---

*Fake News Classifier Auditor — Visual Analytics Project, DSAI Master's Programme.*
