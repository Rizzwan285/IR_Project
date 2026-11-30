---
title: FinSearch
emoji: 💹
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: cc-by-sa-4.0
short_description: TF-IDF, BM25, dense and hybrid retrieval on FiQA-2018
---

# FinSearch — Financial Information Retrieval

DS5603 Information Retrieval course project. Ask a personal-finance question and compare TF-IDF, BM25,
MiniLM dense retrieval and two BM25 + Dense hybrids over the 57,638 passages of BEIR FiQA-2018, or replay the
648 judged test questions with their answer keys.

- Dataset: [BeIR/fiqa](https://huggingface.co/datasets/BeIR/fiqa) (CC BY-SA 4.0), redistributed here unchanged.
- Encoder: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- Passages are historical community Q&A shown only to demonstrate retrieval — **not financial advice**.
