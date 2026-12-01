"""Where every important setting comes from. One table shared by Methods, the dashboard and the presentation.

Values are read from config.py (final) and ORIGINAL_SETTINGS (first run); search ranges are the
constants of the experiment script, so the table cannot drift from what was actually run.
"""
from config import DEFAULTS, ORIGINAL_SETTINGS
from src.evaluation import presentation_experiments as exp

LIBRARY, PRETRAINED, ENGINEERING, TUNED, PROTOCOL = (
    "library default", "pretrained model property", "engineering choice", "tuned on dev", "evaluation protocol")


def _pre(config):
    parts = ["lowercase", "word tokens"]
    if config.remove_stopwords:
        parts.append("stopwords removed")
    if config.stemming:
        parts.append("Porter stemming")
    if config.lemmatization:
        parts.append("WordNet lemmatization")
    return ", ".join(parts)


def rows():
    d, o = DEFAULTS, ORIGINAL_SETTINGS
    grid = f"k1 in {list(exp.K1_GRID)} x b in {list(exp.B_GRID)} (30 points)"
    return [
        {"Parameter": "Lexical preprocessing", "Original": _pre(o.preprocessing), "Final": _pre(d.preprocessing),
         "Controls": "How text becomes index terms (TF-IDF and BM25 only)", "Source": TUNED,
         "Search range": "6 configurations (stopwords, stemming, lemmatization and combinations)",
         "Selection": "BM25 dev nDCG@10, must beat the default by 0.005"},
        {"Parameter": "TF-IDF weighting", "Original": "raw tf x smoothed idf, L2 norm", "Final": "unchanged",
         "Controls": "Term weights and vector length", "Source": LIBRARY, "Search range": "-",
         "Selection": "scikit-learn TfidfVectorizer defaults"},
        {"Parameter": "IDF smoothing (TF-IDF)", "Original": "ln((1+N)/(1+df)) + 1", "Final": "unchanged",
         "Controls": "Avoids division by zero, keeps every IDF positive", "Source": LIBRARY, "Search range": "-",
         "Selection": "smooth_idf=True"},
        {"Parameter": "BM25 k1", "Original": o.bm25_k1, "Final": d.bm25_k1,
         "Controls": "Term frequency saturation: how much repeated words keep adding", "Source": TUNED,
         "Search range": grid, "Selection": "dev nDCG@10 (original value was the rank_bm25 default)"},
        {"Parameter": "BM25 b", "Original": o.bm25_b, "Final": d.bm25_b,
         "Controls": "Document length normalization (0 = none, 1 = full)", "Source": TUNED,
         "Search range": grid, "Selection": "dev nDCG@10 (original value was the rank_bm25 default)"},
        {"Parameter": "BM25 epsilon", "Original": o.bm25_epsilon, "Final": d.bm25_epsilon,
         "Controls": "Floor for negative IDF of words in over half the passages", "Source": LIBRARY,
         "Search range": "-", "Selection": "rank_bm25 default"},
        {"Parameter": "Dense model", "Original": d.dense_model.split("/")[-1], "Final": "unchanged",
         "Controls": "Pretrained sentence encoder", "Source": ENGINEERING, "Search range": "-",
         "Selection": "small, CPU-friendly, widely used general-purpose encoder; pinned revision"},
        {"Parameter": "Embedding dimensions", "Original": 384, "Final": 384,
         "Controls": "Length of each embedding vector", "Source": PRETRAINED, "Search range": "-",
         "Selection": "fixed by the MiniLM architecture"},
        {"Parameter": "Max input length", "Original": "256 word pieces", "Final": "unchanged",
         "Controls": "Longer passages are truncated before encoding", "Source": PRETRAINED, "Search range": "-",
         "Selection": "model configuration"},
        {"Parameter": "Encoding batch size", "Original": o.batch_size, "Final": d.batch_size,
         "Controls": "Passages encoded at once; speed and memory only", "Source": ENGINEERING,
         "Search range": "-", "Selection": "fits CPU memory; does not change the embeddings"},
        {"Parameter": "RRF constant k", "Original": o.rrf_k, "Final": d.rrf_k,
         "Controls": "How quickly a lower rank stops counting", "Source": TUNED,
         "Search range": f"{list(exp.RRF_KS)}", "Selection": "dev nDCG@10, ties to the smaller value"},
        {"Parameter": "Weighted fusion alpha", "Original": o.hybrid_alpha, "Final": d.hybrid_alpha,
         "Controls": "BM25 share of the fused score (Dense gets 1 - alpha)", "Source": TUNED,
         "Search range": "0 to 1 in steps of 0.05", "Selection": "dev nDCG@10, ties to the smaller value"},
        {"Parameter": "Candidate depth", "Original": o.fusion_candidate_k, "Final": d.fusion_candidate_k,
         "Controls": "Passages each component passes to fusion", "Source": TUNED,
         "Search range": f"{list(exp.DEPTHS)}", "Selection": "best weighted dev nDCG@10 among depths >= 100"},
        {"Parameter": "Evaluation cutoffs", "Original": list(o.k_values), "Final": "unchanged",
         "Controls": "Ranks at which metrics are computed", "Source": PROTOCOL, "Search range": "-",
         "Selection": "nDCG@10 is the primary metric (BEIR convention)"},
        {"Parameter": "Significance test", "Original": "paired randomization, 10,000 flips, seed 0",
         "Final": "same, plus Holm correction", "Controls": "Whether a difference could be luck of the queries",
         "Source": PROTOCOL, "Search range": "-", "Selection": "standard IR test (Smucker et al., 2007)"},
        {"Parameter": "Bootstrap intervals", "Original": "none", "Final": "95%, 10,000 resamples, seed 0",
         "Controls": "Uncertainty of each mean score", "Source": PROTOCOL, "Search range": "-",
         "Selection": "percentile bootstrap over queries"},
    ]
