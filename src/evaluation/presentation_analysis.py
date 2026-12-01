"""Describe the frozen final test run: confidence intervals, significance, failures, categories, demo queries.

    python -m src.evaluation.presentation_experiments analysis

Reads outputs/presentation/baseline_eval.json (final configuration, follow-up test evaluation) and
outputs/baseline_eval.json (original project run). Nothing here chooses a parameter: every setting
was frozen on the dev split before the test run. Writes outputs/presentation/analysis_test.json.
"""
from itertools import combinations
import json
import re
import numpy as np
from config import DATA_DIR, OUTPUT_DIR
from src.data_loader import load_fiqa
from src.preprocessing import TextPreprocessor
from src.ui.search_service import query_terms
from .analysis import bootstrap_ci, holm_adjust, significance_rows

FINAL = OUTPUT_DIR / "presentation" / "baseline_eval.json"
ORIGINAL = OUTPUT_DIR / "baseline_eval.json"
OUT = OUTPUT_DIR / "presentation" / "analysis_test.json"
METRIC = "nDCG@10"
MODELS = ("tfidf", "bm25", "dense", "hybrid_rrf", "hybrid_weighted")
# Readable demonstration questions. Each must still satisfy its rule on the final saved rankings.
DEMO_CHOICES = {"lexical": "9556", "semantic": "6890", "hybrid": "2724", "all_fail": "1783"}
WORD = re.compile(r"\b\w+\b")
# Common personal-finance abbreviations, matched case-insensitively as whole words.
ABBREVIATION_TOKENS = {"ira", "iras", "401k", "403b", "roth", "etf", "etfs", "hsa", "fsa", "llc", "irs", "cd", "cds",
                       "apr", "apy", "gdp", "ipo", "eps", "reit", "reits", "fdic", "fico", "w2", "1099", "hoa", "pmi",
                       "atm", "usa", "uk", "nyse", "nasdaq", "vat", "gst", "amt", "agi", "magi", "ssn", "llp", "rrsp",
                       "tfsa", "isa", "sipp", "cpa", "cfp", "nav", "ach", "ltd"}


def rankings(report, model):
    row = next(m for m in report["models"] if m["model"] == model)
    return row["rankings"], row["per_query"]


def first_relevant(ranked, relevant):
    return next((i for i, (doc, _) in enumerate(ranked, 1) if doc in relevant), None)


def categories(text, overlap):
    tokens = TextPreprocessor()(text)
    words = {w.lower() for w in WORD.findall(text)}
    return {
        "short (<= 7 tokens)": len(tokens) <= 7,
        "long (>= 15 tokens)": len(tokens) >= 15,
        "contains a number": any(ch.isdigit() for ch in text),
        "financial abbreviation": bool(words & ABBREVIATION_TOKENS) or bool(re.search(r"\b[A-Z]{2,5}\b", text)),
        "high keyword overlap (>= 50%)": overlap >= 0.5,
        "low keyword overlap (< 50%)": overlap < 0.5,
    }


def keyword_overlap(text, relevant, corpus):
    """Largest share of the query's content words found in any one judged relevant passage."""
    terms = query_terms(text)
    if not terms:
        return 0.0
    best = 0.0
    for doc in relevant:
        words = {w.lower() for w in WORD.findall(corpus[doc]["text"])}
        best = max(best, len(terms & words) / len(terms))
    return best


def model_failures(ranked, relevant):
    rank = first_relevant(ranked[:100], relevant)
    if rank is None:
        return "candidate"
    return "ranking" if rank > 10 else "success"


def main():
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    original = json.loads(ORIGINAL.read_text(encoding="utf-8")) if ORIGINAL.exists() else None
    if final["split"] != "test" or final["mode"] != "full-split-full-corpus":
        raise SystemExit("The final report must be a full test-split run")
    corpus, queries, qrels = load_fiqa("test", DATA_DIR, download=False)
    ids = final["query_ids"]
    runs, per_query = {}, {}
    for model in MODELS:
        runs[model], per_query[model] = rankings(final, model)
    scores = {m: np.array([per_query[m][q][METRIC] for q in ids]) for m in MODELS}

    # ---- confidence intervals
    cis = {m: bootstrap_ci(scores[m], seed=0) for m in MODELS}
    diffs = {f"{a} - {b}": bootstrap_ci(scores[a] - scores[b], seed=0) for a, b in combinations(MODELS, 2)}

    # ---- significance with Holm
    rows = significance_rows(final, METRIC)
    holm = holm_adjust([r["p_value"] for r in rows])
    for row, adjusted in zip(rows, holm):
        row["p_holm"] = adjusted
        row["significant_holm"] = adjusted < 0.05
        row["significant_bonferroni"] = row["p_value"] < 0.05 / len(rows)

    # ---- original versus final
    comparison = {}
    if original:
        for m in MODELS:
            old = next((r for r in original["models"] if r["model"] == m and r["status"] == "success"), None)
            new = next(r for r in final["models"] if r["model"] == m)
            if old:
                comparison[m] = {k: {"original": old["metrics"][k], "final": new["metrics"][k]}
                                 for k in ("nDCG@10", "MAP@10", "MRR@10", "Recall@10", "Recall@100", "Precision@10")}

    # ---- failures
    relevant = {q: {d for d, r in qrels[q].items() if r > 0} for q in ids}
    failure = {m: {"success": 0, "ranking": 0, "candidate": 0} for m in MODELS}
    none_top10, none_top100, per_query_rows = [], [], []
    for q in ids:
        kinds = {m: model_failures(runs[m][q], relevant[q]) for m in MODELS}
        for m, kind in kinds.items():
            failure[m][kind] += 1
        if all(k != "success" for k in kinds.values()):
            none_top10.append(q)
        if all(k == "candidate" for k in kinds.values()):
            none_top100.append(q)
        overlap = keyword_overlap(queries[q], relevant[q], corpus)
        per_query_rows.append({"query_id": q, "text": queries[q], "relevant": len(relevant[q]),
                               "overlap": round(overlap, 3), "categories": categories(queries[q], overlap),
                               "first_relevant": {m: first_relevant(runs[m][q], relevant[q]) for m in MODELS},
                               **{m: per_query[m][q][METRIC] for m in MODELS}})
    original_none = None
    if original:
        old_runs = {m: rankings(original, m)[0] for m in MODELS}
        original_none = sum(all(first_relevant(old_runs[m][q][:10], relevant[q]) is None for m in MODELS)
                            for q in original["query_ids"])

    # ---- categories
    names = list(per_query_rows[0]["categories"])
    category_table = {}
    for name in names:
        members = [r for r in per_query_rows if r["categories"][name]]
        category_table[name] = {"queries": len(members),
                                **{m: float(np.mean([r[m] for r in members])) if members else None for m in MODELS}}

    # ---- scenarios (counts on the final run; thresholds are descriptive, not tuned)
    best_single = lambda r: max(r["bm25"], r["dense"])
    scenarios = {
        "TF-IDF performs well (nDCG@10 >= 0.6)": lambda r: r["tfidf"] >= 0.6,
        "BM25 beats Dense by >= 0.3": lambda r: r["bm25"] - r["dense"] >= 0.3,
        "Dense beats BM25 by >= 0.3": lambda r: r["dense"] - r["bm25"] >= 0.3,
        "Hybrid RRF below Dense by >= 0.2": lambda r: r["dense"] - r["hybrid_rrf"] >= 0.2,
        "Weighted fusion beats both components by >= 0.1": lambda r: r["hybrid_weighted"] - best_single(r) >= 0.1,
        "Weighted fusion below its best component by >= 0.2": lambda r: best_single(r) - r["hybrid_weighted"] >= 0.2,
        "Every model misses the top 10": lambda r: max(r[m] for m in MODELS) == 0,
    }
    scenario_out = {}
    for name, rule in scenarios.items():
        members = [r for r in per_query_rows if rule(r)]
        members.sort(key=lambda r: (len(r["text"]), r["query_id"]))
        scenario_out[name] = {"count": len(members), "examples": [
            {k: r[k] for k in ("query_id", "text", "relevant", "first_relevant", *MODELS)} for r in members[:6]]}

    # ---- demo queries: short, readable, decisive differences, verified on the saved final rankings
    def readable(r):
        return 25 <= len(r["text"]) <= 75 and r["text"].isascii()

    def choose(rule, key):
        pool = [r for r in per_query_rows if readable(r) and rule(r)]
        pool.sort(key=key)
        return pool[0] if pool else None

    rules = {
        "lexical": lambda r: r["bm25"] >= 0.6 and r["dense"] == 0 and r["first_relevant"]["bm25"] == 1,
        "semantic": lambda r: r["dense"] >= 0.6 and r["bm25"] == 0 and r["first_relevant"]["dense"] == 1,
        "hybrid": lambda r: r["hybrid_weighted"] - best_single(r) >= 0.2 and r["first_relevant"]["hybrid_weighted"] == 1,
        "all_fail": lambda r: max(r[m] for m in MODELS) == 0 and all(v is None for v in r["first_relevant"].values()),
    }
    by_id = {r["query_id"]: r for r in per_query_rows}
    demo = {}
    for name, rule in rules.items():
        preferred = by_id.get(DEMO_CHOICES[name])
        if preferred and rule(preferred):  # hand-picked for readability, kept only if it passes the rule
            demo[name] = dict(preferred, selection="preferred question, verified")
        else:
            gap = (lambda r: -(r["bm25"] - r["dense"])) if name == "lexical" else \
                  (lambda r: -(r["dense"] - r["bm25"])) if name == "semantic" else \
                  (lambda r: -(r["hybrid_weighted"] - best_single(r))) if name == "hybrid" else (lambda r: 0)
            row = choose(rule, lambda r: (gap(r), len(r["text"])))
            demo[name] = dict(row, selection="automatic by rule") if row else None
    for row in demo.values():
        if row:
            row["top3"] = {m: [d for d, _ in runs[m][row["query_id"]][:3]] for m in MODELS}
            row["relevant_ids"] = sorted(relevant[row["query_id"]])

    example = demo.get("semantic") or next(iter(per_query_rows))
    doc = sorted(relevant[example["query_id"]])[0]
    judged_example = {"query_id": example["query_id"], "query": example["text"], "document_id": doc,
                      "passage": corpus[doc]["text"][:600], "relevance": 1}
    out = {"judged_example": judged_example, "source_report": str(FINAL), "source_created_at_utc": final.get("created_at_utc"), "original_report": str(ORIGINAL) if original else None, "metric": METRIC,
           "evaluated_queries": len(ids), "bootstrap": cis, "bootstrap_differences": diffs,
           "significance": rows, "significance_note": "Two-sided paired randomization test, 10,000 sign flips, seed 0; "
                                                      "Holm and Bonferroni over the 10 pairs.",
           "original_vs_final": comparison,
           "failures": {"per_model": failure, "no_model_top10": len(none_top10), "no_model_top100": len(none_top100),
                        "no_model_top10_original_run": original_none,
                        "definitions": {"candidate": "no judged relevant passage in the top 100",
                                        "ranking": "a judged relevant passage in the top 100 but not in the top 10",
                                        "success": "a judged relevant passage in the top 10"}},
           "categories": category_table,
           "category_rules": {"tokens": "lowercase word tokens, default preprocessing",
                              "contains a number": "any digit in the query text",
                              "financial abbreviation": "a listed abbreviation (IRA, 401k, ETF, HSA, ...) or a 2-5 "
                                                        "letter all-capitals word",
                              "keyword overlap": "largest share of the query's content words (no stopwords) found "
                                                 "in any one judged relevant passage"},
           "scenarios": scenario_out, "demo_queries": demo, "per_query": per_query_rows}
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved", OUT)
    print(json.dumps({k: out[k] for k in ("failures",)}, indent=2))
    for name, row in demo.items():
        print(name, row and {k: row[k] for k in ("query_id", "text", *MODELS)})
    illustrations()


# ----------------------------------------------------------------------------- presentation illustrations
ILLUSTRATION_QUERY = "How can I purchase a home?"
ILLUSTRATION_DOCS = {
    "A": "A mortgage can help someone buy a house.",
    "B": "You can purchase a home warranty to cover appliance repairs.",
    "C": "Index funds are a cheap way to invest for retirement.",
}
EMBEDDING_SENTENCES = {
    "housing": ["buy a house", "get a mortgage", "pay off my home loan", "rent or buy an apartment"],
    "retirement": ["save for retirement", "roll over my 401k", "open a Roth IRA", "pension payments"],
    "taxes": ["file my tax return", "claim a tax deduction", "capital gains tax", "owe the IRS money"],
}
IDF_WORDS = ("the", "money", "tax", "mortgage", "refinance", "amortization")
OUT_ILLUSTRATIONS = OUTPUT_DIR / "presentation" / "illustrations.json"


def illustrations():
    """Small real computations shown in the presentation (MiniLM similarities, corpus IDF, a judged pair)."""
    from sentence_transformers import SentenceTransformer
    from config import DEFAULTS
    from src.base_models.utils import document_text
    from src.data_loader import load_corpus
    model = SentenceTransformer(DEFAULTS.dense_model, revision=DEFAULTS.dense_revision, device=DEFAULTS.device)
    texts = [ILLUSTRATION_QUERY, *ILLUSTRATION_DOCS.values()]
    vectors = model.encode(texts, normalize_embeddings=True)
    pre = TextPreprocessor(DEFAULTS.preprocessing)
    q_terms = set(pre(ILLUSTRATION_QUERY))
    pairs = [{"id": key, "text": text, "cosine": float(vectors[0] @ vectors[i]),
              "shared_terms": sorted(q_terms & set(pre(text)))}
             for i, (key, text) in enumerate(ILLUSTRATION_DOCS.items(), 1)]
    sentences = [(topic, s) for topic, items in EMBEDDING_SENTENCES.items() for s in items]
    emb = model.encode([s for _, s in sentences], normalize_embeddings=True)
    centered = emb - emb.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    explained = float((np.linalg.svd(centered, compute_uv=False)[:2] ** 2).sum() /
                      (np.linalg.svd(centered, compute_uv=False) ** 2).sum())
    corpus = load_corpus(DATA_DIR, download=False)
    plain = TextPreprocessor()
    df = {w: 0 for w in IDF_WORDS}
    for doc in corpus.values():
        words = set(plain(document_text(doc)))
        for w in IDF_WORDS:
            df[w] += w in words
    n = len(corpus)
    idf = [{"word": w, "df": df[w], "idf_tfidf": float(np.log((1 + n) / (1 + df[w])) + 1),
            "idf_bm25": float(np.log((n - df[w] + 0.5) / (df[w] + 0.5)))} for w in IDF_WORDS]
    out = {"model": DEFAULTS.dense_model, "revision": DEFAULTS.dense_revision, "embedding_dimensions": int(vectors.shape[1]),
           "max_seq_length": int(model.max_seq_length), "query": ILLUSTRATION_QUERY, "pairs": pairs,
           "query_terms": sorted(q_terms),
           "projection": [{"topic": t, "text": s, "x": float(x), "y": float(y)} for (t, s), (x, y) in zip(sentences, coords)],
           "projection_note": f"First two principal components of the 384-d MiniLM embeddings "
                              f"({explained:.0%} of their variance among these sentences).",
           "corpus_documents": n, "idf_examples": idf,
           "note": "Sentences are illustrative; every number is computed with the real model and corpus."}
    OUT_ILLUSTRATIONS.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved", OUT_ILLUSTRATIONS)
    print(json.dumps({k: out[k] for k in ("pairs", "idf_examples")}, indent=1))
