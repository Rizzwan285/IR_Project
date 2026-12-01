"""Graphviz diagrams of the real pipeline (rendered by st.graphviz_chart, no extra dependency).

The architecture mirrors the code: TF-IDF and BM25 read preprocessed terms, Dense reads raw text,
and both hybrids fuse only BM25 and Dense. Relevance judgments feed evaluation, never retrieval.
"""
from config import DEFAULTS

C = {"tfidf": "#257de0", "bm25": "#f47230", "dense": "#00b894", "rrf": "#6a4ce2", "weighted": "#e24d8b"}
_HEAD = ('rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.45; pad=0.15; '
         'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#C9D1D8", '
         'fillcolor="#FFFFFF", fontcolor="#1F2A33", penwidth=1.2, margin="0.15,0.07"]; '
         'edge [color="#8A959D", arrowsize=0.7, penwidth=1.1, fontname="Helvetica", fontsize=10, fontcolor="#5B6872"];')


def _cluster(name, label, body, style="rounded,dashed", color="#C9D1D8"):
    return (f'subgraph cluster_{name} {{ label="{label}"; fontname="Helvetica"; fontsize=13; fontcolor="#34414B"; '
            f'color="{color}"; style="{style}"; {body} }}')


def architecture():
    k = DEFAULTS.fusion_candidate_k
    offline = _cluster("offline", "Offline (once, before any question)", f'''
        corpus [label="FiQA corpus\\n57,638 passages", shape=cylinder, fillcolor="#F3F5F7"];
        pre [label="Preprocessing\\nlowercase, tokens,\\nstopwords, stemming"];
        tfidf_i [label="TF-IDF matrix\\n(sparse vectors)", color="{C['tfidf']}", fillcolor="{C['tfidf']}1F", penwidth=2];
        bm25_i [label="BM25 inverted index\\n(postings, df, lengths)", color="{C['bm25']}", fillcolor="{C['bm25']}1F", penwidth=2];
        enc [label="MiniLM encoder\\n(pretrained)"];
        emb [label="Passage embeddings\\n57,638 x 384, cached", color="{C['dense']}", fillcolor="{C['dense']}1F", penwidth=2];
        corpus -> pre; pre -> tfidf_i; pre -> bm25_i; corpus -> enc [label="raw text"]; enc -> emb;''')
    online = _cluster("online", "Online (every question)", f'''
        q [label="User question", fillcolor="#141E44", fontcolor="#FFFFFF", color="#141E44"];
        qp [label="Same preprocessing"]; qe [label="Encode question"];
        tfidf [label="TF-IDF\\ncosine", color="{C['tfidf']}", fillcolor="{C['tfidf']}1F", penwidth=2];
        bm25 [label="BM25\\nscore", color="{C['bm25']}", fillcolor="{C['bm25']}1F", penwidth=2];
        dense [label="Dense\\ncosine", color="{C['dense']}", fillcolor="{C['dense']}1F", penwidth=2];
        rrf [label="Hybrid RRF\\n(ranks)", color="{C['rrf']}", fillcolor="{C['rrf']}1F", penwidth=2];
        wt [label="Hybrid Weighted\\n(normalized scores)", color="{C['weighted']}", fillcolor="{C['weighted']}1F", penwidth=2];
        out [label="Ranked passages", fillcolor="#E4E8FB", color="#3346C2", penwidth=2];
        q -> qp; q -> qe; qp -> tfidf; qp -> bm25; qe -> dense;
        bm25 -> rrf [label="top {k}"]; dense -> rrf; bm25 -> wt; dense -> wt [label="top {k}"];
        tfidf -> out; bm25 -> out; dense -> out; rrf -> out; wt -> out;''')
    return f'''digraph G {{ {_HEAD} newrank=true; compound=true;
        {offline} {online}
        tfidf_i -> tfidf [style=dashed]; bm25_i -> bm25 [style=dashed]; emb -> dense [style=dashed];
    }}'''


def evaluation():
    return f'''digraph E {{ {_HEAD}
        qs [label="Benchmark questions\\n(dev or test)"]; sys [label="Each of the 5 models\\nretrieves top 100"];
        runs [label="Ranked lists"]; qrels [label="Relevance judgments\\n(answer key)", shape=note, fillcolor="#FDF0D2", color="#D99A1E", penwidth=1.6];
        m [label="Metrics\\nP, R, F1, MRR, MAP, nDCG"]; s [label="Significance tests,\\nconfidence intervals"];
        qs -> sys -> runs -> m; qrels -> m; m -> s;
    }}'''


def experiment_workflow():
    return f'''digraph W {{ {_HEAD}
        dev [label="Dev questions (500)", fillcolor="#FDF0D2", color="#D99A1E", penwidth=1.6];
        a [label="1. Preprocessing\\nablation"]; b [label="2. BM25 k1 x b\\ngrid"];
        c [label="3. Fusion: RRF k,\\nalpha, depth"]; f [label="Freeze settings\\nin config.py", fillcolor="#141E44", fontcolor="#FFFFFF", color="#141E44"];
        test [label="Test questions (648)", fillcolor="#E4E8FB", color="#3346C2", penwidth=2];
        r [label="Report results,\\nsignificance, errors"];
        train [label="Train questions (5,500)\\nnot used: nothing is trained", fillcolor="#F3F5F7", fontcolor="#8A959D", color="#DDE2E6"];
        dev -> a -> b -> c -> f; f -> test [label="run once"]; test -> r;
    }}'''


def preprocessing_flow():
    return f'''digraph P {{ {_HEAD}
        t [label="Text"]; a [label="Lowercase"]; b [label="Tokenize\\n(word characters)"];
        c [label="Remove stopwords"]; d [label="Porter stemming"]; e [label="Index terms"];
        t -> a -> b -> c -> d -> e;
    }}'''
