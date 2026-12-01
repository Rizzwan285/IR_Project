# FinSearch: Information Retrieval Course Project Enhancement

## 1. Project context

This repository contains my academic Information Retrieval course project, FinSearch.

Repository: https://github.com/Rizzwan285/IR_Project

The project is a financial information retrieval system built using the BEIR FiQA-2018 dataset.

The current implementation includes:

- TF-IDF retrieval
- Okapi BM25 retrieval
- Dense retrieval using all-MiniLM-L6-v2
- Hybrid Reciprocal Rank Fusion
- Hybrid Weighted Score Fusion
- Precision, Recall, F1, MRR, MAP and nDCG evaluation
- Hybrid hyperparameter tuning
- Statistical significance testing
- Model agreement analysis
- Retrieval latency benchmarking
- Streamlit application
- Existing documentation, handbook, tests and experimental results

Verify these details against the actual repository before proceeding.

The objective is to enhance the existing project so that it demonstrates a broad range of concepts taught in our Information Retrieval course while remaining simple enough for undergraduate students to understand, explain and defend during a project presentation and viva.

Our professor places considerable importance on the actual concepts and algorithms implemented from the course syllabus. Therefore, the project should demonstrate not only good retrieval performance but also an understanding of text processing, indexing, query processing, ranking algorithms, statistical language models and evaluation.

Do not turn this into an unnecessarily complicated research project. We would rather have fewer algorithms implemented correctly, thoroughly evaluated and clearly explained than numerous sophisticated features that are difficult to understand.

## 2. Git branch and repository safety

Before modifying any files:

1. Inspect the current Git status, branch and existing uncommitted changes.
2. Identify the appropriate existing branch and commit from which to start.
3. Create a separate branch named `feature/ir-syllabus-enhancement`.
4. Perform all enhancements on this new branch.
5. Preserve the original branch and all existing project functionality.

If existing uncommitted changes could conflict with the new work, do not overwrite, discard or automatically stash them without understanding their purpose.

Follow these strict rules:

- Do not modify the main branch directly.
- Do not merge the new branch into main.
- Do not push changes to GitHub without explicit permission.
- Do not force-push or rewrite Git history.
- Do not remove existing contributors or their work.
- Do not modify repository ownership, collaborators, permissions or settings.
- Do not add Claude, Anthropic or any AI service as a collaborator or contributor.
- Do not add AI co-author trailers to commits.
- Do not modify Git identity or authorship configuration.
- Do not introduce unnecessary AI branding or attribution.
- Do not commit credentials, model weights, datasets or large generated caches unless explicitly permitted by existing repository conventions.
- Respect university academic integrity and disclosure requirements.

At the end, clearly report the branch name and the changes made.

## 3. Initial repository audit

Thoroughly inspect the existing repository before implementation.

Review:

- Source code and architecture
- Configuration files
- Dataset loading and preprocessing
- Retrieval implementations
- Evaluation pipeline
- Hyperparameter tuning
- Experimental artifacts
- Streamlit application and all existing pages
- Tests
- README
- Documentation
- The existing `doc/handbook` directory and its contents

Verify the actual handbook path. If the repository uses a slightly different documentation directory structure, update the existing canonical handbook rather than creating a duplicate.

Identify functionality that is already implemented, partially implemented or missing.

Reuse existing components wherever possible. Avoid rewriting functioning code or unnecessarily restructuring the entire repository.

Preserve the original experimental results and configurations to allow a meaningful comparison between the original and enhanced project.

Create a concise implementation roadmap before beginning the enhancements, then proceed with the implementation rather than stopping at the planning stage.

## 4. Course syllabus

The Information Retrieval course covers the following topics:

### Introduction to Information Retrieval

- Tokenization
- Stopword removal
- Stemming
- Lemmatization
- Zipf's law
- Heaps' law
- Spelling correction
- Hamming distance
- Longest Common Subsequence
- Levenshtein edit distance
- Boolean Retrieval Model

### Ranking and Evaluation

- Vector Space Model
- TF-IDF
- Precision
- Recall
- F-measures
- Mean Reciprocal Rank
- Mean Average Precision
- Normalized Discounted Cumulative Gain
- Test collection design
- Relevance judgments

### Probabilistic Retrieval

- Probabilistic Ranking Principle
- Binary Independence Model
- Okapi BM25

### Statistical Language Models

- Query Likelihood
- Smoothing methods
- Query expansion
- Relevance feedback
- Novelty and diversity

### Topic Models

- Latent Semantic Indexing
- Probabilistic Latent Semantic Indexing
- Latent Dirichlet Allocation

### Link Analysis

- World Wide Web as a graph
- PageRank
- HITS
- Topic-specific PageRank
- Personalized PageRank

### Indexing and Searching

- Ziv-Lempel compression
- Variable-Byte encoding
- Gamma encoding
- Golomb encoding
- Gap encoding
- TAAT
- DAAT
- WAND
- Fagin's algorithm
- Shingling
- MinHash
- Locality-Sensitive Hashing

### Unsupervised Retrieval

- Word embeddings
- Clustering

### Supervised Retrieval

- Learning to Rank

### Retrieval-Augmented Generation

We do not need to implement every topic.

The following sections specify the intentionally reduced scope. Do not expand the scope merely to maximize the number of covered syllabus topics.

## 5. Text preprocessing and corpus analysis

### 5.1 Preprocessing

Review and reuse the existing preprocessing functionality.

Support configurable:

- Tokenization
- Lowercasing
- Stopword removal
- Stemming using Porter Stemmer
- Lemmatization using WordNet Lemmatizer

Apply consistent preprocessing to documents and queries for lexical retrieval.

Do not unnecessarily preprocess text passed to the pretrained dense encoder.

Perform a small preprocessing ablation study using:

1. Basic preprocessing.
2. Basic preprocessing with stopword removal.
3. Basic preprocessing with stemming.
4. Basic preprocessing with lemmatization.
5. Stopword removal with stemming.
6. Stopword removal with lemmatization.

Evaluate these configurations using TF-IDF and BM25 on the development set.

Report vocabulary size, nDCG@10, MAP@10 and relevant efficiency measurements.

Select appropriate configurations based on the results rather than assuming that more preprocessing is always better.

Preserve meaningful financial terminology, abbreviations, numbers and negations.

### 5.2 Zipf's law

Calculate actual term frequencies from the FiQA corpus.

Generate:

- Word frequency versus frequency rank plot.
- Log-log visualization.
- Fitted Zipf exponent.
- A simple interpretation of the observed results.

Explain why a few words occur frequently while most occur rarely.

### 5.3 Heaps' law

Measure vocabulary growth as more corpus tokens are processed.

Fit the parameters in the standard Heaps' law formula.

Generate observed and fitted vocabulary growth curves.

Use deterministic corpus ordering.

Both analyses must use actual corpus statistics, not illustrative or fabricated data.

## 6. Spelling correction

Implement the following edit-distance concepts:

- Hamming distance
- Longest Common Subsequence
- Levenshtein distance

Prefer simple, understandable implementations with unit tests and hand-calculated examples.

Use Levenshtein distance as the primary spelling correction method.

Use the existing corpus vocabulary and word frequencies to generate useful spelling suggestions.

If necessary, use a simple character n-gram shortlist to avoid comparing every possible vocabulary term.

Provide a clean "Did you mean?" feature in the search interface.

Do not automatically replace valid financial terms, abbreviations, stock tickers or numerical expressions.

Create a reproducible spelling robustness experiment by introducing controlled spelling errors into a fixed subset of development queries.

Compare:

- Retrieval performance with original queries.
- Retrieval performance with misspelled queries.
- Retrieval performance after spelling correction.
- Spelling correction accuracy.
- Correction latency.

Tune a small number of parameters, such as maximum edit distance and candidate selection.

Keep this feature straightforward. Do not introduce a separate neural spelling correction model.

## 7. Inverted indexing and Boolean retrieval

This is one of the most important additions because it demonstrates the core indexing and searching concepts taught in our course.

### 7.1 Inverted index

Implement a reusable inverted index containing:

- Terms
- Sorted document posting lists
- Term frequencies
- Document frequencies
- Collection term frequencies
- Document lengths
- Average document length
- Total corpus token count
- Stable document ID mappings

The index should be shared by relevant lexical and probabilistic retrieval methods.

Support serialization and loading so that the index does not need to be rebuilt unnecessarily.

Provide a simple interactive index inspector within the application.

Users should be able to enter a word and view:

- Documents containing that word.
- Posting lists.
- Term frequencies.
- Document frequency.
- Collection frequency.
- IDF.

### 7.2 Boolean retrieval

Implement:

- AND
- OR
- NOT
- Parentheses
- Correct operator precedence

Example queries:

- `loan AND interest`
- `loan OR mortgage`
- `loan AND NOT insurance`
- `(loan OR mortgage) AND bank`

Implement safe parsing and posting list operations.

Do not use Python eval for processing Boolean expressions.

Provide Boolean retrieval as a separate search mode.

Boolean retrieval produces a matching document set rather than an intrinsic relevance ranking. Do not invent relevance scores for Boolean results.

Evaluate and demonstrate Boolean retrieval using set-based metrics and appropriate queries rather than presenting it as directly equivalent to ranked retrieval.

### 7.3 TAAT and DAAT

Implement Term-at-a-Time and Document-at-a-Time query processing using the inverted index.

Use BM25 as the common scoring function.

Compare:

1. Existing rank_bm25 implementation.
2. Inverted-index BM25 using TAAT.
3. Inverted-index BM25 using DAAT.

Ensure all three implementations use consistent preprocessing, scoring formulas, candidate handling and deterministic tie-breaking.

Explicitly handle repeated query terms, negative IDF values, zero-score documents and empty documents.

Verify score and ranking equivalence under the same scoring assumptions.

Measure:

- Mean retrieval latency.
- Median retrieval latency.
- P95 retrieval latency.
- Number of postings processed.
- Index construction time.
- Memory usage where practical.

Do not assume that TAAT or DAAT will necessarily outperform the existing implementation. Report actual measurements.

Provide a small visual explanation of how TAAT and DAAT process a query, supported by actual posting lists or a clearly labelled educational example.

Do not implement WAND or Fagin's algorithm in this reduced project scope.

## 8. Index compression

Implement only the following compression concepts:

- Gap encoding
- Variable-Byte encoding
- Elias Gamma encoding

Keep the implementations simple and understandable.

Demonstrate how sorted document IDs can be converted into gaps and how those gaps can be encoded using Variable-Byte and Gamma encoding.

Evaluate these methods using actual posting lists from the inverted index.

Report:

- Original uncompressed size.
- Compressed size.
- Compression ratio.
- Encoding time.
- Decoding time.
- Bits per posting where appropriate.

Use consistent storage assumptions when comparing compression methods.

Implement round-trip tests to verify exact reconstruction of the original posting lists.

Handle zero values, empty lists and malformed input appropriately.

Since Gamma encoding operates on positive integers, document how zero values and document IDs are represented.

Integrate at least one compressed format into actual index persistence. Do not leave all compression implementations as disconnected toy demonstrations.

Do not implement Golomb encoding or Ziv-Lempel compression in the reduced scope.

## 9. Retrieval models

Preserve the existing retrieval models and add only the following syllabus-relevant methods.

### 9.1 TF-IDF

Preserve the existing TF-IDF implementation.

Ensure the documentation clearly explains:

- Term Frequency.
- Inverse Document Frequency.
- Vector Space Model.
- Cosine similarity.
- Sparse document representations.
- How the final relevance score is calculated.

Include a simple hand-calculated example.

### 9.2 Binary Independence Model

Implement a simple BIM-inspired probabilistic retrieval baseline using binary query-term presence and Robertson–Sparck Jones IDF under the appropriate assumptions.

The purpose is to demonstrate how probabilistic retrieval differs from TF-IDF and how BM25 extends simpler probabilistic ranking concepts.

Explain:

- Probabilistic Ranking Principle.
- Binary term presence.
- Assumptions of term independence.
- Relationship between BIM and BM25.

Clearly distinguish the no-relevance-statistics approximation from a fully estimated relevance-feedback BIM.

Evaluate this model through the existing ranked retrieval pipeline.

### 9.3 BM25 hyperparameter tuning

Preserve the existing BM25 default configuration as a baseline.

Perform grid search on the development dataset.

Suggested parameter ranges:

- k1: 0.5, 1.0, 1.5, 2.0, 2.5, 3.0.
- b: 0.0, 0.25, 0.5, 0.75, 1.0.

Use development nDCG@10 as the primary selection metric.

Save the complete tuning results and generate an actual performance heatmap.

Compare the default BM25 configuration with the tuned configuration.

Explain:

- What k1 controls.
- What b controls.
- Why the original default values were used.
- How the new values were experimentally selected.
- Whether tuning actually improves performance.

Do not claim the selected values are universally optimal. They are the best values among the tested configurations on the development dataset.

### 9.4 Query Likelihood Model

Implement a unigram statistical language model for retrieval.

The model should rank documents according to the likelihood of generating the user's query.

Implement three configurable smoothing methods:

1. Additive or Laplace smoothing.
2. Jelinek-Mercer smoothing.
3. Dirichlet prior smoothing.

Keep these under one common retrieval model with selectable smoothing rather than unnecessarily creating separate architectures.

Use existing collection statistics from the inverted index.

Perform scoring in log space.

Handle:

- Missing query terms.
- Empty documents.
- Out-of-vocabulary terms.
- Repeated query terms.
- Numerical stability.

Ensure smoothing is mathematically correct for documents that do not contain query terms.

Use small hyperparameter searches:

- Additive alpha: 0.01, 0.1, 0.5, 1.
- Jelinek-Mercer lambda: 0.1, 0.3, 0.5, 0.7, 0.9.
- Dirichlet mu: 50, 100, 250, 500, 1000, 2000.

Save the development results and select the best configuration for each smoothing method.

Compare the methods against TF-IDF and BM25.

Include simple explanations of why smoothing is necessary.

### 9.5 Latent Semantic Indexing

Implement LSI using truncated SVD on the existing sparse TF-IDF matrix.

Reuse existing TF-IDF representations wherever possible.

Avoid converting the entire sparse document-term matrix into a dense matrix.

Represent documents and queries in the same reduced-dimensional space.

Use cosine similarity for retrieval.

Tune latent dimensions using a small search range such as:

- 50
- 100
- 200
- 300

Compare LSI with TF-IDF and MiniLM Dense retrieval.

Explain LSI as a classical method for identifying latent relationships between words and documents.

Do not implement probabilistic LSI or LDA.

### 9.6 Dense retrieval

Preserve the existing MiniLM-based Dense retrieval implementation.

Reuse cached document embeddings.

Do not train a new neural network or introduce another pretrained embedding model merely to increase the number of methods.

Clearly explain:

- Sentence embeddings.
- Semantic similarity.
- Cosine similarity.
- Bi-encoder architecture.
- Document embedding caching.
- Vocabulary mismatch.
- Differences between sparse and dense representations.

## 10. Hybrid retrieval

Preserve the existing:

- Standard Reciprocal Rank Fusion.
- Weighted Score Fusion.

Add Weighted Reciprocal Rank Fusion.

The new method should assign configurable weights to the contributions from BM25 and Dense rankings.

Compare:

1. Standard RRF.
2. Weighted RRF.
3. Weighted Score Fusion.

Retune the hybrid configurations after selecting the final BM25 parameters and preprocessing configuration.

Use reasonable search ranges for:

- Fusion weight.
- RRF constant.
- Candidate retrieval depth.

Reuse cached rankings and relevance scores to avoid repeatedly executing expensive retrieval models.

Handle missing candidates, constant-score normalization and deterministic tie-breaking.

Investigate whether Weighted RRF improves upon standard RRF and why weighted fusion may perform better than equal-weight fusion.

Do not assume the new method must outperform the existing ones.

Include visualizations explaining the difference between rank fusion and score fusion.

## 11. Relevance feedback and simple query expansion

Implement Rocchio relevance feedback using existing TF-IDF vectors.

Allow users to mark retrieved documents as relevant or irrelevant.

Update the query representation using:

- Original query vector.
- Relevant document centroid.
- Nonrelevant document centroid.

Display how the updated query representation changes the retrieval results.

Optionally display newly emphasized terms as a simple form of query expansion.

Keep the implementation focused on Rocchio rather than adding RM3 or other complicated relevance models.

Conduct a small reproducible experiment using simulated relevance feedback on development queries.

Only expose relevance judgments for documents that were actually shown during the initial retrieval.

Do not use unseen relevant documents to artificially improve results.

Tune a small number of Rocchio parameter combinations and document the selected values.

Clearly distinguish explicit relevance feedback from automatic pseudo-relevance feedback.

## 12. Document clustering

Implement K-means or MiniBatch K-means clustering using the existing MiniLM document embeddings.

Do not train Word2Vec or another embedding model.

Use a small selection of cluster counts, such as 5, 10, 15 and 20.

Evaluate clustering using:

- Silhouette score on a deterministic sample.
- Cluster size distribution.
- Representative documents.
- Characteristic terms.

Provide a simple visualization of document clusters using PCA or another straightforward dimensionality reduction method.

Make it clear that the two-dimensional plot is a visualization of higher-dimensional embeddings.

Allow users to browse representative documents from each cluster if straightforward.

Clustering should remain a lightweight analytical feature. It does not need to become part of the primary retrieval pipeline.

Document that MiniLM is a pretrained sentence encoder and that K-means is the unsupervised learning component.

## 13. Learning to Rank

Implement a simple pointwise Learning to Rank model using Logistic Regression.

This is the only new supervised learning method required.

Use the official FiQA training queries and relevance judgments for training.

Generate a manageable candidate set for each training query using the existing retrievers.

Use a small and interpretable feature set, such as:

- TF-IDF similarity.
- BM25 score.
- Dense similarity.
- LSI similarity.
- Query-document keyword overlap.
- Document length.
- Individual retrieval ranks if useful.

Avoid adding unnecessary features.

Train Logistic Regression to predict relevance and rank candidate documents according to the predicted relevance score.

Use the development dataset to select:

- Regularization strength.
- Class weighting.
- Candidate depth.
- Feature configuration, if needed.

Handle feature scaling, missing values and class imbalance appropriately.

Fit learned preprocessing and normalization parameters using training data only.

Document that unjudged documents used as negatives are assumed negatives rather than necessarily verified irrelevant documents.

Do not inject known relevant documents into development or test retrieval results.

Distinguish candidate generation recall from reranking performance.

Compare Learning to Rank against the manually weighted hybrid model.

Provide a simple feature coefficient visualization and explain how the model learns the relative importance of retrieval features.

Do not add LambdaMART, neural Learning to Rank models, cross-encoders or other advanced reranking models.

## 14. Final supported retrieval methods

The enhanced project should contain approximately the following eleven retrieval methods:

1. Boolean Retrieval.
2. TF-IDF.
3. Binary Independence Model.
4. BM25.
5. Query Likelihood with configurable smoothing.
6. Latent Semantic Indexing.
7. MiniLM Dense Retrieval.
8. Standard Reciprocal Rank Fusion.
9. Weighted Reciprocal Rank Fusion.
10. Weighted Score Fusion.
11. Logistic Regression Learning to Rank.

The original BM25 configuration and individual smoothing variants can be retained as experimental configurations.

Do not present every parameter combination as a separate retrieval model in the main application.

Spelling correction and relevance feedback should be optional query-processing features.

Clustering and compression should be analytical and indexing features rather than unnecessary retrieval model variants.

## 15. Explicitly excluded functionality

To keep the project manageable, do not implement:

- Probabilistic LSI.
- LDA.
- Word2Vec training.
- PageRank.
- HITS.
- Personalized PageRank.
- Topic-specific PageRank.
- WAND.
- Fagin's algorithm.
- Golomb encoding.
- Ziv-Lempel compression.
- RM3.
- LambdaMART.
- Cross-encoder reranking.
- MinHash and LSH.
- MMR diversity reranking.
- RAG or chatbot functionality.

Do not add additional advanced models without a compelling reason and explicit approval.

Document why these topics were omitted.

For example, traditional link analysis is not naturally applicable to FiQA because the dataset does not contain a suitable native hyperlink graph.

The purpose of the reduced scope is to cover a broad range of syllabus topics while keeping the project understandable and maintainable.

## 16. Experimental methodology and hyperparameter tuning

Experimental rigor is a major requirement.

Every significant retrieval model and analytical component should have meaningful validation.

Do not merely implement algorithms and display them in the application without evaluating them.

### 16.1 Dataset separation

Use:

- Training queries for supervised Learning to Rank.
- Development queries for hyperparameter selection and ablation experiments.
- Test queries for evaluation of frozen configurations.

Unsupervised corpus statistics and document representations may be fitted on the searchable corpus without using query relevance labels.

Preserve the original experimental results.

Since the existing test results have already been examined, describe subsequent test evaluations as follow-up experiments.

Do not select new hyperparameters based on test performance.

### 16.2 Hyperparameter tuning

Perform manageable and systematic experiments for:

- Preprocessing.
- BM25.
- Query Likelihood smoothing.
- LSI dimensions.
- Spelling correction.
- Rocchio feedback.
- Hybrid fusion.
- K-means clustering.
- Logistic Regression.

Use development nDCG@10 as the main selection metric for ranked retrieval.

Use task-appropriate metrics for compression, spelling correction and clustering.

Do not perform a massive joint grid search over every possible combination of parameters.

Use staged tuning, cached intermediate results and deterministic seeds.

Save:

- All tested configurations.
- Corresponding evaluation metrics.
- Selected hyperparameters.
- Random seeds.
- Experiment configuration.
- Hardware and software information where relevant.

Clearly explain why each final configuration was selected.

### 16.3 Retrieval evaluation

Retain the existing metrics:

- Precision.
- Recall.
- F1.
- MRR.
- MAP.
- nDCG.

Retain the existing evaluation cutoffs of 1, 3, 5, 10, 20 and 100 where appropriate.

Use nDCG@10 as the primary comparison metric.

Retain existing statistical significance testing.

Where straightforward, add:

- 95% bootstrap confidence intervals.
- Mean, median and P95 latency.
- Candidate recall for reranking.
- Index storage size.
- Index construction time.

Update the multiple-comparison correction appropriately when comparing additional models.

Do not unnecessarily rewrite the existing evaluation pipeline.

### 16.4 Efficiency benchmarking

Use consistent hardware and benchmark conditions.

Include warmup queries and repeated measurements.

Separate one-time indexing and model loading costs from cached query retrieval latency.

Measure the difference between the original BM25 implementation and the new indexed implementations.

Report actual results even if an optimized implementation does not improve performance.

### 16.5 Error analysis

Extend the existing error analysis.

Investigate:

- Queries where BM25 performs better than Dense.
- Queries where Dense performs better than BM25.
- Queries where hybrid retrieval helps.
- Queries where LSI performs differently from TF-IDF.
- Queries where Learning to Rank improves or worsens results.
- Queries where all models fail.
- Effects of spelling correction.
- Effects of preprocessing and relevance feedback.

Use simple query categories such as query length, vocabulary overlap and financial abbreviations.

Distinguish retrieval failures from ranking failures.

Provide actual examples alongside aggregate statistics rather than relying only on selected successful cases.

### 16.6 Experiment artifacts

All reported results must come from actual executed experiments.

Save results in structured JSON, CSV or existing repository formats.

The application and documentation should use these artifacts as their source of truth.

Do not fabricate metrics, graphs, tuning results or example performance improvements.

If an experiment cannot be completed due to computational limitations, clearly mark it as pending and provide reproducible commands.

## 17. Application enhancement and design

Extend the existing Streamlit application while preserving functionality.

Organize the application logically, preferably using the following sections or equivalent existing pages:

- Overview.
- Search.
- Compare Models.
- Corpus and Text Analysis.
- Indexing and Query Processing.
- Topics and Clusters.
- Evaluation and Experiments.
- Methods.
- Presentation.

Retain the existing Query Explorer functionality within an appropriate section.

Do not create a separate main navigation tab for every algorithm.

### Search functionality

Support:

- Ranked retrieval.
- Model selection organized by retrieval family.
- Boolean retrieval.
- Spelling suggestions.
- Optional relevance feedback.
- Search result highlighting.
- Relevance score breakdowns.

### Corpus and Text Analysis

Display:

- Dataset statistics.
- Vocabulary statistics.
- Zipf's law.
- Heaps' law.
- Preprocessing experiment results.

### Indexing and Query Processing

Display:

- Interactive inverted index inspection.
- Posting lists.
- Term frequencies.
- Document frequencies.
- Boolean query examples.
- Gap encoding.
- Variable-Byte and Gamma encoding explanations.
- Actual compression benchmarks.
- TAAT and DAAT visualizations.
- Query processing efficiency comparisons.

This section is particularly important for demonstrating the course concepts to our professor.

### Topics and Clusters

Display:

- K-means clusters.
- Representative documents.
- Characteristic terms.
- Cluster quality metrics.
- A clear dimensionality-reduction visualization.

### Evaluation and Experiments

Display:

- Retrieval model comparisons.
- Metric comparisons.
- Hyperparameter tuning heatmaps and curves.
- Preprocessing ablation results.
- Language model smoothing comparisons.
- Statistical significance.
- Confidence intervals.
- Efficiency comparisons.
- Error analysis.

### Methods

Provide concise mathematical formulas and simple explanations of the implemented algorithms.

Explain the selected hyperparameters and relevant limitations.

## 18. Dedicated Presentation tab

Create a new main navigation tab called **Presentation**.

This tab should be specifically designed for presenting the entire project to our Information Retrieval professor.

It should function like a clean, structured, interactive academic presentation embedded within the application.

It should not simply duplicate the existing README or display a long wall of text.

The presentation must explain the project from the beginning, assuming the audience has not previously seen our implementation.

Use approximately the following sequence.

### Section 1: Project introduction

Explain:

- Project name.
- Problem statement.
- Motivation.
- Why financial information retrieval is useful.
- Main objectives.

Include a concise overview of the project.

### Section 2: Dataset

Explain:

- BEIR.
- FiQA-2018.
- Corpus size.
- Training, development and test splits.
- Queries and relevance judgments.

Use a clean dataset split visualization and a small example showing a query, document and relevance judgment.

Verify all numbers against actual dataset artifacts.

### Section 3: System architecture

Create a clear architecture diagram showing:

- Document collection.
- Preprocessing.
- Inverted index.
- Sparse and dense document representations.
- Query processing.
- Retrieval models.
- Hybrid fusion.
- Learning to Rank.
- Search results.
- Evaluation.

Use a visually coherent diagram rather than a large text-based flowchart.

Explain the offline indexing stage and online retrieval stage.

### Section 4: Text processing

Explain:

- Tokenization.
- Stopword removal.
- Stemming.
- Lemmatization.

Use a simple sentence and visually show how it changes under each preprocessing method.

Include actual preprocessing ablation results.

Present Zipf's and Heaps' law visualizations with simple interpretations.

### Section 5: Inverted indexing

Explain what an inverted index is and why it improves retrieval efficiency.

Use a small example document collection and show how terms map to posting lists.

Demonstrate how Boolean operations use these posting lists.

Include an interactive example if practical.

### Section 6: Query processing and compression

Explain:

- TAAT.
- DAAT.
- Gap encoding.
- Variable-Byte encoding.
- Gamma encoding.

Use clear visualizations showing the steps involved.

Show actual index compression ratios and TAAT versus DAAT benchmark results.

Distinguish educational examples from measured results.

### Section 7: Retrieval models

Introduce all retrieval families progressively.

For each model, explain:

- What the model does.
- How it works in simple terms.
- What gives a document a high relevance score.
- Its main advantage.
- Its main limitation.

Cover:

- Boolean Retrieval.
- TF-IDF.
- BIM.
- BM25.
- Query Likelihood.
- LSI.
- Dense Retrieval.

Use one consistent example query wherever possible so that the audience can easily understand the differences between models.

Avoid overly complicated mathematical explanations. Include essential formulas, but explain the intuition first.

### Section 8: Hybrid retrieval

Explain:

- Why lexical and semantic retrieval complement each other.
- Standard RRF.
- Weighted RRF.
- Weighted Score Fusion.
- Why normalization is necessary.
- How fusion weights were selected.

Include a visual example of two ranked lists being combined.

Also include a simple weighted-score calculation.

### Section 9: Learning to Rank

Explain:

- Why manually selected fusion weights may be limited.
- How query-document features are constructed.
- How Logistic Regression learns from relevance judgments.
- How documents are reranked.

Show the actual model coefficients in a simple visualization.

Do not turn this into a lengthy machine learning lecture.

### Section 10: Additional features

Briefly demonstrate:

- Spelling correction.
- Rocchio relevance feedback.
- Document clustering.

Use clear examples and actual experimental findings.

### Section 11: Experimental methodology

Explain:

- Training, development and test separation.
- Hyperparameter tuning.
- Ablation studies.
- Evaluation metrics.
- Statistical significance.
- Reproducibility.

Include a visual explanation of the experimental workflow.

Explain why development data is used for parameter selection.

### Section 12: Hyperparameter experiments

Show the most important actual experimental visualizations:

- BM25 parameter heatmap.
- Preprocessing comparison.
- Language model smoothing comparison.
- LSI dimension comparison.
- Hybrid weight tuning.
- Learning to Rank tuning.

Do not overwhelm the presentation with every individual experimental result.

Select the most informative graphs and provide concise interpretations.

### Section 13: Final results

Present:

- Overall nDCG@10 comparison.
- MAP and Recall comparisons where useful.
- Original versus enhanced project results.
- Retrieval latency comparison.
- Index compression results.
- Statistical significance findings.

Highlight important conclusions, not just the numerical winner.

Explain why particular methods performed better or worse.

Do not claim improvement when the experiments do not support it.

### Section 14: Error analysis

Present a small number of actual queries demonstrating:

- Lexical retrieval strengths.
- Semantic retrieval strengths.
- Hybrid retrieval improvements.
- Cases where retrieval fails.
- Cases where Learning to Rank does not improve results.

Use side-by-side comparisons where appropriate.

Explain the limitations of the models honestly.

### Section 15: Syllabus coverage

Include a clean table mapping the course topics to the functionality implemented in the project.

Distinguish:

- Fully implemented topics.
- Partially covered topics.
- Topics explained theoretically.
- Topics intentionally omitted.

This section should make it immediately clear to our professor which course concepts we have practically implemented.

### Section 16: Conclusion

Summarize:

- What we implemented.
- What we learned.
- Main experimental findings.
- Main limitations.
- Reasonable future improvements.

End with a concise conclusion rather than generic promotional language.

### Presentation experience

The Presentation tab should support a smooth presentation flow.

Consider:

- Clearly numbered sections.
- Previous and Next navigation.
- A section selector or table of contents.
- Presentation progress indicator.
- Clean layouts that fit a projector or laptop screen.
- Large and readable visualizations.
- Minimal distractions.
- Consistent headings.
- Concise text.
- Interactive demonstrations where they add genuine value.

Avoid unnecessary animations and decorative elements.

The presentation should be usable without running expensive experiments live.

Load measured results from saved experiment artifacts.

Make the presentation suitable for approximately 15 to 20 minutes, with additional detail available in the other application tabs if the professor asks questions.

## 19. Visual design and human-written content

Improve the visual appearance of the entire existing application, not just the new pages.

The website should look like a polished academic project designed and written by students rather than a generic AI-generated dashboard.

### Visual design requirements

- Use a clean and consistent design language.
- Maintain readable typography.
- Use a restrained and professional color palette.
- Keep consistent spacing and alignment.
- Use appropriate chart sizes.
- Reduce unnecessary visual clutter.
- Make navigation intuitive.
- Maintain sufficient contrast.
- Ensure the application works properly on ordinary laptop screens and presentation displays.
- Prefer clear charts, meaningful diagrams and useful tables over decorative components.

Avoid common generic AI-generated design patterns such as:

- Excessive gradient backgrounds.
- Excessive rounded cards.
- Unnecessary colored badges.
- Too many icons.
- Excessive emojis.
- Repeated generic card layouts.
- Unnecessary shadows and decorative borders.
- Oversized titles.
- Promotional or marketing-style copy.
- Artificially dramatic headings.
- Repetitive descriptions.

Do not redesign the existing application from scratch if its current design can be improved incrementally.

### Writing style requirements

All user-facing content should be simple, natural and academically appropriate.

Write as a knowledgeable undergraduate student explaining their own project.

Use straightforward language and explain technical terms before relying on them.

Avoid unnecessarily sophisticated vocabulary.

Avoid generic AI-style expressions such as:

- Seamlessly integrates.
- Leverages cutting-edge techniques.
- Unlocks powerful insights.
- Robust and comprehensive solution.
- Revolutionizes financial information retrieval.
- Delves into.
- In today's rapidly evolving landscape.

Do not use promotional language or exaggerated claims.

Prefer short, meaningful paragraphs and concise explanations.

### Punctuation requirements

Remove unnecessary em dashes and en dashes from existing and newly written user-facing prose.

Use commas, periods, parentheses or colons instead.

Avoid using hyphens as sentence separators.

Apply this requirement to:

- Application headings.
- Application descriptions.
- Presentation content.
- Chart titles.
- README.
- Handbook.
- Other project documentation.

Do not blindly remove hyphens from source code, mathematical expressions, URLs, identifiers, Markdown syntax, command-line flags or legitimate technical terms such as TF-IDF.

The goal is natural writing, not breaking valid syntax or established terminology.

## 20. Visualization requirements

Create meaningful visualizations that help explain the algorithms and experimental results.

At minimum, include:

- Dataset split visualization.
- System architecture diagram.
- Preprocessing example.
- Zipf's law plot.
- Heaps' law plot.
- Inverted index diagram.
- Boolean retrieval demonstration.
- TAAT and DAAT comparison.
- Gap encoding illustration.
- Compression comparison chart.
- BM25 hyperparameter heatmap.
- Language model smoothing comparison.
- LSI dimensionality experiment.
- Fusion weight tuning curve.
- K-means cluster visualization.
- Learning to Rank feature coefficients.
- Overall retrieval performance comparison.
- Retrieval latency comparison.

All experimental charts must be generated from actual saved experiment results.

Educational examples may use small constructed datasets, but they must be clearly identified as illustrative examples.

Use consistent model colors across all comparison charts.

Include readable axis labels, appropriate legends and units.

Avoid misleading scales, unnecessary three-dimensional charts and excessive decoration.

Ensure figures are understandable without requiring lengthy explanations.

## 21. Search result explainability

Improve the existing search result explanations.

Where applicable, show:

- Matching query terms.
- Term frequencies.
- IDF.
- Individual BM25 term contributions.
- TF-IDF similarity.
- Dense similarity.
- Individual model ranks.
- Normalized hybrid component scores.
- Weighted fusion contributions.
- Learning to Rank feature contributions.
- Changes caused by relevance feedback.

Highlight matching terms within document passages.

Keep the interface simple, with detailed score explanations available through expandable sections if necessary.

Do not claim to fully explain the internal reasoning of a pretrained transformer using similarity scores alone.

The objective is to help us understand and demonstrate why each retrieval algorithm produces its results.

## 22. Update doc/handbook

The existing handbook is an important deliverable and must be updated comprehensively.

Inspect the actual contents and structure of `doc/handbook` before making changes.

Preserve its established organization where appropriate.

Update all affected sections so that the handbook accurately describes the final enhanced project.

The handbook should explain:

1. Project overview and motivation.
2. Dataset and relevance judgments.
3. Complete architecture.
4. Text preprocessing.
5. Zipf's and Heaps' laws.
6. Edit distances and spelling correction.
7. Inverted indexing.
8. Boolean retrieval.
9. TAAT and DAAT.
10. Index compression.
11. TF-IDF and Vector Space Model.
12. Binary Independence Model.
13. BM25.
14. Query Likelihood and smoothing.
15. Latent Semantic Indexing.
16. Dense retrieval.
17. Hybrid retrieval methods.
18. Rocchio relevance feedback.
19. Document clustering.
20. Learning to Rank.
21. Evaluation metrics.
22. Hyperparameter tuning.
23. Experimental methodology.
24. Actual experimental results.
25. Error analysis.
26. Limitations.
27. Syllabus coverage.
28. Presentation and viva preparation.

For every significant algorithm, explain:

- What it is.
- Why we implemented it.
- How it works.
- A small worked example.
- Relevant formulas.
- What determines the relevance score, where applicable.
- Hyperparameters.
- How hyperparameters were selected.
- Actual experimental findings.
- Advantages and limitations.
- Relevant implementation files.

Write the handbook assuming the reader has limited prior knowledge of Information Retrieval.

Use simple, concise explanations without sacrificing correctness.

The handbook should allow a project member to study the implementation and confidently explain it during a viva.

Include a section containing common professor questions and concise answers.

Examples:

- Why is BM25 better than TF-IDF in some cases?
- How did we choose k1 and b?
- Why do we need an inverted index?
- What is the difference between TAAT and DAAT?
- How does index compression work?
- Why do language models require smoothing?
- What is the difference between LSI and Dense retrieval?
- Why do we normalize hybrid scores?
- How does Learning to Rank work?
- Why do we separate training, development and test data?
- What does nDCG@10 measure?
- Why do some models perform worse than others?
- What are the limitations of our system?

Ensure the handbook remains synchronized with the actual code, configurations and experimental artifacts.

If the handbook has a build or rendering process, verify that it still works after the updates.

Do not leave references to outdated model counts, old application structures or superseded hyperparameters.

## 23. Documentation updates

In addition to the handbook, update:

- README.
- Architecture documentation.
- Dataset documentation.
- Evaluation documentation.
- Experimental results documentation.
- Setup and execution instructions.
- Presentation guide.
- Relevant configuration documentation.

Create or update a syllabus coverage matrix containing:

- Course topic.
- Implementation status.
- Relevant source file.
- Relevant experiment.
- Relevant application section.
- Justification for omissions.

Keep documentation concise and useful.

Avoid creating unnecessary duplicate documentation.

Do not claim that a topic is practically implemented if it is only explained in documentation.

## 24. Software engineering requirements

Keep the codebase modular, readable and maintainable.

Reuse:

- Existing retrieval interfaces.
- Existing TF-IDF matrices.
- Existing MiniLM document embeddings.
- Existing corpus loading functionality.
- Existing evaluation pipeline.
- Existing application components.
- Existing experiment artifact formats.

Prefer simple implementations that students can understand.

Avoid:

- Unnecessary microservices.
- Additional databases.
- Complicated infrastructure.
- Large-scale neural network training.
- Excessive abstraction.
- Duplicate implementations.
- Unnecessary dependencies.
- Hardcoded experimental results.
- Huge source files.
- Unrelated architectural changes.

Use established libraries for SVD, clustering and Logistic Regression.

Implement fundamental IR algorithms ourselves where practical, especially:

- Edit distances.
- Boolean posting operations.
- Inverted indexing.
- TAAT and DAAT.
- Gap encoding.
- Variable-Byte encoding.
- Gamma encoding.
- Query Likelihood scoring.
- Fusion formulas.
- Rocchio relevance feedback.

Maintain CPU compatibility.

Use caching, sparse representations and efficient data structures.

Do not unnecessarily recompute expensive document representations or run expensive experiments when application pages are opened.

## 25. Testing and validation

Preserve all existing tests.

Add meaningful tests for new functionality.

Test:

- Preprocessing consistency.
- Edit distances.
- Spelling correction.
- Inverted index correctness.
- Boolean parsing and execution.
- Index serialization.
- Compression round trips.
- TAAT and DAAT equivalence.
- BM25 score correctness.
- BIM scoring.
- Query Likelihood smoothing.
- LSI transformations.
- Hybrid fusion.
- Rocchio relevance feedback.
- Learning to Rank feature generation.
- Dataset separation.
- Evaluation metrics.
- Application integration.

Use small hand-calculated test cases for important algorithms.

Handle empty queries, missing terms, empty documents, invalid inputs and missing cached artifacts appropriately.

Run the actual test suite.

Do not delete or weaken existing tests merely to make them pass.

Verify the application and Presentation tab work correctly with actual generated artifacts.

## 26. Implementation order

Proceed incrementally in the following order.

### Phase 1: Foundation

- Repository audit.
- Separate Git branch creation.
- Original baseline preservation.
- Text preprocessing ablation.
- Zipf's and Heaps' laws.
- Spelling correction.
- Inverted index.
- Boolean retrieval.
- TAAT and DAAT.
- Index compression.

### Phase 2: Retrieval models

- BIM.
- BM25 parameter tuning.
- Query Likelihood with smoothing.
- LSI.
- Weighted RRF.
- Hybrid retuning.

### Phase 3: Additional learning functionality

- Rocchio relevance feedback.
- K-means clustering.
- Logistic Regression Learning to Rank.

### Phase 4: Experiments and validation

- Complete development experiments.
- Select and freeze configurations.
- Conduct follow-up test evaluations.
- Statistical significance.
- Efficiency analysis.
- Error analysis.
- Automated tests.

### Phase 5: Application and documentation

- Integrate completed features into the application.
- Improve existing website design.
- Add meaningful visualizations.
- Add search result explainability.
- Create the Presentation tab.
- Update `doc/handbook`.
- Update README and other relevant documentation.
- Finalize syllabus coverage matrix.
- Verify the complete application.

Maintain a concise progress document or checklist throughout implementation.

Use small smoke tests before launching full-corpus experiments.

Do not attempt unnecessary expensive experiments.

If a feature introduces significantly more complexity than anticipated, prefer simplifying its implementation or documenting its limitations rather than expanding the scope.

## 27. Final acceptance criteria

The enhanced project should satisfy the following requirements:

- Existing project functionality remains intact.
- All additional changes are contained in the separate enhancement branch.
- The project remains simple enough for students to understand.
- Important course concepts are actually implemented.
- The inverted index supports meaningful retrieval functionality.
- TAAT and DAAT are correct and experimentally compared.
- Compression is applied to actual index data.
- New ranking methods are properly evaluated.
- Hyperparameters are justified through development experiments.
- Learning to Rank uses correct dataset separation.
- The application displays actual experimental results.
- Search results have understandable score explanations.
- The website uses a clean, natural academic design.
- User-facing prose is simple and free from unnecessary em dashes.
- The Presentation tab explains the entire project coherently.
- The handbook is fully updated and suitable for viva preparation.
- Existing and new tests pass, or any failures are explicitly documented.
- Omitted syllabus topics and project limitations are clearly explained.
- No fabricated metrics or placeholder implementations are presented as completed work.

## 28. Final report

After completing the work, provide a concise but comprehensive summary containing:

- Git branch name.
- Original baseline commit.
- Features implemented.
- Files created and modified.
- Syllabus topics covered.
- Topics intentionally omitted.
- Hyperparameters selected.
- Experiments completed.
- Original versus enhanced retrieval results.
- Index compression results.
- Query processing benchmark results.
- Tests executed and their results.
- Website improvements.
- Presentation tab contents.
- Handbook updates.
- Remaining limitations.
- Any incomplete experiments or blockers.
- Exact commands to reproduce experiments.
- Exact commands to launch the application.
- Recommended sequence for presenting the project.

Do not merge or push the branch without my permission.

## 29. Final instructions

Begin by inspecting the repository and establishing the current state.

Create the separate enhancement branch before modifying project files.

Then proceed with actual implementation, testing, experimentation, application integration and documentation.

Do not stop after providing a theoretical plan.

Make reasonable implementation decisions independently within the explicitly defined scope.

Request clarification only when a decision risks existing work, requires additional permissions, involves external costs or substantially changes the project scope.

The primary objective is to create an academically sound, understandable and well-presented Information Retrieval course project.

Simplicity, correctness, meaningful experiments and explainability are more important than the number of features.

Do not introduce additional complexity beyond the requirements specified above.