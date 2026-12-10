# Searching ICD-10 Codes with Clinical Note Queries

CS 410 Final Project, Fall 2026  
Krutang Thaker (krutang2, coordinator) and Sahil Aggarwal (sahil6)

The goal of this project was to build a search engine for ICD-10-CM codes that works with the way a clinical note is actually written. A user can type something like `pt had a heart attack 2 days ago`, and the program returns a ranked list of diagnosis codes instead of expecting the note to match the official ICD-10 wording exactly.

Each of the 74,719 billable FY2026 ICD-10-CM codes is treated as one document containing the code and its description. We compare the retrieval methods using 120 note-style queries that include abbreviations, lay terms, paraphrases and similar codes that are easy to mix up.

Tutorial video: https://mediaspace.illinois.edu/media/t/1_lo8urbgd

## Setup

We built and tested the project with Python 3.12 and Java 21. Java is needed because Pyserini runs Lucene underneath the Python code.

```bash
conda create -n cs410proj -c conda-forge python=3.12 openjdk=21
conda activate cs410proj
pip install -r requirements.txt
pip install -r requirements-dense.txt #only for sapbert/hybrid
export JAVA_HOME=$CONDA_PREFIX/lib/jvm #every new terminal
```

The ICD-10 code file and the two CDC XML files are already in `data/`. The XML files are the tabular list and alphabetic index used for the enriched documents. SapBERT is about 420 MB and downloads from Hugging Face the first time the dense method is built.

If you do not want to install or run SapBERT, skip `requirements-dense.txt` and use `--no-dense` with `run_all.py`.

## How to use it

Run the commands from the root of the repository. First build the indexes:

```bash
python src/build_index.py #lucene index, about 5 seconds
python src/dense.py --build #sapbert embeddings, optional
python src/enrich.py --build #enriched documents and lucene indexes
```

The dense embeddings took about 1-2 minutes on the M2 GPU and about 5 minutes on CPU.

To search one note:

```bash
python src/demo.py --query "COPD exac, increased sputum" --k 5
```

The demo prints the best codes from each retrieval method next to each other. It can also run interactively:

```bash
python src/demo.py #empty line, exit or quit stops it
```

## Reproducing the project results

These commands tune the methods on the development set, run the development and test experiments, and rebuild the tables in `results/`:

```bash
python src/tune.py #tunes bm25, ql and rm3 on dev only
python src/run_all.py --split test
python src/run_all.py --split dev
python src/significance.py #t-test and wilcoxon table
python src/significance.py --feedback #simulated feedback table
python src/before_after.py --split test
python src/before_after.py --split dev
python src/error_analysis.py select
python src/error_analysis.py table --labels results/error_analysis.tsv
```

If SapBERT was skipped, add `--no-dense` to both `run_all.py` commands. The main result table is `results/results_test.md`. `error_analysis.py select` writes a template, while the labels we checked by hand are in `results/error_analysis.tsv`.

Run the tests with:

```bash
python -m pytest -q tests/
```

The small output files are committed in `results/`. After rerunning the same setup, `git status results/` should normally only show changes to `run_info_dev.json` and `run_info_test.json`, since those files also store timing information.

We first built and ran the project on an M2 MacBook, where SapBERT uses the built-in GPU. We also rebuilt the embeddings on CPU and ran all 17 methods again. The metric values matched to four decimal places. As a final check, we made a new conda environment using only the files in this repository and reran the build, experiments and tests.

## How it is implemented

The basic flow is: load the ICD-10 files, build the search indexes, run each note through the retrieval methods, and then evaluate where the correct code appears in each ranking.

- `src/build_index.py` turns every ICD-10 code into a small JSON document and builds the main Lucene index.
- `src/lexical.py` runs BM25, query likelihood with Dirichlet smoothing, and RM3 through Pyserini.
- `src/tfidf.py` calculates TF-IDF and cosine similarity from the Lucene document vectors. Pyserini does not provide the TF-IDF version we needed directly.
- `src/expansion.py` replaces abbreviations and common clinical wording using `queries/abbreviations.tsv`. For example, `COPD exac` can add `chronic obstructive pulmonary disease exacerbation` to the query.
- `src/dense.py` encodes the descriptions with SapBERT and ranks them by cosine similarity.
- `src/fusion.py` combines BM25 and SapBERT with reciprocal rank fusion, which is the hybrid method.
- `src/feedback.py` simulates a user accepting or rejecting the first ten results and uses Rocchio to search again.
- `src/enrich.py` uses the CDC tabular list and alphabetic index to add related wording to each code. `src/before_after.py` compares the methods before and after that extra text is added.
- `src/tune.py` searches for parameters using only the 40 development queries. `src/run_all.py` runs the chosen settings on the 80 test queries.
- `src/evaluation.py` calculates P@5, MAP, nDCG@10, MRR, Recall@20 and top-1 accuracy. `src/significance.py` runs the paired t-test and Wilcoxon test against the baseline.
- `src/error_analysis.py` selects failed queries and builds the table showing which methods fix each error type.
- `src/demo.py` loads the methods and prints their results side by side for one note.

The queries and relevance labels are in `queries/`. A grade of `2` means the exact code, and a grade of `1` means an acceptable close code.

## Who did what

- Krutang coordinated the project submissions and worked with the final codebase, including the test queries and labels, data preparation, retrieval methods, tuning, and enrichment.
- Sahil worked on the early Pyserini indexing and ranking setup, error analysis and debugging, documentation, and prepared the presentation, tutorial video and demo walkthrough.

## AI use

Our team used AI assistants while working on the project. They were used after we had chosen our methods and initial evals and runs. The AI assistants were used to help debug, help write and correct reproducibile code and methods (the main fix was changing from this being ran on a MAC's inbuilt GPU --> CPU build that ta's would more likely do, to make sure our numbers match across devices). Additionally, they helped create extensive unit tests when directed. 