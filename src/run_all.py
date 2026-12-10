import argparse
import json
import os
import sys
import time

import common
import evaluation
import expansion
import feedback
import lexical
import significance
import tfidf
import tune

FEEDBACK_LABEL = "simulated accept/reject feedback from qrels"

ENRICHED_LEXICAL = [("bm25_enriched", "bm25", False), ("ql_enriched", "ql", False), #(name, setup, expanded?)
                    ("bm25_enriched_expand", "bm25", True), ("ql_enriched_expand", "ql", True)]
ENRICHED_METHODS = ["tfidf_enriched", "bm25_enriched", "ql_enriched", "bm25_enriched_expand", "ql_enriched_expand",
                    "hybrid_enriched"]


def timed(seconds, method, start):
    seconds[method] = round(time.time()-start, 3)


def write_method_run(run, runs_dir, split, method):
    common.write_run(run, os.path.join(runs_dir, split, method+".trec"), method)


def run_split(split, index_dir, queries_file, qrels_file, params, runs_dir, results_dir, abbrev_file,
              codes_file=common.CODES_FILE, embeddings_dir=common.EMBEDDINGS_DIR, k=1000, use_dense=True,
              enriched_dirs=None):
    queries = common.load_queries(queries_file, split=split)
    qrels = common.load_qrels(qrels_file)
    qids = []
    for i in range(len(queries)):
        qids.append(queries[i]["qid"])
    split_qrels = {}
    for qid in qids:
        if(qid in qrels): #only this split, so residual qrels dont carry the other split
            split_qrels[qid] = qrels[qid]

    runs={}
    seconds = {}
    used_params = {
        "tfidf": {},
        "bm25_default": dict(lexical.DEFAULTS["bm25"]),
        "bm25": params["bm25"],
        "ql_default": dict(lexical.DEFAULTS["ql"]),
        "ql": params["ql"],
        "bm25_rm3": params["bm25_rm3"],
        "ql_rm3": params["ql_rm3"],
        "bm25_expand": params["bm25"],
        "ql_expand": params["ql"],
    }

    start = time.time()
    model = tfidf.build_tfidf(index_dir) #tier 1
    runs["tfidf"] = tfidf.tfidf_search_all(model, queries, k)
    timed(seconds, "tfidf", start)

    searcher = lexical.open_searcher(index_dir)
    lexical_setups = [
        ("bm25_default", "bm25"),
        ("bm25", "bm25"),
        ("ql_default", "ql"),
        ("ql", "ql"),
        ("bm25_rm3", "bm25_rm3"),
        ("ql_rm3", "ql_rm3"),
    ]
    for name, method in lexical_setups: #rm3 goes on top of the tuned ones
        start = time.time()
        lexical.configure(searcher, method, used_params[name])
        runs[name] = lexical.search_all(searcher, queries, k)
        timed(seconds, name, start)

    abbrevs = expansion.load_abbreviations(abbrev_file)
    expanded = expansion.expand_queries(queries, abbrevs)
    for name, method in [("bm25_expand", "bm25"), ("ql_expand", "ql")]:
        start = time.time()
        lexical.configure(searcher, method, used_params[name])
        runs[name] = lexical.search_all(searcher, expanded, k)
        timed(seconds, name, start)

    if(use_dense == False):
        dense_status = "skipped: --no-dense"
    else:
        import dense #torch only gets imported in here
        if(dense.dense_available() == False):
            dense_status = "skipped: torch/transformers not importable"
        else:
            import fusion
            try:
                start = time.time()
                encode = dense.load_encoder()
                docids, matrix = dense.load_or_build_doc_embeddings(common.load_codes(codes_file), encode,
                                                                    *dense.cache_paths(embeddings_dir))
                runs["dense"] = dense.dense_search_all(queries, encode, docids, matrix, k)
                timed(seconds, "dense", start)
                start = time.time()
                runs["hybrid"] = fusion.rrf_runs([runs["bm25"], runs["dense"]], k=60, depth=k) #rrf
                timed(seconds, "hybrid", start)
                used_params["dense"] = {"model": dense.MODEL_NAME}
                used_params["hybrid"] = {"fuse": ["bm25", "dense"], "rrf_k": 60}
                dense_status = "ran"
            except Exception as e: #model not downloadable etc, tier 1 still finishes
                runs.pop("dense", None)
                runs.pop("hybrid", None)
                dense_status = f"skipped: {type(e).__name__}: {e}"
    print(f"dense: {dense_status}")

    if(enriched_dirs == None): #None = next to index_dir, {} = skip them
        enriched_dirs = tune.enriched_dirs(index_dir)
    enriched_status = run_enriched(runs, used_params, seconds, params, enriched_dirs, queries, expanded, k)
    print(f"enriched: {enriched_status}")

    for method, run in runs.items():
        write_method_run(run, runs_dir, split, method)

    start = time.time()
    lexical.configure(searcher, "bm25", params["bm25"]) #rocchio from week 5
    fb = feedback.DEFAULTS
    fb_run = feedback.feedback_run(searcher, searcher.index_reader, queries, runs["bm25"], split_qrels, k,
                                   n_shown=fb["n_shown"], alpha=fb["alpha"], beta=fb["beta"], gamma=fb["gamma"])
    timed(seconds, "bm25_rocchio_fb", start)
    common.write_run(fb_run, os.path.join(runs_dir, split, "feedback", "bm25_rocchio_fb.trec"),
                     "bm25_rocchio_fb_simulated")
    seen = feedback.seen_docs(runs["bm25"], fb["n_shown"])
    residual_dir = os.path.join(runs_dir, split, "residual")
    common.write_run(feedback.residual_run(runs["bm25"], seen), os.path.join(residual_dir, "bm25_residual.trec"),
                     "bm25_residual")
    common.write_run(feedback.residual_run(fb_run, seen),
                     os.path.join(residual_dir, "bm25_rocchio_fb_residual.trec"), "bm25_rocchio_fb_residual")
    res_qrels = feedback.residual_qrels(split_qrels, seen)
    common.write_qrels(res_qrels, os.path.join(residual_dir, "qrels_residual.txt"))

    write_results(split, queries, qrels, runs, results_dir)

    exp_rows=[]
    for q in queries: #what the dictionary did per query
        matched = []
        for key, _ in expansion.find_matches(q["query"], abbrevs):
            matched.append(key)
        exp_rows.append({"qid": q["qid"], "query": q["query"], "expanded": expansion.expand_query(q["query"], abbrevs),
                         "matched": "; ".join(matched)})
    common.write_tsv(os.path.join(results_dir, f"expanded_queries_{split}.tsv"), exp_rows,
                     ["qid", "query", "expanded", "matched"])

    info = {
        "split": split,
        "n_queries": len(queries),
        "params": used_params,
        "methods": list(runs),
        "dense": dense_status,
        "enriched": enriched_status,
        "seconds": seconds,
        "feedback": {
            "n_shown": fb["n_shown"],
            "alpha": fb["alpha"],
            "beta": fb["beta"],
            "gamma": fb["gamma"],
            "n_residual_queries": len(res_qrels),
            "label": FEEDBACK_LABEL,
        },
    }
    with open(os.path.join(results_dir, f"run_info_{split}.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    return runs


def run_enriched(runs, used_params, seconds, params, enriched_dirs, queries, expanded, k=1000):
    available = tune.available_enriched(enriched_dirs)
    todo = []
    skipped = []
    for m in ENRICHED_METHODS[:-1]: #hybrid_enriched handled at the end
        variant = params.get(m, {}).get("variant")
        if(variant == None):
            skipped.append(f"{m} (not tuned)")
        elif(variant not in available):
            skipped.append(f"{m} (no {variant} index)")
        else:
            todo.append(m)
    #print(todo, skipped) #debug 8
    if(len(todo) == 0):
        print("note: no enriched index / tuned params, skipping the enriched methods "
              "(run python src/enrich.py --build, then python src/tune.py --enriched-only)")
        return "skipped: " + ", ".join(skipped)
    for name in skipped:
        print(f"note: skipping {name}")

    if("tfidf_enriched" in todo):
        start = time.time()
        model = tfidf.build_tfidf(available[params["tfidf_enriched"]["variant"]])
        runs["tfidf_enriched"] = tfidf.tfidf_search_all(model, queries, k)
        timed(seconds, "tfidf_enriched", start)
        used_params["tfidf_enriched"] = params["tfidf_enriched"]

    searchers={}
    for name, method, use_expanded in ENRICHED_LEXICAL:
        if(name not in todo):
            continue
        start = time.time()
        variant = params[name]["variant"]
        if(variant not in searchers): #one searcher per variant
            searchers[variant] = lexical.open_searcher(available[variant])
        searcher = searchers[variant]
        lexical.configure(searcher, method, params[name])
        if(use_expanded == True):
            runs[name] = lexical.search_all(searcher, expanded, k)
        else:
            runs[name] = lexical.search_all(searcher, queries, k)
        timed(seconds, name, start)
        used_params[name] = params[name]

    if("bm25_enriched" in runs and "dense" in runs): #same dense run as the plain hybrid
        import fusion
        start = time.time()
        runs["hybrid_enriched"] = fusion.rrf_runs([runs["bm25_enriched"], runs["dense"]], k=60, depth=k)
        timed(seconds, "hybrid_enriched", start)
        used_params["hybrid_enriched"] = {"fuse": ["bm25_enriched", "dense"], "rrf_k": 60}
    else:
        skipped.append("hybrid_enriched (needs bm25_enriched + dense)")

    if(len(skipped) > 0):
        return "ran, skipped: " + ", ".join(skipped)
    return "ran"


def write_results(split, queries, qrels, runs, results_dir):
    os.makedirs(results_dir, exist_ok=True)
    qids = [q["qid"] for q in queries]
    qtype = {q["qid"]: q["type"] for q in queries}
    metrics = evaluation.METRICS

    table_rows = []
    per_query_rows = []
    per_query_by_method = {}
    for method in significance.order_methods(list(runs)): #markers get added in significance.py
        per_query, means = evaluation.evaluate_run(runs[method], qrels, qids)
        per_query_by_method[method] = per_query
        row = {"method": method, "n": len(per_query)}
        row.update(means)
        table_rows.append(row)
        for qid in qids:
            if(qid not in per_query):
                continue
            ranked = evaluation.dedupe([d for d, _ in runs[method].get(qid, [])])
            rank = evaluation.first_rank(ranked, qrels[qid])
            pq = {"qid": qid, "type": qtype[qid], "method": method}
            pq.update(per_query[qid])
            if(rank == None):
                pq["first_exact_rank"] = ""
            else:
                pq["first_exact_rank"] = rank
            per_query_rows.append(pq)

    cols = ["method", "n"]+metrics
    common.write_tsv(os.path.join(results_dir, f"metrics_{split}.tsv"), table_rows, cols)
    table_md = common.markdown_table(table_rows, cols)
    with open(os.path.join(results_dir, f"metrics_{split}.md"), "w", encoding="utf-8") as f:
        f.write(f"# Results on the {split} split (means, no significance markers)\n\n")
        f.write(table_md)
    common.write_tsv(os.path.join(results_dir, f"per_query_{split}.tsv"), per_query_rows,
                     ["qid", "type", "method"] + metrics + ["first_exact_rank"])

    evaluated = []
    for qid in qids: #only the ones that actually got evaluated
        found=False
        for pq in per_query_by_method.values():
            if(qid in pq):
                found = True
                break
        if(found == True):
            evaluated.append(qid)
    types = [t for t in common.QUERY_TYPES if any(qtype[q] == t for q in evaluated)]
    types += sorted(set(qtype[q] for q in evaluated) - set(common.QUERY_TYPES))
    type_qids = {t: [q for q in evaluated if qtype[q] == t] for t in types}
    lines = [f"# Results by query type ({split} split)", ""]
    for metric in ["MRR", "nDCG@10"]:
        col_names = [f"{t} (n={len(type_qids[t])})" for t in types] + ["all"]
        rows = []
        for method, per_query in per_query_by_method.items():
            row = {"method": method}
            for t, name in zip(types + [None], col_names):
                if(t == None): #None = the all column
                    group = evaluated
                else:
                    group = type_qids[t]
                vals = [per_query[q][metric] for q in group if q in per_query]
                if(len(vals) > 0):
                    row[name] = sum(vals)/len(vals)
                else:
                    row[name] = 0.0
            rows.append(row)
        lines.append(f"## {metric} by query type")
        lines.append("")
        lines.append(common.markdown_table(rows, ["method"] + col_names))
    with open(os.path.join(results_dir, f"metrics_by_type_{split}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return table_md


def main(argv=None):
    parser = argparse.ArgumentParser(description="run every method on one split with the dev-tuned params")
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--index", default=common.INDEX_DIR)
    parser.add_argument("--queries", default=common.QUERIES_FILE)
    parser.add_argument("--qrels", default=common.QRELS_FILE)
    parser.add_argument("--params", default=common.BEST_PARAMS_FILE)
    parser.add_argument("--runs-dir", default=common.RUNS_DIR)
    parser.add_argument("--results-dir", default=common.RESULTS_DIR)
    parser.add_argument("--abbrev", default=common.ABBREV_FILE)
    parser.add_argument("--codes", default=common.CODES_FILE)
    parser.add_argument("--embeddings-dir", default=common.EMBEDDINGS_DIR)
    parser.add_argument("--k", type=int, default=1000)
    parser.add_argument("--no-dense", action="store_true", help="skip sapbert dense + hybrid")
    args = parser.parse_args(argv)

    common.require_index(args.index)
    if(os.path.exists(args.params) == False):
        sys.exit(f"no params file at {args.params}, run src/tune.py first")
    params = common.load_best_params(args.params)

    runs = run_split(args.split, args.index, args.queries, args.qrels, params, args.runs_dir, args.results_dir,
                     args.abbrev, codes_file=args.codes, embeddings_dir=args.embeddings_dir, k=args.k,
                     use_dense=not args.no_dense)
    with open(os.path.join(args.results_dir, f"metrics_{args.split}.md")) as f:
        print(f.read())
    print(f"ran {len(runs)} methods on the {args.split} split")
    return runs


if __name__ == "__main__":
    main()
