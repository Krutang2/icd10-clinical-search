import argparse
import itertools
import json
import os

import common
import evaluation
import expansion
import lexical
import tfidf

GRIDS = {
    "bm25": {"k1": [0.3, 0.6, 0.9, 1.2, 1.5, 2.0], "b": [0.0, 0.2, 0.4, 0.6, 0.75, 0.9, 1.0]},
    "ql": {"mu": [5, 10, 25, 50, 100, 200, 500, 1000, 2000]},
    "rm3": {"fb_docs": [3, 5, 10], "fb_terms": [5, 10, 20], "original_query_weight": [0.3, 0.5, 0.7]},
}

DEV_METHODS = ["tfidf", "bm25_default", "bm25", "ql_default", "ql", "bm25_rm3", "ql_rm3"]
RM3_KEYS = ["fb_docs", "fb_terms", "original_query_weight"]

ENRICHED_METHODS = ["tfidf_enriched", "bm25_enriched", "ql_enriched", "bm25_enriched_expand", "ql_enriched_expand"] #hybrid_enriched reuses bm25_enriched, nothing to tune
ENRICHED_COLS = ["method", "variant", "k1", "b", "mu"]


def grid(param_lists):
    keys = list(param_lists)
    vL = []
    for k in keys:
        vL.append(param_lists[k])
    cL = []
    for combo in itertools.product(*vL): #every combo of the grid
        cL.append(dict(zip(keys, combo)))
    return cL


def pick_best(rows, metric="nDCG@10"):
    best = None
    for row in rows:
        if(best == None or (row[metric], row["MRR"]) > (best[metric], best["MRR"])): #ties -> mrr -> first in grid
            best = row
    return best


def score_run(run, qrels, qids):
    _, means = evaluation.evaluate_run(run, qrels, qids)
    return means


def run_grid(searcher, method, base_params, combos, queries, qrels, qids, k):
    rows = []
    for i in range(len(combos)):
        params = dict(base_params)
        params.update(combos[i])
        lexical.configure(searcher, method, params)
        run = lexical.search_all(searcher, queries, k)
        row = dict(combos[i])
        row.update(score_run(run, qrels, qids))
        rows.append(row)
        #print("debug 4", method, combos[i], row["nDCG@10"])
    return rows


def short_scores(means):
    return {"nDCG@10": float(means["nDCG@10"]), "MRR": float(means["MRR"])}


def tune(index_dir, queries, qrels, grids=GRIDS, k=1000):
    bad = []
    for q in queries:
        if(q.get("split") != "dev"): #only tune on dev, never test
            bad.append(q["qid"])
    if(len(bad) > 0):
        raise ValueError(f"tuning is dev only, got non-dev queries: {bad[:5]}")
    qids = [q["qid"] for q in queries]
    dev_scores={}

    model = tfidf.build_tfidf(index_dir)
    dev_scores["tfidf"] = score_run(tfidf.tfidf_search_all(model, queries, k), qrels, qids) #nothing to tune for tfidf

    searcher = lexical.open_searcher(index_dir)

    lexical.configure(searcher, "bm25", lexical.DEFAULTS["bm25"])
    dev_scores["bm25_default"] = score_run(lexical.search_all(searcher, queries, k), qrels, qids)
    bm25_rows = run_grid(searcher, "bm25", {}, grid(grids["bm25"]), queries, qrels, qids, k) #bm25 from week 2
    bR = pick_best(bm25_rows)
    bm25_params = {"k1": float(bR["k1"]), "b": float(bR["b"])}
    dev_scores["bm25"] = bR

    lexical.configure(searcher, "ql", lexical.DEFAULTS["ql"])
    dev_scores["ql_default"] = score_run(lexical.search_all(searcher, queries, k), qrels, qids)
    ql_rows = run_grid(searcher, "ql", {}, grid(grids["ql"]), queries, qrels, qids, k) #dirichlet mu from week 3
    qR = pick_best(ql_rows)
    ql_params = {"mu": float(qR["mu"])}
    dev_scores["ql"] = qR

    rm3_combos = grid(grids["rm3"])
    bm25_rm3_rows = run_grid(searcher, "bm25_rm3", bm25_params, rm3_combos, queries, qrels, qids, k) #rm3 on top of the tuned bm25/ql
    best_bm25_rm3 = pick_best(bm25_rm3_rows)
    dev_scores["bm25_rm3"] = best_bm25_rm3
    ql_rm3_rows = run_grid(searcher, "ql_rm3", ql_params, rm3_combos, queries, qrels, qids, k)
    best_ql_rm3 = pick_best(ql_rm3_rows)
    dev_scores["ql_rm3"] = best_ql_rm3

    def rm3_params(row):
        return {"fb_docs": int(row["fb_docs"]), "fb_terms": int(row["fb_terms"]),
                "original_query_weight": float(row["original_query_weight"])}

    bm25_rm3_params = dict(bm25_params)
    bm25_rm3_params.update(rm3_params(best_bm25_rm3))
    ql_rm3_params = dict(ql_params)
    ql_rm3_params.update(rm3_params(best_ql_rm3))

    best_tier1=None
    tL = ["bm25", "ql", "tfidf"]
    for i in range(len(tL)): #ties -> mrr -> this order
        s = dev_scores[tL[i]]
        if(best_tier1 == None or (s["nDCG@10"], s["MRR"]) > (dev_scores[best_tier1]["nDCG@10"],
                                                           dev_scores[best_tier1]["MRR"])):
            best_tier1 = tL[i]

    dS = {}
    for m in DEV_METHODS:
        dS[m] = short_scores(dev_scores[m])

    best = {
        "tuned_on": "dev",
        "n_queries": len(queries),
        "objective": "nDCG@10",
        "bm25": bm25_params,
        "ql": ql_params,
        "bm25_rm3": bm25_rm3_params,
        "ql_rm3": ql_rm3_params,
        "dev_scores": dS,
        "best_tier1": best_tier1,
    }
    tables = {"bm25": bm25_rows, "ql": ql_rows, "bm25_rm3": bm25_rm3_rows, "ql_rm3": ql_rm3_rows}
    return best, tables


def enriched_dirs(index_dir):
    import enrich
    base = index_dir.rstrip("/\\")
    return {v: base+"_enriched_"+v for v in enrich.VARIANTS} #indexes/icd10cm_2026 -> indexes/icd10cm_2026_enriched_<variant>


def available_enriched(dirs):
    aD={}
    for v, d in dirs.items():
        if(os.path.isdir(d) and len(os.listdir(d)) > 0): #only the ones actually built
            aD[v] = d
    return aD


def tune_enriched(dirs, queries, qrels, abbrevs, grids=GRIDS, k=1000):
    bad = []
    for q in queries:
        if(q.get("split") != "dev"):
            bad.append(q["qid"])
    if(len(bad) > 0):
        raise ValueError(f"tuning is dev only, got non-dev queries: {bad[:5]}")
    if(len(dirs) == 0):
        raise ValueError("no enriched index to tune on")
    qids = [q["qid"] for q in queries]
    expanded = expansion.expand_queries(queries, abbrevs)

    rows = {}
    for m in ENRICHED_METHODS:
        rows[m] = []
    for variant, index_dir in dirs.items(): #pick variant + params together by dev ndcg
        model = tfidf.build_tfidf(index_dir)
        row = {"method": "tfidf_enriched", "variant": variant}
        row.update(score_run(tfidf.tfidf_search_all(model, queries, k), qrels, qids))
        rows["tfidf_enriched"].append(row)
        model = None

        searcher = lexical.open_searcher(index_dir)
        setups = [("bm25_enriched", "bm25", queries), ("ql_enriched", "ql", queries),
                  ("bm25_enriched_expand", "bm25", expanded), ("ql_enriched_expand", "ql", expanded)]
        for name, method, qs in setups:
            gR = run_grid(searcher, method, {}, grid(grids[method]), qs, qrels, qids, k)
            for j in range(len(gR)):
                row = {"method": name, "variant": variant}
                row.update(gR[j])
                rows[name].append(row)
        searcher.close()

    params = {}
    scores = {}
    for m in ENRICHED_METHODS:
        best_row = pick_best(rows[m])
        p = {"variant": best_row["variant"]}
        if("k1" in best_row):
            p["k1"] = float(best_row["k1"])
            p["b"] = float(best_row["b"])
        if("mu" in best_row):
            p["mu"] = float(best_row["mu"])
        params[m] = p
        scores[m] = short_scores(best_row)
    all_rows=[]
    for m in ENRICHED_METHODS:
        all_rows += rows[m]
    return params, scores, all_rows


def add_enriched(best, params, scores):
    for m in ENRICHED_METHODS:
        if(m in params): #only add new keys, old ones stay the same
            best[m] = params[m]
            best["dev_scores"][m] = scores[m]
    return best


def summary_markdown(best):
    lines = ["# Tuning summary (dev split only)", ""]
    lines.append(f"Tuned on {best['n_queries']} dev queries, objective = mean {best['objective']} "
                 "(ties -> MRR -> first in grid order).")
    lines.append("")
    lines.append("## Best parameters")
    lines.append("")
    for m in ["bm25", "ql", "bm25_rm3", "ql_rm3"]:
        pL = []
        for key, val in best[m].items():
            pL.append(f"{key}={val}")
        lines.append(f"- {m}: "+", ".join(pL))
    lines.append("- bm25_default: k1=0.9, b=0.4 (pyserini default)")
    lines.append("- ql_default: mu=1000.0 (pyserini default)")
    for m in ENRICHED_METHODS:
        if(m in best):
            params = ", ".join(f"{key}={val}" for key, val in best[m].items())
            lines.append(f"- {m}: {params}")
    lines.append("")
    lines.append("## Dev scores")
    lines.append("")
    rows = []
    for m, s in best["dev_scores"].items():
        rows.append({"method": m, "nDCG@10": s["nDCG@10"], "MRR": s["MRR"]})
    lines.append(common.markdown_table(rows, ["method", "nDCG@10", "MRR"]))
    lines.append(f"best Tier 1 = {best['best_tier1']}")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="tune bm25 / ql / rm3 on the dev queries")
    parser.add_argument("--index", default=common.INDEX_DIR)
    parser.add_argument("--queries", default=common.QUERIES_FILE)
    parser.add_argument("--qrels", default=common.QRELS_FILE)
    parser.add_argument("--split", default="dev", choices=["dev"])
    parser.add_argument("--out", default=common.BEST_PARAMS_FILE)
    parser.add_argument("--results-dir", default=common.RESULTS_DIR)
    parser.add_argument("--k", type=int, default=1000)
    parser.add_argument("--abbrev", default=common.ABBREV_FILE)
    parser.add_argument("--enriched-only", action="store_true",
                        help="keep the existing best params file, only tune + add the enriched methods")
    args = parser.parse_args(argv)

    common.require_index(args.index)
    queries = common.load_queries(args.queries, split=args.split)
    qrels = common.load_qrels(args.qrels)
    dirs = available_enriched(enriched_dirs(args.index))
    metric_cols = list(evaluation.METRICS)

    if(args.enriched_only == True):
        if(os.path.exists(args.out) == False):
            raise SystemExit(f"error: no params file at {args.out}, run src/tune.py without --enriched-only first")
        if(len(dirs) == 0):
            raise SystemExit("error: no enriched index found, run python src/enrich.py --build first")
        best = common.load_best_params(args.out)
    else:
        print(f"tuning on {len(queries)} {args.split} queries")
        best, tables = tune(args.index, queries, qrels, grids=GRIDS, k=args.k)

    if(len(dirs) > 0):
        print(f"tuning the enriched methods on {len(queries)} {args.split} queries ({', '.join(dirs)})")
        params, scores, enriched_rows = tune_enriched(dirs, queries, qrels, expansion.load_abbreviations(args.abbrev),
                                                      grids=GRIDS, k=args.k)
        add_enriched(best, params, scores)
        common.write_tsv(os.path.join(args.results_dir, "tuning_enriched.tsv"), enriched_rows,
                         ENRICHED_COLS+metric_cols)
    else:
        print("enriched indexes not found, skipping the enriched methods (run python src/enrich.py --build)")

    common.make_parent(args.out)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
        f.write("\n")

    if(args.enriched_only == True):
        print(f"wrote {args.out} and {os.path.join(args.results_dir, 'tuning_enriched.tsv')}")
        return best

    common.write_tsv(os.path.join(args.results_dir, "tuning_bm25.tsv"), tables["bm25"], ["k1", "b"]+metric_cols)
    common.write_tsv(os.path.join(args.results_dir, "tuning_ql.tsv"), tables["ql"], ["mu"] + metric_cols)
    for m in ["bm25_rm3", "ql_rm3"]:
        common.write_tsv(os.path.join(args.results_dir, f"tuning_{m}.tsv"), tables[m], RM3_KEYS+metric_cols)
    summary = summary_markdown(best)
    with open(os.path.join(args.results_dir, "tuning_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)

    print(summary)
    print(f"wrote {args.out}")
    return best


if __name__ == "__main__":
    main()
