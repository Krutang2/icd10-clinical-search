import argparse
import math
import os

from scipy import stats

import common
from evaluation import METRICS, evaluate_run, split_qids

METHOD_ORDER = ["tfidf", "bm25_default", "bm25", "ql_default", "ql", "bm25_rm3", "ql_rm3", "bm25_expand",
                "ql_expand", "dense", "hybrid", "bm25_residual", "bm25_rocchio_fb_residual", "bm25_rocchio_fb",
                "tfidf_enriched", "bm25_enriched", "ql_enriched", "bm25_enriched_expand", "ql_enriched_expand",
                "hybrid_enriched"]

LEGEND = ("* paired t-test p < 0.05; † Wilcoxon signed-rank p < 0.05 (two-sided, each method vs the baseline "
          "on the same queries). P@5, MAP, MRR, R@20 and Acc@1 count only the exact code (grade 2) as relevant; "
          "nDCG@10 uses the graded labels (2 exact, 1 acceptable); CatAcc@1 = top code has the right "
          "3-character category.")


def order_methods(names):
    known = []
    for m in METHOD_ORDER:
        if(m in names):
            known.append(m)
    rest = sorted(n for n in set(names) if n not in METHOD_ORDER) #unknown ones go after
    return known+rest


def clean_p(p):
    p = float(p)
    if(math.isnan(p)):
        return 1.0
    return p


def paired_tests(base_values, other_values): #paired t-test from lesson 3.6
    if(len(base_values) != len(other_values)):
        raise ValueError("paired tests need the same number of values")
    diffs = []
    for i in range(len(base_values)):
        diffs.append(other_values[i]-base_values[i])
    aZ = True
    for d in diffs:
        if(d != 0):
            aZ = False
            break
    if(aZ == True):
        return 1.0, 1.0 #scipy gives nan when every diff is 0
    t_p = clean_p(stats.ttest_rel(other_values, base_values).pvalue)
    try:
        w_p = clean_p(stats.wilcoxon(other_values, base_values).pvalue)
    except ValueError:
        w_p = 1.0
    return t_p, w_p


def marker(t_p, w_p, alpha=0.05):
    m = ""
    if(t_p < alpha):
        m += "*"
    if(w_p < alpha):
        m+="†"
    return m


def load_method_runs(runs_dir):
    runs = {}
    for name in sorted(os.listdir(runs_dir)):
        path = os.path.join(runs_dir, name)
        if(name.endswith(".trec") and os.path.isfile(path)): #skips the feedback/ and residual/ folders
            runs[name[:-len(".trec")]] = common.read_run(path)
    return runs


def compare_methods(per_query_by_method, baseline, metrics=METRICS):
    if(baseline not in per_query_by_method):
        raise ValueError(f"baseline {baseline} has no per-query results")
    base_pq = per_query_by_method[baseline]
    qids = list(base_pq)
    rows = []
    for method in order_methods(list(per_query_by_method)):
        if(method == baseline):
            continue
        pq = per_query_by_method[method]
        for metric in metrics:
            base_vals = []
            other_vals = []
            for q in qids:
                base_vals.append(base_pq[q][metric])
                other_vals.append(pq.get(q, {}).get(metric, 0.0)) #missing query counts as 0
            t_p, w_p = paired_tests(base_vals, other_vals)
            n = len(qids)
            base_mean = sum(base_vals)/n if n else 0.0
            method_mean = sum(other_vals)/n if n else 0.0
            rows.append({
                "method": method,
                "metric": metric,
                "baseline": baseline,
                "base_mean": base_mean,
                "method_mean": method_mean,
                "diff": method_mean-base_mean,
                "t_p": t_p,
                "wilcoxon_p": w_p,
                "n": n,
                "marker": marker(t_p, w_p),
            })
    return rows


def results_markdown(means_by_method, sig_rows, baseline, n, title, metrics=METRICS):
    marks = {}
    for r in sig_rows:
        marks[(r["method"], r["metric"])] = r["marker"]
    lines = [f"## {title} (n = {n} queries, baseline: {baseline})", ""]
    lines.append("| Method | "+" | ".join(metrics)+" |")
    lines.append("|"+"---|"*(len(metrics)+1))
    for method in order_methods(list(means_by_method)):
        if(method == baseline):
            label = f"{method} (baseline)"
        else:
            label = method
        cells = []
        for metric in metrics:
            mean = means_by_method[method][metric]
            if(method == baseline):
                mk=""
            else:
                mk = marks.get((method, metric), "")
            cells.append(f"{mean:.4f}{mk}")
        lines.append(f"| {label} | "+" | ".join(cells)+" |")
    lines.append("")
    lines.append(LEGEND)
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="significance tests vs the best tier 1 method + results table")
    parser.add_argument("--runs-dir", default=os.path.join(common.RUNS_DIR, "test"), help="folder with one <method>.trec per method")
    parser.add_argument("--qrels", default=common.QRELS_FILE)
    parser.add_argument("--queries", default=common.QUERIES_FILE)
    parser.add_argument("--split", default="test", choices=["test", "dev", "all"])
    parser.add_argument("--baseline", default=None, help="defaults to best_tier1 from best_params.json")
    parser.add_argument("--out-tsv", default=None)
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--feedback", action="store_true", help="simulated feedback table (residual runs)")
    args = parser.parse_args(argv)

    if(args.feedback == True): #same as typing all the residual paths out
        args.runs_dir = os.path.join(common.RUNS_DIR, "test", "residual")
        args.qrels = os.path.join(args.runs_dir, "qrels_residual.txt")
        args.split = "test"
        args.baseline = "bm25_residual"
        args.out_tsv = os.path.join(common.RESULTS_DIR, "significance_feedback_test.tsv")
        args.out_md = os.path.join(common.RESULTS_DIR, "results_feedback_test.md")
        args.title = "Simulated accept/reject feedback (Rocchio), residual collection"

    baseline = args.baseline or common.load_best_params().get("best_tier1", "bm25")
    out_tsv = args.out_tsv or os.path.join(common.RESULTS_DIR, f"significance_{args.split}.tsv")
    out_md = args.out_md or os.path.join(common.RESULTS_DIR, f"results_{args.split}.md")
    title = args.title or f"Results on the {args.split} split"

    runs = load_method_runs(args.runs_dir)
    if(baseline not in runs):
        raise SystemExit(f"error: baseline run {baseline}.trec not found in {args.runs_dir}")
    qrels = common.load_qrels(args.qrels)
    qids = split_qids(args.queries, args.split)

    per_query_by_method = {}
    means_by_method = {}
    for method in order_methods(list(runs)):
        per_query, means = evaluate_run(runs[method], qrels, qids)
        per_query_by_method[method] = per_query
        means_by_method[method] = means

    sig_rows = compare_methods(per_query_by_method, baseline)
    n = len(per_query_by_method[baseline])
    columns = ["method", "metric", "baseline", "base_mean", "method_mean", "diff", "t_p", "wilcoxon_p", "n", "marker"]
    common.write_tsv(out_tsv, sig_rows, columns)

    md = results_markdown(means_by_method, sig_rows, baseline, n, title)
    common.make_parent(out_md)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"wrote {out_tsv} and {out_md}")
    return sig_rows


if __name__ == "__main__":
    main()
