import argparse
import os

import common
from evaluation import METRICS, evaluate_run, split_qids
from significance import load_method_runs, marker, paired_tests

PAIRS = [("tfidf", "tfidf_enriched"), ("bm25", "bm25_enriched"), ("ql", "ql_enriched"),
         ("bm25_expand", "bm25_enriched_expand"), ("ql_expand", "ql_enriched_expand"),
         ("hybrid", "hybrid_enriched")]

COLUMNS = ["before", "after", "metric", "before_mean", "after_mean", "change", "t_p", "wilcoxon_p", "n", "marker"]

LEGEND = ("Cell = before → after on the same queries; * paired t-test p < 0.05, † Wilcoxon signed-rank p < 0.05 "
          "(two-sided, after vs before).")


def compare_pairs(runs, qrels, qids, pairs=PAIRS, metrics=METRICS):
    rows = []
    missing = []
    for before, after in pairs:
        if(before not in runs or after not in runs):
            missing.append(f"{before} -> {after}") #pair gets left out
            continue
        before_pq, _ = evaluate_run(runs[before], qrels, qids)
        after_pq, _ = evaluate_run(runs[after], qrels, qids)
        pq_qids = []
        for q in qids:
            if(q in before_pq):
                pq_qids.append(q)
        n = len(pq_qids)
        for metric in metrics:
            b_vals = []
            a_vals = []
            for i in range(len(pq_qids)):
                b_vals.append(before_pq[pq_qids[i]][metric])
                a_vals.append(after_pq[pq_qids[i]][metric])
            t_p, w_p = paired_tests(b_vals, a_vals) #same queries both sides
            b_mean = sum(b_vals)/n if n else 0.0
            a_mean = sum(a_vals)/n if n else 0.0
            rows.append({
                "before": before,
                "after": after,
                "metric": metric,
                "before_mean": b_mean,
                "after_mean": a_mean,
                "change": a_mean-b_mean,
                "t_p": t_p,
                "wilcoxon_p": w_p,
                "n": n,
                "marker": marker(t_p, w_p),
            })
    return rows, missing


def before_after_markdown(rows, split, metrics=METRICS):
    if(len(rows) > 0):
        n = rows[0]["n"]
    else:
        n=0
    lines = [f"## Before vs after enrichment ({split} split, n = {n} queries)", ""]
    lines.append("| Method | "+" | ".join(metrics)+" |")
    lines.append("|"+"---|"*(len(metrics)+1))
    by_pair = {}
    for r in rows:
        by_pair.setdefault((r["before"], r["after"]), {})[r["metric"]] = r #dicts keep the pair order
    for (before, after), cells in by_pair.items():
        text = []
        for metric in metrics:
            r = cells[metric]
            text.append(f"{r['before_mean']:.4f} → {r['after_mean']:.4f}{r['marker']}")
        lines.append(f"| {before} → {after} | "+" | ".join(text)+" |")
    lines.append("")
    lines.append(LEGEND)
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description="before / after enrichment table with paired tests")
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--runs-dir", default=None, help="defaults to runs/<split>")
    parser.add_argument("--qrels", default=common.QRELS_FILE)
    parser.add_argument("--queries", default=common.QUERIES_FILE)
    parser.add_argument("--results-dir", default=common.RESULTS_DIR)
    args = parser.parse_args(argv)

    runs_dir = args.runs_dir or os.path.join(common.RUNS_DIR, args.split)
    runs = load_method_runs(runs_dir)
    qrels = common.load_qrels(args.qrels)
    qids = split_qids(args.queries, args.split)

    rows, missing = compare_pairs(runs, qrels, qids)
    for pair in missing:
        print(f"note: skipping {pair}, run not found in {runs_dir}")
    if(len(rows) == 0):
        raise SystemExit(f"error: no before/after pair found in {runs_dir}, run src/run_all.py first")

    out_tsv = os.path.join(args.results_dir, f"enrichment_before_after_{args.split}.tsv")
    out_md = os.path.join(args.results_dir, f"enrichment_before_after_{args.split}.md")
    common.write_tsv(out_tsv, rows, COLUMNS)
    md = before_after_markdown(rows, args.split)
    common.make_parent(out_md)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"wrote {out_tsv} and {out_md}")
    return rows


if __name__ == "__main__":
    main()
