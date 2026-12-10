import argparse
import csv
import os

import common
from evaluation import dedupe, first_rank
from expansion import find_matches, load_abbreviations
from significance import load_method_runs, order_methods

LABELS = ["abbrev_lay", "near_neighbor", "missing_detail", "bad_label"]
LABEL_NAMES = {
    "abbrev_lay": "Abbreviation or lay term",
    "near_neighbor": "Near-neighbor confusion",
    "missing_detail": "Missing detail",
    "bad_label": "Bad label",
}
LEGEND = "Cell = queries where the method ranks an exact code first (in parentheses: an exact code in the top 5)."

TEMPLATE_FILE = os.path.join(common.RESULTS_DIR, "error_analysis_template.tsv")
FIX_MD_FILE = os.path.join(common.RESULTS_DIR, "error_fix_table.md")
FIX_TSV_FILE = os.path.join(common.RESULTS_DIR, "error_fix_table.tsv")


def ranked_docids(hits):
    docids = []
    for h in hits or []:
        if(isinstance(h, (tuple, list))): #run entries are (docid, score) but plain docids work too
            docids.append(h[0])
        else:
            docids.append(h)
    return dedupe(docids)


def exact_codes(rels):
    return sorted(d for d, g in rels.items() if g >= 2)


def failed_queries(base_run, qrels, qids):
    failed = []
    for i in range(len(qids)):
        qid = qids[i]
        rels = qrels.get(qid, {})
        if(len(exact_codes(rels)) == 0): #nothing to get right
            continue
        ranked = ranked_docids(base_run.get(qid, []))
        if(len(ranked) == 0 or rels.get(ranked[0], 0) < 2): #no hits counts as failed too
            failed.append(qid)
    return failed


def pick_queries(failed, queries_by_qid, n=20):
    if(len(failed) <= n):
        return sorted(failed)

    bT = {}
    for t in common.QUERY_TYPES:
        bT[t] = []
    for qid in sorted(failed):
        qT = queries_by_qid.get(qid, {}).get("type")
        if(qT in bT):
            bT[qT].append(qid)
    for qid in sorted(failed): #odd types go at the end so nothing gets lost
        qT = queries_by_qid.get(qid, {}).get("type")
        if(qT not in bT):
            bT.setdefault(qT, []).append(qid)

    picked = []
    while(len(picked) < n): #round robin over the types
        tO = False
        for qT in bT:
            if(len(picked) >= n):
                break
            if(len(bT[qT]) > 0):
                picked.append(bT[qT].pop(0))
                tO = True
        if(tO == False):
            break
    #print("debug 9", len(picked), picked[:5])
    return sorted(picked)


def suggest_label(query_row, rels, base_hits, abbrevs):
    ranked = ranked_docids(base_hits)
    exact = exact_codes(rels)
    if(len(ranked) > 0 and rels.get(ranked[0], 0) < 2):
        eC = set(common.code_category(c) for c in exact)
        if(common.code_category(ranked[0]) in eC):
            return "near_neighbor"
    if(query_row.get("type") in ("abbrev", "lay")):
        return "abbrev_lay"
    if(find_matches(query_row.get("query", ""), abbrevs)):
        return "abbrev_lay"
    return "missing_detail" #never guess bad_label, a human has to call that


def template_columns(methods):
    cols = ["qid", "type", "query", "gold", "acceptable", "baseline", "baseline_rank", "baseline_top1",
            "baseline_top1_desc", "suggested_label", "label", "note"]
    rC = []
    for m in methods:
        rC.append("rank_"+m)
    return cols + rC


def select_rows(runs, baseline, queries, qrels, abbrevs, codes, n=20):
    base_run = runs[baseline]
    queries_by_qid = {q["qid"]: q for q in queries}
    qL = []
    for i in range(len(queries)):
        qL.append(queries[i]["qid"])
    failed = failed_queries(base_run, qrels, qL)
    picked = pick_queries(failed, queries_by_qid, n)
    methods = order_methods(list(runs))

    rows = []
    for qid in picked:
        q = queries_by_qid[qid]
        rels = qrels.get(qid, {})
        bH = base_run.get(qid, [])
        ranked = ranked_docids(bH)
        rank = first_rank(ranked, rels)
        if(len(ranked) > 0):
            top1 = ranked[0]
        else:
            top1 = "-"
        suggested = suggest_label(q, rels, bH, abbrevs)
        row = {
            "qid": qid,
            "type": q.get("type", ""),
            "query": q.get("query", ""),
            "gold": ",".join(exact_codes(rels)),
            "acceptable": ",".join(sorted(d for d, g in rels.items() if g == 1)),
            "baseline": baseline,
            "baseline_rank": rank if rank != None else "-",
            "baseline_top1": top1,
            "baseline_top1_desc": codes.get(top1, "") if len(ranked) > 0 else "",
            "suggested_label": suggested,
            "label": suggested, #prefilled, gets checked by hand later
            "note": "",
        }
        for m in methods:
            r = first_rank(ranked_docids(runs[m].get(qid, [])), rels)
            if(r != None):
                row["rank_"+m] = r
            else:
                row["rank_"+m] = "-"
        rows.append(row)
    return rows


def fix_table(label_rows, runs, qrels, methods):
    groups = []
    for label in LABELS:
        lQ = []
        for r in label_rows:
            if(r["label"] == label):
                lQ.append(r["qid"])
        groups.append((label, lQ))
    groups.append(("all", [r["qid"] for r in label_rows]))

    table = []
    for label, qids in groups:
        row = {"label": label, "n": len(qids)}
        for m in methods:
            at1 = 0
            at5 = 0
            for qid in qids: #count right at 1 and in the top 5
                rank = first_rank(ranked_docids(runs.get(m, {}).get(qid, [])), qrels.get(qid, {}))
                if(rank != None and rank == 1):
                    at1+=1
                if(rank != None and rank <= 5):
                    at5 += 1
            row[m+"@1"] = at1
            row[m+"@5"] = at5
        table.append(row)
    return table


def fix_table_markdown(rows, methods, baseline, n):
    lines = [f"## Which method fixes which error type ({n} failed test queries of {baseline})", ""]
    lines.append("| Error type | n | " + " | ".join(methods) + " |")
    lines.append("|---|---|" + "---|"*len(methods))
    for row in rows:
        if(row["label"] == "all"):
            dN = "All"
        else:
            dN = row["label"]
        name = LABEL_NAMES.get(row["label"], dN)
        cells = []
        for m in methods:
            cells.append(f"{row[m + '@1']} ({row[m + '@5']})")
        lines.append(f"| {name} | {row['n']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(LEGEND)
    return "\n".join(lines)+"\n"


def read_labels(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE) #queries can have quotes so no csv quoting
        if(reader.fieldnames == None or "qid" not in reader.fieldnames or "label" not in reader.fieldnames):
            raise SystemExit(f"error: {path} needs at least the columns qid and label")
        rows = []
        for r in reader:
            qid = (r.get("qid") or "").strip()
            if(qid == ""):
                continue
            rows.append({"qid": qid, "label": (r.get("label") or "").strip()})

    bad = []
    for i in range(len(rows)):
        if(rows[i]["label"] not in LABELS):
            bad.append(rows[i]["qid"])
    if(len(bad) > 0):
        raise SystemExit(f"error: unknown label for {', '.join(bad)} (allowed: {', '.join(LABELS)})")
    return rows


def default_baseline():
    return common.load_best_params().get("best_tier1", "bm25")


def run_select(args):
    baseline = args.baseline or default_baseline()
    runs = load_method_runs(args.runs_dir)
    if(baseline not in runs):
        raise SystemExit(f"error: baseline run {baseline}.trec not found in {args.runs_dir}")
    queries = common.load_queries(args.queries, split=args.split)
    qrels = common.load_qrels(args.qrels)
    abbrevs = load_abbreviations(args.abbrev)
    codes = common.load_codes(args.codes)

    rows = select_rows(runs, baseline, queries, qrels, abbrevs, codes, n=args.n)
    columns = template_columns(order_methods(list(runs)))
    common.write_tsv(args.out, rows, columns)

    nF = len(failed_queries(runs[baseline], qrels, [q["qid"] for q in queries]))
    counts = {}
    for label in LABELS:
        counts[label] = 0
        for r in rows:
            if(r["suggested_label"] == label):
                counts[label] += 1
    print(f"{baseline} fails at rank 1 on {nF} {args.split} queries, picked {len(rows)}")
    print("suggested labels: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"wrote {args.out} (check the label column by hand, then run the table subcommand)")
    return rows


def run_table(args):
    baseline = args.baseline or default_baseline()
    label_rows = read_labels(args.labels)
    runs = load_method_runs(args.runs_dir)
    if(baseline not in runs):
        raise SystemExit(f"error: baseline run {baseline}.trec not found in {args.runs_dir}")
    qrels = common.load_qrels(args.qrels)
    methods = order_methods(list(runs))

    rows = fix_table(label_rows, runs, qrels, methods)
    columns = ["label", "n"]
    for m in methods:
        columns += [m+"@1", m+"@5"]
    common.write_tsv(args.out_tsv, rows, columns)

    md = fix_table_markdown(rows, methods, baseline, len(label_rows))
    common.make_parent(args.out_md)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(f"wrote {args.out_tsv} and {args.out_md}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="error analysis of failed queries + which method fixes which error")
    sub = parser.add_subparsers(dest="command", required=True)

    sel = sub.add_parser("select", help="pick failed queries and pre-label them")
    sel.add_argument("--runs-dir", default=os.path.join(common.RUNS_DIR, "test"))
    sel.add_argument("--baseline", default=None, help="defaults to best_tier1 from best_params.json, else bm25")
    sel.add_argument("--queries", default=common.QUERIES_FILE)
    sel.add_argument("--qrels", default=common.QRELS_FILE)
    sel.add_argument("--split", default="test", choices=["dev", "test", "all"])
    sel.add_argument("--n", type=int, default=20)
    sel.add_argument("--abbrev", default=common.ABBREV_FILE)
    sel.add_argument("--codes", default=common.CODES_FILE)
    sel.add_argument("--out", default=TEMPLATE_FILE)

    tab = sub.add_parser("table", help="count which method fixes which error type")
    tab.add_argument("--labels", required=True, help="filled-in template TSV (needs qid and label)")
    tab.add_argument("--runs-dir", default=os.path.join(common.RUNS_DIR, "test"))
    tab.add_argument("--qrels", default=common.QRELS_FILE)
    tab.add_argument("--baseline", default=None, help="defaults to best_tier1 from best_params.json, else bm25")
    tab.add_argument("--out-md", default=FIX_MD_FILE)
    tab.add_argument("--out-tsv", default=FIX_TSV_FILE)

    args = parser.parse_args(argv)
    if(args.command == "select"):
        return run_select(args)
    return run_table(args)


if __name__ == "__main__":
    main()
