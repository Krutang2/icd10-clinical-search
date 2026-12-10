import argparse
import math

import common

METRICS = ["P@5", "MAP", "nDCG@10", "MRR", "R@20", "Acc@1", "CatAcc@1"]


def dedupe(ranked):
    seen = set()
    out = []
    for docid in ranked: #first one wins
        if(docid in seen):
            continue
        seen.add(docid)
        out.append(docid)
    return out


def relevant_set(rels, min_grade=2):
    rS = set()
    for d, g in rels.items():
        if(g >= min_grade):
            rS.add(d)
    return rS


def precision_at_k(ranked, rels, k=5, min_grade=2):
    rel = relevant_set(rels, min_grade)
    hits=0
    tR = ranked[:k]
    for i in range(len(tR)):
        if(tR[i] in rel):
            hits = hits+1
    return hits/k #always /k even if the ranking is shorter


def average_precision(ranked, rels, min_grade=2): #map from week 3
    rel = relevant_set(rels, min_grade)
    if(len(rel) == 0):
        return 0.0
    hits = 0
    total=0.0
    for i in range(len(ranked)):
        if(ranked[i] in rel):
            hits += 1
            total += hits/(i+1)
    return total/len(rel)


def ndcg_at_k(ranked, rels, k=10):
    dcg = 0.0
    tR = ranked[:k]
    for i in range(len(tR)):
        g = rels.get(tR[i], 0)
        if(g > 0):
            dcg += g/math.log2(i+2) #linear gain, log2(rank+1) like trec_eval
    gL = []
    for g in rels.values():
        if(g > 0):
            gL.append(g)
    ideal = sorted(gL, reverse=True)[:k]
    idcg=0.0
    for i in range(len(ideal)):
        idcg += ideal[i]/math.log2(i+2)
    #print("debug 14", dcg, idcg)
    if(idcg == 0):
        return 0.0
    return dcg/idcg


def first_rank(ranked, rels, min_grade=2):
    for i in range(len(ranked)):
        if(rels.get(ranked[i], 0) >= min_grade):
            return i+1 #1 based, None if never there
    return None


def reciprocal_rank(ranked, rels, min_grade=2):
    r = first_rank(ranked, rels, min_grade)
    if(r == None):
        return 0.0
    return 1.0/r


def recall_at_k(ranked, rels, k=20, min_grade=2):
    rel = relevant_set(rels, min_grade)
    if(len(rel) == 0):
        return 0.0
    hits = 0
    for d in ranked[:k]:
        if(d in rel):
            hits=hits+1
    return hits/len(rel)


def exact_acc_at_1(ranked, rels):
    if(len(ranked) > 0 and rels.get(ranked[0], 0) >= 2):
        return 1.0
    return 0.0


def category_acc_at_1(ranked, rels):
    if(len(ranked) == 0):
        return 0.0
    cats = set()
    for c in relevant_set(rels, 2): #right 3 char category counts even if exact code is wrong
        cats.add(common.code_category(c))
    if(common.code_category(ranked[0]) in cats):
        return 1.0
    return 0.0


def evaluate_query(ranked, rels):
    ranked = dedupe(ranked)
    return {
        "P@5": precision_at_k(ranked, rels, 5),
        "MAP": average_precision(ranked, rels),
        "nDCG@10": ndcg_at_k(ranked, rels, 10),
        "MRR": reciprocal_rank(ranked, rels),
        "R@20": recall_at_k(ranked, rels, 20),
        "Acc@1": exact_acc_at_1(ranked, rels),
        "CatAcc@1": category_acc_at_1(ranked, rels),
    }


def evaluate_run(run, qrels, qids=None):
    if(qids == None):
        qids = sorted(qrels)
    per_query = {}
    skipped = 0
    for qid in qids:
        rels = qrels.get(qid, {})
        hE = False
        for g in rels.values():
            if(g >= 2):
                hE = True
                break
        if(hE == False):
            skipped += 1
            continue
        ranked = []
        for docid, _ in run.get(qid, []):
            ranked.append(docid)
        per_query[qid] = evaluate_query(ranked, rels)
    if(skipped > 0):
        print(f"skipped {skipped} queries with no exact code in qrels")
    means = {}
    for m in METRICS:
        if(len(per_query) == 0):
            means[m] = 0.0
        else:
            means[m] = sum(v[m] for v in per_query.values())/len(per_query)
    return per_query, means


def split_qids(queries_file=common.QUERIES_FILE, split="test"):
    queries = common.load_queries(queries_file, split=split)
    qL = []
    for q in queries:
        qL.append(q["qid"])
    return qL


def main(argv=None):
    parser = argparse.ArgumentParser(description="evaluate a trec run on the icd-10 qrels")
    parser.add_argument("--run", required=True, help="trec run file")
    parser.add_argument("--qrels", default=common.QRELS_FILE)
    parser.add_argument("--queries", default=common.QUERIES_FILE)
    parser.add_argument("--split", default="test", choices=["test", "dev", "all"])
    parser.add_argument("--per-query", action="store_true", help="also print one row per query")
    args = parser.parse_args(argv)

    run = common.read_run(args.run)
    qrels = common.load_qrels(args.qrels)
    qids = split_qids(args.queries, args.split)
    per_query, means = evaluate_run(run, qrels, qids)

    row = {"run": args.run, "split": args.split, "n": len(per_query)}
    row.update(means)
    print(common.markdown_table([row], ["run", "split", "n"]+METRICS))

    if(args.per_query):
        rows = []
        for qid, vals in per_query.items():
            r = {"qid": qid}
            r.update(vals)
            rows.append(r)
        print(common.markdown_table(rows, ["qid"]+METRICS))
    return per_query, means


if __name__ == "__main__":
    main()
