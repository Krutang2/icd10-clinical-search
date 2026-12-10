import argparse
import re
import sys

import common


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(toks, n):
    return set(tuple(toks[i:i+n]) for i in range(len(toks)-n+1))


def leakage(query, desc, n=4):
    shared = ngrams(tokens(query), n) & ngrams(tokens(desc), n) #shared n-grams w/ the description = copying
    return sorted(" ".join(g) for g in shared)


def check(queries, qrels, codes):
    errors = []
    warnings = []

    seen = set()
    for q in queries:
        qid = q.get("qid", "")
        text = q.get("query", "") or ""
        if(qid in seen):
            errors.append(f"{qid}: duplicate qid")
        seen.add(qid)
        if(text.strip() == ""):
            errors.append(f"{qid}: empty query")
        if("\t" in text):
            errors.append(f"{qid}: tab in query")
        if(q.get("type") not in common.QUERY_TYPES):
            errors.append(f"{qid}: bad type {q.get('type')!r}")
        if(q.get("split") not in common.SPLITS):
            errors.append(f"{qid}: bad split {q.get('split')!r}")

    for qid in sorted(qrels):
        if(qid not in seen):
            errors.append(f"{qid}: in qrels but not in queries")

    by_qid = {}
    for q in queries:
        by_qid[q.get("qid", "")] = q
    for qid in sorted(by_qid):
        q = by_qid[qid]
        rels = qrels.get(qid, {})
        if(len(rels) == 0):
            errors.append(f"{qid}: no qrels")
            continue
        for code, grade in sorted(rels.items()):
            if(grade not in (1, 2)):
                errors.append(f"{qid}: bad grade {grade} for {code}")
            if(code not in codes):
                errors.append(f"{qid}: code {code} not in the codes file")
        if(any(g == 2 for g in rels.values()) == False):
            errors.append(f"{qid}: no grade-2 code")
        if(len(rels) > 6):
            errors.append(f"{qid}: {len(rels)} labeled codes (max 6)")
        text = q.get("query", "") or ""
        for code in sorted(rels):
            if(code not in codes): #leakage only vs codes that exist
                continue
            leak4 = leakage(text, codes[code], 4)
            if(len(leak4) > 0):
                errors.append(f"{qid}: copies description of {code}: {leak4}")
                continue
            leak3 = leakage(text, codes[code], 3)
            if(len(leak3) > 0): #3-gram is just a warning
                warnings.append(f"{qid}: 3-gram overlap with {code}: {leak3}")
        #print(qid, rels) #debug 8

    by_type = {}
    by_split = {}
    by_type_split = {}
    for q in queries:
        t = q.get("type", "")
        s = q.get("split", "")
        by_type[t] = by_type.get(t, 0)+1
        by_split[s] = by_split.get(s, 0)+1
        by_type_split[f"{t}/{s}"] = by_type_split.get(f"{t}/{s}", 0) + 1

    for t in common.QUERY_TYPES:
        if(by_type.get(t, 0) != 30):
            warnings.append(f"type {t} has {by_type.get(t, 0)} queries (want 30)")
    if(not (100<=len(queries)<=150)):
        warnings.append(f"{len(queries)} queries total (want 100-150)")
    for t in sorted(by_type):
        want = round(by_type[t]/3)
        got = by_type_split.get(f"{t}/dev", 0)
        if(got != want):
            warnings.append(f"type {t} has {got} dev queries (want {want})")

    cat_queries = {}
    for qid in sorted(by_qid):
        cats = set(common.code_category(c) for c, g in qrels.get(qid, {}).items() if g == 2)
        for cat in cats:
            cat_queries.setdefault(cat, []).append(qid)
    for cat in sorted(cat_queries):
        if(len(cat_queries[cat]) > 4): #one category shouldnt dominate the exact codes
            warnings.append(f"category {cat} is the exact category of {len(cat_queries[cat])} queries (max 4)")

    rel_lists = []
    for qid in by_qid:
        rel_lists.append(qrels.get(qid, {})) #only qrels of known queries
    n_qrels = 0
    for i in range(len(rel_lists)):
        n_qrels += len(rel_lists[i])
    stats = {
        "n_queries": len(queries),
        "by_type": by_type,
        "by_split": by_split,
        "by_type_split": by_type_split,
        "n_qrels": n_qrels,
        "n_grade2": sum(1 for r in rel_lists for g in r.values() if g == 2),
        "n_grade1": sum(1 for r in rel_lists for g in r.values() if g == 1),
        "mean_codes_per_query": n_qrels/len(by_qid) if by_qid else 0.0,
    }
    return errors, warnings, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description="check the test set")
    parser.add_argument("--queries", default=common.QUERIES_FILE)
    parser.add_argument("--qrels", default=common.QRELS_FILE)
    parser.add_argument("--codes", default=common.CODES_FILE)
    args = parser.parse_args(argv)

    queries = common.load_queries(args.queries)
    qrels = common.load_qrels(args.qrels)
    codes = common.load_codes(args.codes)
    errors, warnings, stats = check(queries, qrels, codes)

    print("stats:")
    for key, value in stats.items():
        print(f"  {key}: {common.fmt(value)}")
    print(f"warnings ({len(warnings)}):")
    for w in warnings:
        print("  "+w)
    print(f"errors ({len(errors)}):")
    for e in errors:
        print("  "+e)
    if(len(errors) > 0): #exit 1 if anything is broken
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
