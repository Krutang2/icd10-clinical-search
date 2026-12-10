import argparse
import csv
import random

import common


def assign_split(queries, seed=410, dev_frac=1/3):
    rng = random.Random(seed) #same seed -> same split every time
    split = {}
    for qtype in sorted(set(q["type"] for q in queries)):
        ids = sorted(q["qid"] for q in queries if q["type"] == qtype)
        rng.shuffle(ids)
        n_dev = round(len(ids)*dev_frac) #each type gets its own 1/3 dev
        for i in range(len(ids)):
            if(i < n_dev):
                split[ids[i]] = "dev"
            else:
                split[ids[i]] = "test"
    return split


def write_queries(queries, path):
    for q in queries:
        if("\t" in q["query"] or "\n" in q["query"] or "\r" in q["query"]): #no quoting so these would break the tsv
            raise ValueError(f"{q['qid']}: query has a tab or newline")
    common.make_parent(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("qid\tquery\ttype\tsplit\n")
        for q in sorted(queries, key=lambda q: q["qid"]):
            f.write(f"{q['qid']}\t{q['query']}\t{q['type']}\t{q.get('split', '')}\n")


def read_queries(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            if(not row.get("qid")):
                continue
            rows.append({
                "qid": row["qid"].strip(),
                "query": (row.get("query") or "").strip(),
                "type": (row.get("type") or "").strip(),
                "split": (row.get("split") or "").strip(),
            }) #ok if the split col is missing, unlike common.load_queries
    return rows


def count_table(queries):
    lines = ["type        dev  test  total"]
    for qtype in sorted(set(q["type"] for q in queries)):
        dev = 0
        test = 0
        for i in range(len(queries)):
            if(queries[i]["type"] == qtype and queries[i]["split"] == "dev"):
                dev += 1
            if(queries[i]["type"] == qtype and queries[i]["split"] == "test"):
                test += 1
        lines.append(f"{qtype:<10} {dev:>4} {test:>5} {dev+test:>6}")
    dev = sum(1 for q in queries if q["split"] == "dev")
    test = sum(1 for q in queries if q["split"] == "test")
    lines.append(f"{'all':<10} {dev:>4} {test:>5} {dev+test:>6}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="assign the fixed dev/test split")
    parser.add_argument("--queries", default=common.QUERIES_FILE)
    parser.add_argument("--seed", type=int, default=410)
    parser.add_argument("--dev-frac", type=float, default=0.3333333333333333)
    args = parser.parse_args(argv)

    queries = read_queries(args.queries)
    split = assign_split(queries, seed=args.seed, dev_frac=args.dev_frac)
    for q in queries:
        q["split"] = split[q["qid"]]
    write_queries(queries, args.queries)
    print(f"wrote {len(queries)} queries to {args.queries} (seed {args.seed})")
    print(count_table(queries))


if __name__ == "__main__":
    main()
