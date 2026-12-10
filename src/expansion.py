import argparse
import re

import common


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower()) #so "s/p" -> ["s", "p"]


def load_abbreviations(path=common.ABBREV_FILE):
    abbrevs = {}
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    header_seen = False
    for line_no, line in enumerate(lines, 1):
        if(line.strip() == "" or line.lstrip().startswith("#")):
            continue
        parts = line.split("\t")
        if(header_seen == False): #first real line has to be the header
            hP = []
            for p in parts:
                hP.append(p.strip())
            if(hP != ["term", "expansion"]):
                raise ValueError(f"{path}: expected header 'term<TAB>expansion', got {line!r}")
            header_seen = True
            continue
        if(len(parts) != 2):
            raise ValueError(f"{path} line {line_no}: need exactly 2 tab columns, got {line!r}")
        key = " ".join(tokens(parts[0]))
        expansion = parts[1].strip()
        if(key == "" or expansion == ""):
            raise ValueError(f"{path} line {line_no}: empty term or expansion")
        if(key in abbrevs):
            raise ValueError(f"{path} line {line_no}: duplicate term {key!r}")
        abbrevs[key] = expansion

    if(header_seen == False):
        raise ValueError(f"{path}: missing header 'term<TAB>expansion'")
    return abbrevs


def find_matches(query, abbrevs):
    words = tokens(query)
    if not abbrevs:
        return []
    max_len = max(len(k.split()) for k in abbrevs)
    matches = []
    i = 0
    while(i < len(words)): #longest dictionary term first at each spot
        found = False
        for n in range(min(max_len, len(words)-i), 0, -1):
            key = " ".join(words[i:i+n])
            if(key in abbrevs):
                matches.append((key, abbrevs[key]))
                i += n #a match eats its tokens
                found = True
                break
        if(found == False):
            i=i+1
    return matches


def expand_query(query, abbrevs):
    expansions = []
    for key, expansion in find_matches(query, abbrevs):
        if(expansion not in expansions): #each expansion only once
            expansions.append(expansion)
    if(len(expansions) == 0):
        return query
    return query+" "+" ".join(expansions)


def expand_queries(queries, abbrevs):
    out = []
    for q in queries:
        new_q = dict(q) #copy so the callers dicts dont change
        new_q["original_query"] = q["query"]
        new_q["query"] = expand_query(q["query"], abbrevs)
        out.append(new_q)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="expand clinical abbreviations / lay terms in queries")
    parser.add_argument("text", nargs="?", default=None, help="one query to expand")
    parser.add_argument("--queries", nargs="?", const=common.QUERIES_FILE, default=None,
                        help="queries tsv to expand instead of text (no path = queries/queries.tsv)")
    parser.add_argument("--split", default="all", choices=["dev", "test", "all"])
    parser.add_argument("--abbrev", default=common.ABBREV_FILE, help="abbreviation dictionary tsv")
    args = parser.parse_args(argv)

    if(args.text == None and args.queries == None):
        parser.error("give a query text or --queries")

    abbrevs = load_abbreviations(args.abbrev)

    if(args.text != None):
        print(expand_query(args.text, abbrevs))
        return

    queries = common.load_queries(args.queries, split=args.split)
    for q in expand_queries(queries, abbrevs):
        print(f"{q['qid']}\t{q['original_query']}\t{q['query']}")


if __name__ == "__main__":
    main()
