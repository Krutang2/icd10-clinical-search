import argparse
import os

import common
import expansion
import lexical
import tfidf

DEFAULT_METHODS = ["tfidf", "bm25", "ql", "bm25_rm3", "bm25_expand", "bm25_enriched", "bm25_enriched_expand",
                   "dense", "hybrid"]
DISPLAY = {"tfidf": "TF-IDF", "bm25": "BM25", "ql": "QL", "bm25_rm3": "BM25+RM3", "ql_rm3": "QL+RM3",
           "bm25_expand": "BM25+exp", "ql_expand": "QL+exp", "dense": "SapBERT", "hybrid": "Hybrid",
           "bm25_enriched": "BM25+enr", "ql_enriched": "QL+enr", "bm25_enriched_expand": "BM25+enr+exp",
           "tfidf_enriched": "TF-IDF+enr", "ql_enriched_expand": "QL+enr+exp", "hybrid_enriched": "Hybrid+enr"}

LUCENE_SETUP = {"bm25": "bm25", "ql": "ql", "bm25_rm3": "bm25_rm3", "ql_rm3": "ql_rm3",
                "bm25_expand": "bm25", "ql_expand": "ql"} #expand ones are just bm25/ql on the expanded text
ENRICHED_SETUP = {"bm25_enriched": "bm25", "ql_enriched": "ql", "bm25_enriched_expand": "bm25",
                  "ql_enriched_expand": "ql"}
EXPAND_METHODS = ["bm25_expand", "ql_expand", "bm25_enriched_expand", "ql_enriched_expand"]
DENSE_NOTE = "dense skipped: run python src/dense.py --build first"
ENRICHED_NOTE = "enriched skipped: run python src/enrich.py --build and python src/tune.py first"
UNTUNED_NOTE = "untuned defaults: run src/tune.py first"
COL = 10


def load_methods(index_dir, params, methods, use_dense, abbrev_file, embeddings_dir, codes=None, enriched_dirs=None):
    notes = []
    if(not params):
        params = {}
        notes.append(UNTUNED_NOTE)
    mL = []
    for m in methods:
        mL.append(m)
    methods = mL
    for m in methods:
        if(m not in DISPLAY):
            raise ValueError(f"unknown method {m!r}, pick from {list(DISPLAY)}")

    wD = "dense" in methods or "hybrid" in methods or "hybrid_enriched" in methods
    dP = None
    if(wD == True): #never download/build the cache in here
        ok = use_dense
        if(ok):
            import dense
            npy_path, ids_path = dense.cache_paths(embeddings_dir)
            ok = dense.dense_available() and os.path.exists(npy_path) and os.path.exists(ids_path)
            if(ok):
                if(codes == None):
                    codes = common.load_codes()
                cIds = []
                with open(ids_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if(line.rstrip("\n") != ""):
                            cIds.append(line.rstrip("\n"))
                ok = cIds == list(codes) #stale cache => load_or_build re-encodes everything
            if(ok):
                encode = dense.load_encoder()
                docids, matrix = dense.load_or_build_doc_embeddings(codes, encode, npy_path, ids_path)
                dP = {"encode": encode, "docids": docids, "matrix": matrix}
        if(dP == None):
            if(use_dense):
                notes.append(DENSE_NOTE)
            mL = []
            for m in methods:
                if(m not in ("dense", "hybrid", "hybrid_enriched")):
                    mL.append(m)
            methods = mL

    enriched = [m for m in methods if m in ENRICHED_SETUP or m in ("tfidf_enriched", "hybrid_enriched")]
    eIdx = {}
    if(len(enriched) > 0):
        import tune
        if(enriched_dirs == None):
            enriched_dirs = tune.enriched_dirs(index_dir) #{variant: index_dir}
        available = tune.available_enriched(enriched_dirs)
        for m in enriched:
            sF = "bm25_enriched" if m == "hybrid_enriched" else m
            variant = params.get(sF, {}).get("variant")
            if(variant in available):
                eIdx[m] = available[variant]
        dropped = []
        for m in enriched:
            if(m not in eIdx):
                dropped.append(m)
        if(len(dropped) > 0):
            notes.append(ENRICHED_NOTE)
            methods = [m for m in methods if m not in dropped]

    searchers = {}
    need = [m for m in methods if m in LUCENE_SETUP]
    if("hybrid" in methods and "bm25" not in need):
        need.append("bm25") #hybrid fuses bm25 + dense
    for m in need: #one searcher each, configured once
        setup = LUCENE_SETUP[m]
        searcher = lexical.open_searcher(index_dir)
        lexical.configure(searcher, setup, params.get(setup, {}))
        searchers[m] = searcher

    need = [m for m in methods if m in ENRICHED_SETUP]
    if("hybrid_enriched" in methods and "bm25_enriched" not in need):
        need.append("bm25_enriched")
        eIdx["bm25_enriched"] = eIdx["hybrid_enriched"]
    for i in range(len(need)):
        m = need[i]
        searcher = lexical.open_searcher(eIdx[m])
        lexical.configure(searcher, ENRICHED_SETUP[m], params[m])
        searchers[m] = searcher

    model = None
    if("tfidf" in methods):
        model = tfidf.build_tfidf(index_dir)
    eModel = None
    if("tfidf_enriched" in methods):
        eModel = tfidf.build_tfidf(eIdx["tfidf_enriched"])

    abbrevs = {}
    if(any(m in methods for m in EXPAND_METHODS)):
        abbrevs = expansion.load_abbreviations(abbrev_file)

    return {"methods": methods, "searchers": searchers, "tfidf": model, "abbrevs": abbrevs,
            "dense": dP, "notes": notes, "tfidf_enriched": eModel}


def search_methods(state, note, k=5):
    results = {}
    expanded = expansion.expand_query(note, state["abbrevs"]) if state["abbrevs"] else note
    dHits = None
    for m in state["methods"]:
        if(m == "tfidf"):
            results[m] = tfidf.tfidf_search(state["tfidf"], note, k)
        elif(m == "tfidf_enriched"):
            results[m] = tfidf.tfidf_search(state["tfidf_enriched"], note, k)
        elif(m in EXPAND_METHODS):
            results[m] = lexical.search(state["searchers"][m], expanded, k)
        elif(m in LUCENE_SETUP or m in ENRICHED_SETUP):
            results[m] = lexical.search(state["searchers"][m], note, k)
        elif(m in ("dense", "hybrid", "hybrid_enriched")):
            if(dHits == None): #only encode the query once
                import dense
                d = state["dense"]
                qV = d["encode"]([note])[0]
                dHits = dense.dense_search(qV, d["docids"], d["matrix"], k=1000)
            if(m == "dense"):
                results[m] = dHits[:k]
            else:
                import fusion
                bName = "bm25" if m == "hybrid" else "bm25_enriched"
                bHits = lexical.search(state["searchers"][bName], note, 1000)
                results[m] = fusion.rrf([bHits, dHits])[:k] #rrf, only the ranks matter
    return results


def format_side_by_side(results, codes, k=5):
    methods = list(results)
    width = {}
    for m in methods:
        width[m] = max(COL, len(DISPLAY.get(m, m))+2) #long names like BM25+enr+exp need a wider col
    lines = []
    hdr = "rank".ljust(COL)
    for m in methods:
        hdr += DISPLAY.get(m, m).ljust(width[m])
    lines.append(hdr.rstrip())
    for r in range(k):
        row = str(r+1).ljust(COL)
        for m in methods:
            hits = results[m]
            cell = common.format_code(hits[r][0]) if r < len(hits) else "-"
            row += cell.ljust(width[m])
        lines.append(row.rstrip())

    seen = []
    for r in range(k): #rank 1 across all methods, then rank 2...
        for m in methods:
            if(r<len(results[m])):
                code = results[m][r][0]
                if(code not in seen):
                    seen.append(code)
    lines.append("")
    lines.append("codes shown:")
    for i in range(len(seen)):
        code = seen[i]
        desc = codes.get(code, "")[:70]
        lines.append(f"  {common.format_code(code).ljust(9)} {desc}".rstrip())
    return "\n".join(lines)


def show(state, note, codes, k):
    print(f"note: {note}")
    if(any(m in state["methods"] for m in ["bm25_expand", "bm25_enriched_expand", "ql_enriched_expand"])):
        expanded = expansion.expand_query(note, state["abbrevs"])
        if(expanded != note):
            print(f"expanded: {expanded}")
    print(format_side_by_side(search_methods(state, note, k), codes, k))
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(description="type a clinical note, see the top icd-10 codes per method")
    parser.add_argument("--query", default=None, help="one note to search (otherwise interactive)")
    parser.add_argument("--k", type=int, default=5, help="codes shown per method")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS), help="comma list of methods")
    parser.add_argument("--no-dense", action="store_true", help="skip sapbert / hybrid")
    parser.add_argument("--index", default=common.INDEX_DIR)
    parser.add_argument("--params", default=common.BEST_PARAMS_FILE)
    parser.add_argument("--codes", default=common.CODES_FILE)
    parser.add_argument("--abbrev", default=common.ABBREV_FILE)
    parser.add_argument("--embeddings-dir", default=common.EMBEDDINGS_DIR)
    args = parser.parse_args(argv)

    common.require_index(args.index)
    methods = []
    for m in args.methods.split(","):
        if(m.strip() != ""):
            methods.append(m.strip())
    codes = common.load_codes(args.codes)
    params = common.load_best_params(args.params)
    #print("debug 11", methods, params)
    state = load_methods(args.index, params, methods, not args.no_dense, args.abbrev, args.embeddings_dir,
                         codes=codes)
    for n in state["notes"]:
        print(n)
    if(len(state["notes"]) > 0):
        print()

    if(args.query != None):
        show(state, args.query, codes, args.k)
        return

    while(True): #empty line / exit / quit / ctrl-d stops it
        try:
            note = input("note> ")
        except EOFError:
            print()
            break
        note = note.strip()
        if(note == "" or note.lower() in ("exit", "quit")):
            break
        show(state, note, codes, args.k)


if __name__ == "__main__":
    main()
