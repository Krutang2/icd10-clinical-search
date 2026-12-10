from pyserini.search.lucene import LuceneSearcher

import common

DEFAULTS = {
    "bm25": {"k1": 0.9, "b": 0.4},
    "ql": {"mu": 1000.0},
    "rm3": {"fb_docs": 10, "fb_terms": 10, "original_query_weight": 0.5},
} #pyserini defaults, tune.py overrides through params

METHODS = ["bm25", "ql", "bm25_rm3", "ql_rm3"]


def open_searcher(index_dir=common.INDEX_DIR):
    return LuceneSearcher(index_dir)


def configure(searcher, method, params=None):
    if(method not in METHODS):
        raise ValueError(f"unknown lexical method {method!r}, pick one of {METHODS}")
    if(params == None):
        params = {}

    searcher.unset_rm3() #set_bm25/set_qld dont turn rm3 off
    searcher.unset_rocchio()

    if(method.startswith("bm25")): #bm25 from week 2
        p = dict(DEFAULTS["bm25"])
        for k in p:
            if(k in params):
                p[k] = params[k]
        searcher.set_bm25(k1=float(p["k1"]), b=float(p["b"]))
    else:
        p = dict(DEFAULTS["ql"])
        for k in p:
            if(k in params):
                p[k] = params[k]
        searcher.set_qld(mu=float(p["mu"])) #dirichlet smoothing from week 3

    if(method.endswith("_rm3")):
        p = dict(DEFAULTS["rm3"])
        for k in p:
            if(k in params):
                p[k] = params[k]
        searcher.set_rm3(fb_terms=int(p["fb_terms"]), fb_docs=int(p["fb_docs"]),
                         original_query_weight=float(p["original_query_weight"])) #keywords, set_rm3 takes fb_terms first
    return searcher


def search(searcher, query, k=1000):
    if(query == None or query.strip() == ""):
        return []
    return common.hits_to_list(searcher.search(query, k=k))


def search_all(searcher, queries, k=1000):
    run = {}
    for i in range(len(queries)):
        run[queries[i]["qid"]] = search(searcher, queries[i]["query"], k)
        #print(queries[i]["qid"], run[queries[i]["qid"]][:3]) #debug 5
    return run
