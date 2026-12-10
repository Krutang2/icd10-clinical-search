import json
import math
import os

import ir_measures
import numpy as np
import pytest
from ir_measures import AP, P, R, RR, nDCG
from pyserini.search.lucene import LuceneSearcher

import common
import dense
import evaluation
import expansion
import feedback
import fusion
import lexical
import run_all
import significance
import tfidf
import tune

DOCS = { #small collection w/ real looking codes
    "I214": "Non-ST elevation (NSTEMI) myocardial infarction",
    "I219": "Acute myocardial infarction, unspecified",
    "I2109": "ST elevation (STEMI) myocardial infarction involving other coronary artery of anterior wall",
    "I10": "Essential (primary) hypertension",
    "I110": "Hypertensive heart disease with heart failure",
    "I5021": "Acute systolic (congestive) heart failure",
    "I5023": "Acute on chronic systolic (congestive) heart failure",
    "J441": "Chronic obstructive pulmonary disease with (acute) exacerbation",
    "J449": "Chronic obstructive pulmonary disease, unspecified",
    "N179": "Acute kidney failure, unspecified",
    "N186": "End stage renal disease",
    "N184": "Chronic kidney disease, stage 4 (severe)",
    "E119": "Type 2 diabetes mellitus without complications",
    "E1165": "Type 2 diabetes mellitus with hyperglycemia",
    "J189": "Pneumonia, unspecified organism",
    "R0602": "Shortness of breath",
}

QUERIES = [ #qid, query, type, split
    ("q001", "NSTEMI heart attack", "abbrev", "dev"),
    ("q002", "high blood pressure", "lay", "dev"), #no word overlap -> empty lexical run
    ("q003", "COPD exacerbation", "abbrev", "dev"),
    ("q004", "kidney failure acute", "paraphrase", "dev"),
    ("q005", "AKI on chronic renal disease", "abbrev", "test"),
    ("q006", "type 2 diabetes with high sugar", "paraphrase", "test"),
    ("q007", "heart failure acute", "neighbor", "test"),
    ("q008", "HTN with heart disease", "abbrev", "test"),
    ("q009", "lung disease flare up", "lay", "test"),
]

QRELS = {
    "q001": {"I214": 2, "I219": 1},
    "q002": {"I10": 2},
    "q003": {"J441": 2, "J449": 1},
    "q004": {"N179": 2},
    "q005": {"N179": 2, "N184": 1},
    "q006": {"E1165": 2, "E119": 1},
    "q007": {"I5021": 2, "I5023": 1},
    "q008": {"I110": 2, "I10": 1},
    "q009": {"J441": 2, "J449": 1},
}

ABBREVS = [
    ("nstemi", "non-ST elevation myocardial infarction"),
    ("copd", "chronic obstructive pulmonary disease"),
    ("aki", "acute kidney failure"),
    ("htn", "essential hypertension"),
    ("high blood pressure", "hypertension"),
    ("flare up", "exacerbation"),
]

SMALL_GRIDS = {
    "bm25": {"k1": [0.9, 1.2], "b": [0.4, 0.75]},
    "ql": {"mu": [10, 1000]},
    "rm3": {"fb_docs": [3], "fb_terms": [5], "original_query_weight": [0.3, 0.7]},
}

PARAMS = {
    "tuned_on": "dev",
    "n_queries": 4,
    "objective": "nDCG@10",
    "bm25": {"k1": 1.2, "b": 0.75},
    "ql": {"mu": 10.0},
    "bm25_rm3": {"k1": 1.2, "b": 0.75, "fb_docs": 3, "fb_terms": 5, "original_query_weight": 0.7},
    "ql_rm3": {"mu": 10.0, "fb_docs": 3, "fb_terms": 5, "original_query_weight": 0.3},
    "dev_scores": {},
    "best_tier1": "bm25",
}

LEXICAL_METHODS = ["tfidf", "bm25_default", "bm25", "ql_default", "ql", "bm25_rm3", "ql_rm3", "bm25_expand",
                   "ql_expand"]
TEST_QIDS = [q[0] for q in QUERIES if q[3] == "test"]
DEV_QIDS = [q[0] for q in QUERIES if q[3] == "dev"]


def write_inputs(folder):
    folder = str(folder)
    os.makedirs(folder, exist_ok=True)
    qpath = os.path.join(folder, "queries.tsv")
    with open(qpath, "w") as f:
        f.write("qid\tquery\ttype\tsplit\n")
        for i in range(len(QUERIES)):
            f.write("\t".join(QUERIES[i])+"\n")
    qrels_path = os.path.join(folder, "qrels.txt")
    common.write_qrels(QRELS, qrels_path)
    abbrev_path = os.path.join(folder, "abbreviations.tsv")
    with open(abbrev_path, "w") as f:
        f.write("term\texpansion\n# toy dictionary\n") #comment line in the file on purpose, loader should skip it
        for term, exp in ABBREVS:
            f.write(f"{term}\t{exp}\n")
    codes_path = os.path.join(folder, "codes.txt")
    with open(codes_path, "w") as f:
        for code, desc in DOCS.items():
            f.write(f"{code:<8}{desc}\n")
    return qpath, qrels_path, abbrev_path, codes_path


def build_toy_index(folder):
    common.write_collection(DOCS, os.path.join(str(folder), "coll"))
    iP = os.path.join(str(folder), "index")
    common.build_index(os.path.join(str(folder), "coll"), iP, overwrite=True)
    #print("debug 4", iP)
    return iP


def ref_ndcg10(ranked, rels): #my own ndcg (not evaluation.py) for the ref numbers, ndcg from week 3
    dcg = 0.0
    tK = ranked[:10]
    for i in range(len(tK)):
        dcg += rels.get(tK[i], 0)/math.log2(i+2)
    ideal = sorted([g for g in rels.values() if g > 0], reverse=True)[:10]
    idcg = 0.0
    for i in range(len(ideal)):
        idcg = idcg+ideal[i]/math.log2(i+2)
    if(idcg == 0):
        return 0.0
    return dcg/idcg


def ref_rr(ranked, rels):
    for i in range(len(ranked)):
        if(rels.get(ranked[i], 0) >= 2): #only grade 2 counts as the exact code
            return 1.0/(i+1)
    return 0.0


def ref_means(run, qrels, qids):
    nd = []
    rr = []
    for q in qids:
        dL = [d for d, _ in run.get(q, [])]
        nd.append(ref_ndcg10(dL, qrels[q]))
        rr.append(ref_rr(dL, qrels[q]))
    return sum(nd)/len(nd), sum(rr)/len(rr)


def raw_run(searcher, queries, k=1000):
    run = {}
    for q in queries:
        text = q["query"]
        if(text.strip() == ""):
            run[q["qid"]] = []
        else:
            run[q["qid"]] = [(h.docid, float(h.score)) for h in searcher.search(text, k=k)]
    return run


def raw_searcher(index_dir, kind, params): #plain pyserini, no lexical.py
    s = LuceneSearcher(index_dir)
    if(kind == "bm25"):
        s.set_bm25(k1=float(params["k1"]), b=float(params["b"]))
    else:
        s.set_qld(mu=float(params["mu"]))
    if("fb_docs" in params):
        s.set_rm3(fb_terms=int(params["fb_terms"]), fb_docs=int(params["fb_docs"]),
                  original_query_weight=float(params["original_query_weight"])) #fb_terms goes first in set_rm3
    return s


def same_ranking(a, b, tol=2e-4):
    assert [d for d, _ in a] == [d for d, _ in b]
    for (_, sa), (_, sb) in zip(a, b):
        assert abs(sa-sb) <= tol


def make_dev_queries():
    qL = []
    for q, t, ty, sp in QUERIES:
        if(sp == "dev"):
            qL.append({"qid": q, "query": t, "type": ty, "split": sp})
    return qL


def make_test_queries():
    return [{"qid": q, "query": t, "type": ty, "split": sp} for q, t, ty, sp in QUERIES if sp == "test"]


def read_tsv(path):
    with open(path) as f:
        lines = f.read().splitlines()
    cols = lines[0].split("\t")
    rL = []
    for i in range(1, len(lines)):
        rL.append(dict(zip(cols, lines[i].split("\t"))))
    return rL, cols


def fake_encoder_factory(dim=32): #hashed bag of words, l2 normed, deterministic
    import zlib

    def encode(texts):
        texts = list(texts)
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i in range(len(texts)):
            for w in expansion.tokens(texts[i]):
                out[i, zlib.crc32(w.encode()) % dim] += 1.0
            out[i, dim-1] += 0.01 #so nothing is all zero
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return (out/norms).astype(np.float32)

    return encode


@pytest.fixture(scope="module")
def toy(tmp_path_factory): #built once per module
    base = tmp_path_factory.mktemp("exp_toy")
    iP = build_toy_index(base)
    qpath, qrels_path, abbrev_path, codes_path = write_inputs(base / "inputs")
    return {"base": base, "index": iP, "queries": qpath, "qrels": qrels_path, "abbrev": abbrev_path,
            "codes": codes_path}


@pytest.fixture(scope="module")
def tuned(toy):
    best, tables = tune.tune(toy["index"], make_dev_queries(), QRELS, grids=SMALL_GRIDS, k=1000)
    #print(best["bm25"], best["ql"]) #debug 11
    return best, tables


@pytest.fixture(scope="module")
def split_out(toy, tmp_path_factory):
    out = tmp_path_factory.mktemp("exp_run")
    runs_dir = str(out / "runs")
    results_dir = str(out / "results")
    runs = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], PARAMS, runs_dir, results_dir,
                             toy["abbrev"], codes_file=toy["codes"], embeddings_dir=str(out / "emb"), k=1000,
                             use_dense=False)
    return {"runs": runs, "runs_dir": runs_dir, "results_dir": results_dir, "out": out}


def test_grid_order():
    assert tune.grid({"k1": [1, 2], "b": [0.1, 0.2]}) == [
        {"k1": 1, "b": 0.1}, {"k1": 1, "b": 0.2}, {"k1": 2, "b": 0.1}, {"k1": 2, "b": 0.2}]
    assert len(tune.grid(tune.GRIDS["bm25"])) == 42 #6 k1 x 7 b
    assert len(tune.grid(tune.GRIDS["rm3"])) == 27
    assert list(tune.grid(tune.GRIDS["rm3"])[0]) == ["fb_docs", "fb_terms", "original_query_weight"]


def test_grids_constant_matches_plan():
    assert tune.GRIDS == {
        "bm25": {"k1": [0.3, 0.6, 0.9, 1.2, 1.5, 2.0], "b": [0.0, 0.2, 0.4, 0.6, 0.75, 0.9, 1.0]},
        "ql": {"mu": [5, 10, 25, 50, 100, 200, 500, 1000, 2000]},
        "rm3": {"fb_docs": [3, 5, 10], "fb_terms": [5, 10, 20], "original_query_weight": [0.3, 0.5, 0.7]},
    }


def test_pick_best_tie_to_mrr():
    rows = [{"k1": 0.9, "nDCG@10": 0.5, "MRR": 0.4}, {"k1": 1.2, "nDCG@10": 0.5, "MRR": 0.6},
            {"k1": 1.5, "nDCG@10": 0.3, "MRR": 0.9}]
    assert tune.pick_best(rows) is rows[1]


def test_pick_best_full_tie_first():
    rows = [{"k1": 0.9, "nDCG@10": 0.5, "MRR": 0.4}, {"k1": 1.2, "nDCG@10": 0.5, "MRR": 0.4},
            {"k1": 1.5, "nDCG@10": 0.1, "MRR": 0.4}]
    assert tune.pick_best(rows) is rows[0]
    assert tune.pick_best(rows, metric="MRR") is rows[0] #other metric works too
    rows2 = [{"x": 1, "MAP": 0.1, "MRR": 0.0}, {"x": 2, "MAP": 0.2, "MRR": 0.0}]
    assert tune.pick_best(rows2, metric="MAP")["x"] == 2


def test_tune_rejects_test_query(toy):
    qs = make_dev_queries()+[make_test_queries()[0]]
    with pytest.raises(ValueError):
        tune.tune(toy["index"], qs, QRELS, grids=SMALL_GRIDS)


def test_tune_best_params_shape(tuned):
    best, tables = tuned
    assert set(best) == {"tuned_on", "n_queries", "objective", "bm25", "ql", "bm25_rm3", "ql_rm3", "dev_scores",
                         "best_tier1"}
    assert best["tuned_on"] == "dev"
    assert best["objective"] == "nDCG@10"
    assert isinstance(best["n_queries"], int) and best["n_queries"] == 4
    assert set(best["bm25"]) == {"k1", "b"} and all(type(v) is float for v in best["bm25"].values())
    assert set(best["ql"]) == {"mu"} and type(best["ql"]["mu"]) is float
    assert set(best["bm25_rm3"]) == {"k1", "b", "fb_docs", "fb_terms", "original_query_weight"}
    assert set(best["ql_rm3"]) == {"mu", "fb_docs", "fb_terms", "original_query_weight"}
    for m in ["bm25_rm3", "ql_rm3"]:
        assert type(best[m]["fb_docs"]) is int and type(best[m]["fb_terms"]) is int
        assert type(best[m]["original_query_weight"]) is float
    assert type(best["bm25_rm3"]["k1"]) is float and type(best["bm25_rm3"]["b"]) is float
    assert type(best["ql_rm3"]["mu"]) is float
    assert best["bm25_rm3"]["k1"] == best["bm25"]["k1"] and best["bm25_rm3"]["b"] == best["bm25"]["b"] #rm3 on top of tuned base
    assert best["ql_rm3"]["mu"] == best["ql"]["mu"]
    assert set(best["dev_scores"]) == {"tfidf", "bm25_default", "bm25", "ql_default", "ql", "bm25_rm3", "ql_rm3"}
    for s in best["dev_scores"].values():
        assert set(s) == {"nDCG@10", "MRR"} and all(type(v) is float for v in s.values())
    assert best["best_tier1"] in ("tfidf", "bm25", "ql")
    assert set(tables) == {"bm25", "ql", "bm25_rm3", "ql_rm3"}
    json.loads(json.dumps(best)) #has to be json serializable


def test_tune_tables_follow_grid_and_have_all_metrics(tuned):
    best, tables = tuned
    assert [(r["k1"], r["b"]) for r in tables["bm25"]] == [(0.9, 0.4), (0.9, 0.75), (1.2, 0.4), (1.2, 0.75)]
    assert [r["mu"] for r in tables["ql"]] == [10, 1000]
    for m in ["bm25_rm3", "ql_rm3"]:
        assert [(r["fb_docs"], r["fb_terms"], r["original_query_weight"]) for r in tables[m]] == [(3, 5, 0.3),
                                                                                                    (3, 5, 0.7)]
    for rows in tables.values():
        for r in rows:
            for metric in evaluation.METRICS:
                assert metric in r and 0.0 <= r[metric] <= 1.0


def test_tune_choices_equal_pick_best(tuned):
    best, tables = tuned
    b = tune.pick_best(tables["bm25"])
    assert best["bm25"] == {"k1": float(b["k1"]), "b": float(b["b"])}
    q = tune.pick_best(tables["ql"])
    assert best["ql"] == {"mu": float(q["mu"])}
    r = tune.pick_best(tables["bm25_rm3"])
    for key in ["fb_docs", "fb_terms", "original_query_weight"]:
        assert best["bm25_rm3"][key] == r[key]
    r = tune.pick_best(tables["ql_rm3"])
    for key in ["fb_docs", "fb_terms", "original_query_weight"]:
        assert best["ql_rm3"][key] == r[key]
    assert best["dev_scores"]["bm25"]["nDCG@10"] == pytest.approx(b["nDCG@10"])
    assert best["dev_scores"]["ql"]["MRR"] == pytest.approx(q["MRR"])


def test_tune_rows_match_plain_pyserini(toy, tuned): #redo every grid row w/ raw LuceneSearcher + my ndcg/rr
    best, tables = tuned
    qs = make_dev_queries()
    for row in tables["bm25"]:
        run = raw_run(raw_searcher(toy["index"], "bm25", row), qs)
        nd, rr = ref_means(run, QRELS, DEV_QIDS)
        assert row["nDCG@10"] == pytest.approx(nd) and row["MRR"] == pytest.approx(rr)
    for row in tables["ql"]:
        run = raw_run(raw_searcher(toy["index"], "ql", row), qs)
        nd, rr = ref_means(run, QRELS, DEV_QIDS)
        assert row["nDCG@10"] == pytest.approx(nd) and row["MRR"] == pytest.approx(rr)
    for row in tables["bm25_rm3"]:
        p = dict(best["bm25"])
        p.update({k: row[k] for k in ["fb_docs", "fb_terms", "original_query_weight"]})
        run = raw_run(raw_searcher(toy["index"], "bm25", p), qs)
        nd, rr = ref_means(run, QRELS, DEV_QIDS)
        #print("debug 9", p, nd, rr)
        assert row["nDCG@10"] == pytest.approx(nd) and row["MRR"] == pytest.approx(rr)
    for row in tables["ql_rm3"]:
        p = dict(best["ql"])
        p.update({k: row[k] for k in ["fb_docs", "fb_terms", "original_query_weight"]})
        run = raw_run(raw_searcher(toy["index"], "ql", p), qs)
        nd, rr = ref_means(run, QRELS, DEV_QIDS)
        assert row["nDCG@10"] == pytest.approx(nd) and row["MRR"] == pytest.approx(rr)
    nd, rr = ref_means(raw_run(raw_searcher(toy["index"], "bm25", {"k1": 0.9, "b": 0.4}), qs), QRELS, DEV_QIDS) #defaults
    assert best["dev_scores"]["bm25_default"] == pytest.approx({"nDCG@10": nd, "MRR": rr})
    nd, rr = ref_means(raw_run(raw_searcher(toy["index"], "ql", {"mu": 1000.0}), qs), QRELS, DEV_QIDS)
    assert best["dev_scores"]["ql_default"] == pytest.approx({"nDCG@10": nd, "MRR": rr})
    model = tfidf.build_tfidf(toy["index"]) #tfidf has no params, just its own run
    nd, rr = ref_means(tfidf.tfidf_search_all(model, qs), QRELS, DEV_QIDS)
    assert best["dev_scores"]["tfidf"] == pytest.approx({"nDCG@10": nd, "MRR": rr})


def test_tune_best_tier1_rule(tuned):
    best, _ = tuned
    s = best["dev_scores"]
    expected = None
    for m in ["bm25", "ql", "tfidf"]:
        key = (s[m]["nDCG@10"], s[m]["MRR"])
        if(expected == None or key > (s[expected]["nDCG@10"], s[expected]["MRR"])):
            expected = m
    assert best["best_tier1"] == expected


def test_tune_best_tier1_tie_order(toy, monkeypatch):
    def flat(run, qrels, qids=None): #every run scores the same -> bm25 wins the tie, each grid picks its 1st combo
        means = {m: 0.5 for m in evaluation.METRICS}
        return {}, means

    monkeypatch.setattr(evaluation, "evaluate_run", flat)
    best, tables = tune.tune(toy["index"], make_dev_queries(), QRELS, grids=SMALL_GRIDS)
    assert best["best_tier1"] == "bm25"
    assert best["bm25"] == {"k1": 0.9, "b": 0.4}
    assert best["ql"] == {"mu": 10.0}
    assert best["bm25_rm3"]["original_query_weight"] == 0.3


def test_tune_only_sees_dev(toy, monkeypatch):
    seen_qids = []
    seen_queries = []
    real_eval = evaluation.evaluate_run
    real_search_all = lexical.search_all
    real_tfidf_all = tfidf.tfidf_search_all

    def rec_eval(run, qrels, qids=None):
        assert qids is not None
        seen_qids.extend(qids)
        return real_eval(run, qrels, qids)

    def rec_search_all(searcher, queries, k=1000):
        seen_queries.extend(q["qid"] for q in queries)
        return real_search_all(searcher, queries, k)

    def rec_tfidf_all(model, queries, k=1000):
        seen_queries.extend(q["qid"] for q in queries)
        return real_tfidf_all(model, queries, k)

    monkeypatch.setattr(evaluation, "evaluate_run", rec_eval)
    monkeypatch.setattr(lexical, "search_all", rec_search_all)
    monkeypatch.setattr(tfidf, "tfidf_search_all", rec_tfidf_all)
    best, _ = tune.tune(toy["index"], make_dev_queries(), QRELS, grids=SMALL_GRIDS)
    #print(sorted(set(seen_queries))) #debug 2
    assert seen_qids and set(seen_qids) <= set(DEV_QIDS)
    assert seen_queries and set(seen_queries) <= set(DEV_QIDS)


def test_tune_ignores_test_labels(toy, tuned):
    weird = {qid: dict(r) for qid, r in QRELS.items()}
    for i in range(len(TEST_QIDS)):
        weird[TEST_QIDS[i]] = {"R0602": 2, "J189": 2} #junk test labels, shouldnt change anything
    best2, tables2 = tune.tune(toy["index"], make_dev_queries(), weird, grids=SMALL_GRIDS)
    best1, tables1 = tuned
    assert best2 == best1
    assert tables2 == tables1


def test_tune_picks_param_by_dev_labels(make_index):
    docs = {"A1": "renal failure", "A2": "renal failure renal failure renal failure acute chronic kidney stage end",
            "A3": "pneumonia"} #dev q likes the short doc only when b=1 (length norm)
    iP = make_index(docs)
    qs = [{"qid": "d1", "query": "renal failure", "type": "lay", "split": "dev"}]
    grids = {"bm25": {"k1": [1.2], "b": [0.0, 1.0]}, "ql": {"mu": [10]},
             "rm3": {"fb_docs": [1], "fb_terms": [1], "original_query_weight": [0.5]}}
    for target, want_b in [("A1", 1.0), ("A2", 0.0)]:
        qrels = {"d1": {target: 2}}
        best, tables = tune.tune(iP, qs, qrels, grids=grids)
        firsts = {}
        for b in [0.0, 1.0]: #which b puts the target 1st in raw pyserini
            s = LuceneSearcher(iP)
            s.set_bm25(k1=1.2, b=b)
            firsts[b] = s.search("renal failure", k=10)[0].docid
        assert firsts[want_b] == target
        assert best["bm25"]["b"] == want_b


def test_tune_main_writes_files(toy, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tune, "GRIDS", SMALL_GRIDS)
    out = tmp_path / "res" / "best_params.json"
    res = tmp_path / "res"
    best = tune.main(["--index", toy["index"], "--queries", toy["queries"], "--qrels", toy["qrels"],
                      "--out", str(out), "--results-dir", str(res)])
    with open(out) as f:
        saved = json.load(f)
    assert saved == json.loads(json.dumps(best))
    assert saved["n_queries"] == 4
    names = sorted(os.listdir(res))
    for name in ["best_params.json", "tuning_bm25.tsv", "tuning_ql.tsv", "tuning_bm25_rm3.tsv",
                 "tuning_ql_rm3.tsv", "tuning_summary.md"]:
        assert name in names
    rows, cols = read_tsv(res / "tuning_bm25.tsv")
    assert cols == ["k1", "b"]+evaluation.METRICS and len(rows) == 4
    rows, cols = read_tsv(res / "tuning_ql.tsv")
    assert cols == ["mu"]+evaluation.METRICS and len(rows) == 2
    for m in ["bm25_rm3", "ql_rm3"]:
        rows, cols = read_tsv(res / f"tuning_{m}.tsv")
        assert cols == ["fb_docs", "fb_terms", "original_query_weight"]+evaluation.METRICS and len(rows) == 2
    _, tables = tune.tune(toy["index"], common.load_queries(toy["queries"], "dev"), common.load_qrels(toy["qrels"]),
                          grids=SMALL_GRIDS)
    rows, _ = read_tsv(res / "tuning_bm25.tsv")
    for r, t in zip(rows, tables["bm25"]): #tsv numbers = same rows tune() gave back
        assert float(r["nDCG@10"]) == pytest.approx(t["nDCG@10"], abs=1e-4)
    summary = (res / "tuning_summary.md").read_text()
    assert f"best Tier 1 = {saved['best_tier1']}" in summary
    for m in ["tfidf", "bm25_default", "bm25", "ql_default", "ql", "bm25_rm3", "ql_rm3"]:
        assert f"| {m} |" in summary
    with pytest.raises(SystemExit): #split flag only takes dev
        tune.main(["--split", "test", "--index", toy["index"], "--out", str(tmp_path / "x.json")])


def test_run_split_returns_lexical_runs(split_out):
    runs = split_out["runs"]
    assert list(runs) == LEXICAL_METHODS
    for m, run in runs.items():
        assert list(run) == TEST_QIDS, m


def test_run_split_run_files(split_out):
    folder = os.path.join(split_out["runs_dir"], "test")
    files = sorted(f for f in os.listdir(folder) if f.endswith(".trec"))
    assert files == sorted(m+".trec" for m in LEXICAL_METHODS)
    for m in LEXICAL_METHODS:
        path = os.path.join(folder, m+".trec")
        with open(path) as f:
            lines = [line.split() for line in f if line.strip()]
        assert all(len(p) == 6 and p[1] == "Q0" and p[5] == m for p in lines), m
        run = common.read_run(path)
        assert set(run) == set(TEST_QIDS), m #every test q has some word overlap so every qid shows up
        for qid in TEST_QIDS:
            assert [d for d, _ in run[qid]] == [d for d, _ in split_out["runs"][m][qid]]
    assert not (set(DEV_QIDS) & set(common.read_run(os.path.join(folder, "bm25.trec")))) #no dev leak


def test_run_split_uses_the_given_params(toy, split_out):
    qs = make_test_queries()
    runs = split_out["runs"]
    expected = {
        "bm25_default": raw_run(raw_searcher(toy["index"], "bm25", {"k1": 0.9, "b": 0.4}), qs),
        "bm25": raw_run(raw_searcher(toy["index"], "bm25", PARAMS["bm25"]), qs),
        "ql_default": raw_run(raw_searcher(toy["index"], "ql", {"mu": 1000.0}), qs),
        "ql": raw_run(raw_searcher(toy["index"], "ql", PARAMS["ql"]), qs),
        "bm25_rm3": raw_run(raw_searcher(toy["index"], "bm25", PARAMS["bm25_rm3"]), qs),
        "ql_rm3": raw_run(raw_searcher(toy["index"], "ql", PARAMS["ql_rm3"]), qs),
    }
    abbrevs = expansion.load_abbreviations(toy["abbrev"])
    exp_qs = []
    for i in range(len(qs)):
        exp_qs.append(dict(qs[i], query=expansion.expand_query(qs[i]["query"], abbrevs)))
    expected["bm25_expand"] = raw_run(raw_searcher(toy["index"], "bm25", PARAMS["bm25"]), exp_qs)
    expected["ql_expand"] = raw_run(raw_searcher(toy["index"], "ql", PARAMS["ql"]), exp_qs)
    for m, exp in expected.items():
        for qid in TEST_QIDS:
            same_ranking(runs[m][qid], exp[qid])
    assert "N179" not in [d for d, _ in runs["bm25"]["q005"]]
    assert [d for d, _ in runs["bm25_expand"]["q005"]][0] == "N179" #aki -> acute kidney failure pulls N179 in
    model = tfidf.build_tfidf(toy["index"])
    exp_tfidf = tfidf.tfidf_search_all(model, qs)
    for qid in TEST_QIDS:
        same_ranking(runs["tfidf"][qid], exp_tfidf[qid], tol=1e-5)


def test_run_split_feedback_and_residual(toy, split_out):
    base = os.path.join(split_out["runs_dir"], "test")
    fb_path = os.path.join(base, "feedback", "bm25_rocchio_fb.trec")
    assert os.listdir(os.path.join(base, "feedback")) == ["bm25_rocchio_fb.trec"]
    with open(fb_path) as f:
        assert all(line.split()[5] == "bm25_rocchio_fb_simulated" for line in f if line.strip())
    res_dir = os.path.join(base, "residual")
    assert sorted(os.listdir(res_dir)) == ["bm25_residual.trec", "bm25_rocchio_fb_residual.trec",
                                           "qrels_residual.txt"]
    bm25 = common.read_run(os.path.join(base, "bm25.trec"))
    fb = common.read_run(fb_path)
    top10 = {}
    for qid, hits in bm25.items():
        top10[qid] = set(d for d, _ in hits[:10])
    res_bm25 = common.read_run(os.path.join(res_dir, "bm25_residual.trec"))
    res_fb = common.read_run(os.path.join(res_dir, "bm25_rocchio_fb_residual.trec"))
    res_qrels = common.load_qrels(os.path.join(res_dir, "qrels_residual.txt"))
    for path, tag in [("bm25_residual.trec", "bm25_residual"),
                      ("bm25_rocchio_fb_residual.trec", "bm25_rocchio_fb_residual")]:
        with open(os.path.join(res_dir, path)) as f:
            assert all(line.split()[5] == tag for line in f if line.strip())
    for qid in TEST_QIDS:
        shown = top10.get(qid, set())
        assert not (shown & set(d for d, _ in res_bm25.get(qid, [])))
        assert not (shown & set(d for d, _ in res_fb.get(qid, [])))
        assert not (shown & set(res_qrels.get(qid, {})))
        assert [d for d, _ in res_bm25.get(qid, [])] == [d for d, _ in bm25[qid] if d not in shown] #residual = same order minus shown
        assert [d for d, _ in res_fb.get(qid, [])] == [d for d, _ in fb.get(qid, []) if d not in shown]
    assert set(res_qrels) <= set(TEST_QIDS)
    for qid in TEST_QIDS:
        left = {d: g for d, g in QRELS[qid].items() if d not in top10[qid]}
        if(any(g == 2 for g in left.values())): #only kept if an exact code is still left
            assert res_qrels[qid] == left
        else:
            assert qid not in res_qrels
    assert len(res_qrels) >= 1 #toy setup leaves at least q005 (N179 never retrieved)
    s = lexical.open_searcher(toy["index"])
    lexical.configure(s, "bm25", PARAMS["bm25"])
    exp_fb = feedback.feedback_run(s, s.index_reader, make_test_queries(), split_out["runs"]["bm25"], QRELS, 1000)
    #print("debug 13", list(exp_fb), list(fb))
    for qid in TEST_QIDS:
        assert [d for d, _ in fb.get(qid, [])] == [d for d, _ in exp_fb[qid]]


def test_run_split_metrics_table(toy, split_out):
    res = split_out["results_dir"]
    rows, cols = read_tsv(os.path.join(res, "metrics_test.tsv"))
    assert cols == ["method", "n"]+evaluation.METRICS
    assert [r["method"] for r in rows] == significance.order_methods(LEXICAL_METHODS)
    qrels = common.load_qrels(toy["qrels"])
    for r in rows:
        run = common.read_run(os.path.join(split_out["runs_dir"], "test", r["method"]+".trec"))
        per_query, means = evaluation.evaluate_run(run, qrels, TEST_QIDS)
        assert int(r["n"]) == len(per_query) == len(TEST_QIDS)
        for m in evaluation.METRICS:
            assert float(r[m]) == pytest.approx(means[m], abs=6e-5), (r["method"], m)
    md = open(os.path.join(res, "metrics_test.md")).read()
    assert "| method | n | P@5 | MAP | nDCG@10 | MRR | R@20 | Acc@1 | CatAcc@1 |" in md
    assert "*" not in md and "†" not in md


def test_run_split_metrics_match_ir_measures(toy, split_out): #ir_measures as an outside check
    res_rows, _ = read_tsv(os.path.join(split_out["results_dir"], "metrics_test.tsv"))
    qrels = {q: QRELS[q] for q in TEST_QIDS}
    measures = {"P@5": P(rel=2) @ 5, "MAP": AP(rel=2), "nDCG@10": nDCG @ 10, "MRR": RR(rel=2),
                "R@20": R(rel=2) @ 20, "Acc@1": P(rel=2) @ 1}
    for r in res_rows:
        run = common.read_run(os.path.join(split_out["runs_dir"], "test", r["method"]+".trec"))
        ir_run = {}
        for q, hits in run.items():
            ir_run[q] = {d: float(10000-i) for i, (d, _) in enumerate(hits)} #score = rank so no tie games
        agg = ir_measures.calc_aggregate(list(measures.values()), qrels, ir_run)
        for name, measure in measures.items():
            assert float(r[name]) == pytest.approx(agg[measure], abs=6e-5), (r["method"], name)


def test_run_split_per_query_and_by_type(toy, split_out):
    res = split_out["results_dir"]
    rows, cols = read_tsv(os.path.join(res, "per_query_test.tsv"))
    assert cols == ["qid", "type", "method"]+evaluation.METRICS+["first_exact_rank"]
    assert len(rows) == len(LEXICAL_METHODS)*len(TEST_QIDS)
    qtype = {q[0]: q[2] for q in QUERIES}
    for r in rows:
        assert r["type"] == qtype[r["qid"]]
        hits = [d for d, _ in split_out["runs"][r["method"]][r["qid"]]]
        exact = []
        for i in range(len(hits)):
            if(QRELS[r["qid"]].get(hits[i], 0) == 2):
                exact.append(i+1)
        assert r["first_exact_rank"] == (str(exact[0]) if exact else "")
        assert float(r["MRR"]) == pytest.approx(1.0/exact[0] if exact else 0.0, abs=6e-5)
        assert float(r["nDCG@10"]) == pytest.approx(ref_ndcg10(hits, QRELS[r["qid"]]), abs=6e-5)
    md = open(os.path.join(res, "metrics_by_type_test.md")).read()
    assert "MRR by query type" in md and "nDCG@10 by query type" in md
    header = "| method | abbrev (n=2) | lay (n=1) | paraphrase (n=1) | neighbor (n=1) | all |" #test split: abbrev q005 q008, lay q009, paraphrase q006, neighbor q007
    assert md.count(header) == 2
    by_q = {(r["method"], r["qid"]): r for r in rows}
    mrr = {q: float(by_q[("bm25", q)]["MRR"]) for q in TEST_QIDS}
    mrr_section = md.split("nDCG@10 by query type")[0]
    line = [l for l in mrr_section.splitlines() if l.startswith("| bm25 |")][0] #bm25 mrr row by hand
    cells = [c.strip() for c in line.strip("|").split("|")]
    want = [(mrr["q005"]+mrr["q008"])/2, mrr["q009"], mrr["q006"], mrr["q007"], sum(mrr.values())/5]
    for cell, w in zip(cells[1:], want):
        assert float(cell) == pytest.approx(w, abs=2e-4)


def test_run_split_expanded_queries_and_info(toy, split_out):
    res = split_out["results_dir"]
    rows, cols = read_tsv(os.path.join(res, "expanded_queries_test.tsv"))
    assert cols == ["qid", "query", "expanded", "matched"]
    by_q = {r["qid"]: r for r in rows}
    assert list(by_q) == TEST_QIDS
    assert by_q["q005"]["matched"] == "aki"
    assert by_q["q005"]["expanded"] == "AKI on chronic renal disease acute kidney failure"
    assert by_q["q008"]["matched"] == "htn"
    assert by_q["q009"]["matched"] == "flare up"
    assert by_q["q007"]["matched"] == "" and by_q["q007"]["expanded"] == "heart failure acute"
    with open(os.path.join(res, "run_info_test.json")) as f:
        info = json.load(f)
    assert info["split"] == "test" and info["n_queries"] == 5
    assert info["methods"] == LEXICAL_METHODS
    assert info["dense"].startswith("skipped")
    for m in LEXICAL_METHODS:
        assert m in info["seconds"] and m in info["params"]
    assert info["params"]["bm25"] == PARAMS["bm25"]
    fb = info["feedback"]
    assert fb["n_shown"] == 10 and fb["alpha"] == 1.0 and fb["beta"] == 0.75 and fb["gamma"] == 0.15 #rocchio from week 5
    assert fb["label"] == "simulated accept/reject feedback from qrels"
    res_qrels = common.load_qrels(os.path.join(split_out["runs_dir"], "test", "residual", "qrels_residual.txt"))
    assert fb["n_residual_queries"] == len(res_qrels)


def test_run_split_writes_nothing_outside(split_out):
    assert sorted(os.listdir(split_out["out"])) == ["results", "runs"] #emb dir never made w/ use_dense off
    assert sorted(os.listdir(split_out["runs_dir"])) == ["test"]


def test_main_without_params_exits(toy, tmp_path):
    with pytest.raises(SystemExit) as e:
        run_all.main(["--split", "test", "--index", toy["index"], "--queries", toy["queries"], "--qrels",
                      toy["qrels"], "--params", str(tmp_path / "nope.json"), "--runs-dir", str(tmp_path / "runs"),
                      "--results-dir", str(tmp_path / "res"), "--no-dense"])
    assert e.value.code not in (0, None)
    assert "run src/tune.py first" in str(e.value.code)
    assert not (tmp_path / "runs").exists()


def test_main_dev_split_end_to_end(toy, tmp_path, capsys):
    params_path = tmp_path / "best_params.json"
    params_path.write_text(json.dumps(PARAMS))
    runs = run_all.main(["--split", "dev", "--index", toy["index"], "--queries", toy["queries"], "--qrels",
                         toy["qrels"], "--params", str(params_path), "--runs-dir", str(tmp_path / "runs"),
                         "--results-dir", str(tmp_path / "res"), "--abbrev", toy["abbrev"], "--codes",
                         toy["codes"], "--embeddings-dir", str(tmp_path / "emb"), "--no-dense"])
    printed = capsys.readouterr().out
    assert "| method | n |" in printed
    assert list(runs) == LEXICAL_METHODS
    for m in LEXICAL_METHODS:
        assert list(runs[m]) == DEV_QIDS
        assert os.path.exists(tmp_path / "runs" / "dev" / f"{m}.trec")
    assert runs["bm25"]["q002"] == [] #q002 has 0 word overlap, empty but still there
    assert [d for d, _ in runs["bm25_expand"]["q002"]][0] == "I10" #high blood pressure -> hypertension finds I10
    for name in ["metrics_dev.tsv", "metrics_dev.md", "per_query_dev.tsv", "metrics_by_type_dev.md",
                 "expanded_queries_dev.tsv", "run_info_dev.json"]:
        assert os.path.exists(tmp_path / "res" / name)
    rows, _ = read_tsv(tmp_path / "res" / "metrics_dev.tsv")
    assert all(int(r["n"]) == 4 for r in rows)


def test_run_split_dense_and_hybrid(toy, tmp_path, monkeypatch): #fake encoder so no model download
    encode = fake_encoder_factory()
    calls = []

    def fake_load_encoder(*args, **kwargs):
        calls.append(1)
        return encode

    monkeypatch.setattr(dense, "load_encoder", fake_load_encoder)
    monkeypatch.setattr(dense, "dense_available", lambda: True)
    emb = tmp_path / "emb"
    runs_dir = tmp_path / "runs"
    res = tmp_path / "res"
    runs = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], PARAMS, str(runs_dir), str(res),
                             toy["abbrev"], codes_file=toy["codes"], embeddings_dir=str(emb), k=1000,
                             use_dense=True)
    assert calls
    assert list(runs) == LEXICAL_METHODS+["dense", "hybrid"]
    assert os.path.exists(runs_dir / "test" / "dense.trec") and os.path.exists(runs_dir / "test" / "hybrid.trec")
    npy, ids = dense.cache_paths(str(emb))
    assert os.path.exists(npy) and os.path.exists(ids) #cache went to the tmp emb dir
    with open(ids) as f:
        assert [line.strip() for line in f if line.strip()] == list(DOCS)

    dense_file = common.read_run(str(runs_dir / "test" / "dense.trec"))
    doc_mat = encode(list(DOCS.values()))
    codes = list(DOCS)
    for q in make_test_queries():
        scores = doc_mat @ encode([q["query"]])[0] #dense = cosine of the fake vecs
        order = sorted(range(len(codes)), key=lambda i: (-float(scores[i]), codes[i]))
        assert [d for d, _ in dense_file[q["qid"]]] == [codes[i] for i in order]
        for (d, s), i in zip(dense_file[q["qid"]], order):
            assert s == pytest.approx(float(scores[i]), abs=1e-5)

    bm25_file = common.read_run(str(runs_dir / "test" / "bm25.trec"))
    hybrid_file = common.read_run(str(runs_dir / "test" / "hybrid.trec"))
    exp = fusion.rrf_runs([bm25_file, dense_file], k=60, depth=1000) #hybrid = rrf of bm25 + dense
    assert set(hybrid_file) == set(exp)
    for qid in TEST_QIDS:
        assert [d for d, _ in hybrid_file[qid]] == [d for d, _ in exp[qid]]
        for (_, s1), (_, s2) in zip(hybrid_file[qid], exp[qid]):
            assert s1 == pytest.approx(s2, abs=1e-6)
    qid = "q007"
    want = {}
    for ranking in [bm25_file[qid], dense_file[qid]]: #rrf by hand for 1 q
        for r, (d, _) in enumerate(ranking, 1):
            want[d] = want.get(d, 0.0)+1.0/(60+r)
    want_order = sorted(want, key=lambda d: (-want[d], d))
    #print("debug 6", want_order[:5])
    assert [d for d, _ in hybrid_file[qid]] == want_order

    with open(res / "run_info_test.json") as f:
        info = json.load(f)
    assert info["dense"] == "ran"
    assert "dense" in info["methods"] and "hybrid" in info["methods"]
    rows, _ = read_tsv(res / "metrics_test.tsv")
    assert [r["method"] for r in rows] == significance.order_methods(LEXICAL_METHODS+["dense", "hybrid"])

    seen_sizes = []

    def counting(texts):
        texts = list(texts)
        seen_sizes.append(len(texts))
        return encode(texts)

    monkeypatch.setattr(dense, "load_encoder", lambda *a, **kw: counting)
    run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], PARAMS, str(runs_dir), str(res),
                      toy["abbrev"], codes_file=toy["codes"], embeddings_dir=str(emb), k=1000, use_dense=True)
    assert seen_sizes and len(DOCS) not in seen_sizes #2nd run reuses cache, encoder only sees queries


def test_run_split_dense_unavailable_skips(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(dense, "dense_available", lambda: False)

    def boom(*a, **kw):
        raise AssertionError("should not load the encoder")

    monkeypatch.setattr(dense, "load_encoder", boom)
    runs = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], PARAMS, str(tmp_path / "runs"),
                             str(tmp_path / "res"), toy["abbrev"], codes_file=toy["codes"],
                             embeddings_dir=str(tmp_path / "emb"), k=1000, use_dense=True)
    assert list(runs) == LEXICAL_METHODS
    assert not os.path.exists(tmp_path / "runs" / "test" / "dense.trec")
    info = json.loads((tmp_path / "res" / "run_info_test.json").read_text())
    assert info["dense"].startswith("skipped")


def test_run_split_k_limits_depth(toy, tmp_path):
    runs = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], PARAMS, str(tmp_path / "runs"),
                             str(tmp_path / "res"), toy["abbrev"], codes_file=toy["codes"],
                             embeddings_dir=str(tmp_path / "emb"), k=3, use_dense=False)
    for m, run in runs.items():
        assert all(len(h) <= 3 for h in run.values()), m
    fb = common.read_run(str(tmp_path / "runs" / "test" / "feedback" / "bm25_rocchio_fb.trec"))
    assert all(len(h) <= 3 for h in fb.values())
