import json
import math
import os

import numpy as np
import pytest
from pyserini.search.lucene import LuceneSearcher
from scipy import stats

import before_after
import common
import demo
import dense
import error_analysis
import evaluation
import run_all
import significance
import tune

OLD_ORDER = ["tfidf", "bm25_default", "bm25", "ql_default", "ql", "bm25_rm3", "ql_rm3", "bm25_expand",
             "ql_expand", "dense", "hybrid", "bm25_residual", "bm25_rocchio_fb_residual", "bm25_rocchio_fb"]
NEW_METHODS = ["tfidf_enriched", "bm25_enriched", "ql_enriched", "bm25_enriched_expand", "ql_enriched_expand",
               "hybrid_enriched"]
LEXICAL_OLD = ["tfidf", "bm25_default", "bm25", "ql_default", "ql", "bm25_rm3", "ql_rm3", "bm25_expand",
               "ql_expand"]

DOCS = {
    "I214": "Non-ST elevation (NSTEMI) myocardial infarction",
    "I219": "Acute myocardial infarction, unspecified",
    "I10": "Essential (primary) hypertension",
    "I110": "Hypertensive heart disease with heart failure",
    "I5021": "Acute systolic (congestive) heart failure",
    "J441": "Chronic obstructive pulmonary disease with (acute) exacerbation",
    "J449": "Chronic obstructive pulmonary disease, unspecified",
    "N179": "Acute kidney failure, unspecified",
    "N184": "Chronic kidney disease, stage 4 (severe)",
    "E119": "Type 2 diabetes mellitus without complications",
    "E1165": "Type 2 diabetes mellitus with hyperglycemia",
    "R0602": "Shortness of breath",
}
TABULAR = dict(DOCS) #tabular: extra text that helps no query
TABULAR["I10"] = DOCS["I10"] + " ; hypertensive vascular"
TABULAR["J441"] = DOCS["J441"] + " ; copd"
FULL = dict(DOCS) #full: lay terms fix q002 and q009
FULL["I10"] = DOCS["I10"] + " ; high blood pressure"
FULL["J441"] = DOCS["J441"] + " ; copd ; lung flare up"

QUERIES = [
    ("q001", "NSTEMI heart attack", "abbrev", "dev"),
    ("q002", "high blood pressure", "lay", "dev"),
    ("q003", "COPD exacerbation", "abbrev", "dev"),
    ("q004", "kidney failure acute", "paraphrase", "dev"),
    ("q005", "AKI on chronic renal disease", "abbrev", "test"),
    ("q006", "type 2 diabetes with high sugar", "paraphrase", "test"),
    ("q007", "heart failure acute", "neighbor", "test"),
    ("q008", "HTN with heart disease", "abbrev", "test"),
    ("q009", "lung flare up", "lay", "test"),
]
QRELS = {
    "q001": {"I214": 2, "I219": 1},
    "q002": {"I10": 2},
    "q003": {"J441": 2, "J449": 1},
    "q004": {"N179": 2},
    "q005": {"N179": 2, "N184": 1},
    "q006": {"E1165": 2, "E119": 1},
    "q007": {"I5021": 2},
    "q008": {"I110": 2, "I10": 1},
    "q009": {"J441": 2, "J449": 1},
}
ABBREVS = [("nstemi", "non-ST elevation myocardial infarction"), ("copd", "chronic obstructive pulmonary disease"), #no high blood pressure entry on purpose
           ("aki", "acute kidney failure"), ("htn", "essential hypertension")]

PARAMS = {
    "tuned_on": "dev",
    "n_queries": 4,
    "objective": "nDCG@10",
    "bm25": {"k1": 1.2, "b": 0.75},
    "ql": {"mu": 10.0},
    "bm25_rm3": {"k1": 1.2, "b": 0.75, "fb_docs": 3, "fb_terms": 5, "original_query_weight": 0.7},
    "ql_rm3": {"mu": 10.0, "fb_docs": 3, "fb_terms": 5, "original_query_weight": 0.3},
    "dev_scores": {"bm25": {"nDCG@10": 0.1, "MRR": 0.2}},
    "best_tier1": "bm25",
}
ENR_PARAMS = {
    "tfidf_enriched": {"variant": "full"},
    "bm25_enriched": {"variant": "full", "k1": 0.9, "b": 0.4},
    "ql_enriched": {"variant": "tabular", "mu": 10.0},
    "bm25_enriched_expand": {"variant": "tabular", "k1": 1.2, "b": 0.75},
    "ql_enriched_expand": {"variant": "full", "mu": 1000.0},
}

SMALL_GRIDS = {
    "bm25": {"k1": [0.9, 1.2], "b": [0.4, 0.75]},
    "ql": {"mu": [10, 1000]},
    "rm3": {"fb_docs": [3], "fb_terms": [5], "original_query_weight": [0.5]},
}


def build(docs, coll, idx):
    common.write_collection(docs, coll)
    common.build_index(coll, idx, overwrite=True)
    return idx


def write_inputs(folder):
    os.makedirs(folder, exist_ok=True)
    qpath = os.path.join(folder, "queries.tsv")
    with open(qpath, "w") as f:
        f.write("qid\tquery\ttype\tsplit\n")
        for row in QUERIES:
            f.write("\t".join(row) + "\n")
    qrels_path = os.path.join(folder, "qrels.txt")
    common.write_qrels(QRELS, qrels_path)
    abbrev_path = os.path.join(folder, "abbreviations.tsv")
    with open(abbrev_path, "w") as f:
        f.write("term\texpansion\n")
        for term, exp in ABBREVS:
            f.write(f"{term}\t{exp}\n")
    codes_path = os.path.join(folder, "codes.txt")
    with open(codes_path, "w") as f:
        for code, desc in DOCS.items():
            f.write(f"{code:<8}{desc}\n")
    return qpath, qrels_path, abbrev_path, codes_path


def dev_queries():
    return [{"qid": q, "query": t, "type": ty, "split": sp} for q, t, ty, sp in QUERIES if sp == "dev"]


def split_test_queries():
    return [{"qid": q, "query": t, "type": ty, "split": sp} for q, t, ty, sp in QUERIES if sp == "test"]


def read_tsv(path):
    with open(path) as f:
        lines = f.read().splitlines()
    cols = lines[0].split("\t")
    return [dict(zip(cols, line.split("\t"))) for line in lines[1:]], cols


def raw_run(index_dir, kind, params, queries, k=1000):
    s = LuceneSearcher(index_dir)
    if(kind == "bm25"):
        s.set_bm25(k1=float(params["k1"]), b=float(params["b"]))
    else:
        s.set_qld(mu=float(params["mu"]))
    run = {}
    for q in queries:
        run[q["qid"]] = [(h.docid, float(h.score)) for h in s.search(q["query"], k=k)]
    s.close()
    #print("debug 6", kind, run)
    return run


def ref_ndcg10(ranked, rels):
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted([g for g in rels.values() if g > 0], reverse=True)[:10]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def fake_encoder(texts):
    import zlib
    texts = list(texts)
    out = np.zeros((len(texts), 32), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, zlib.crc32(w.encode()) % 32] += 1.0
        out[i, 31] += 0.01
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    base = str(tmp_path_factory.mktemp("wiring"))
    idx = build(DOCS, os.path.join(base, "coll"), os.path.join(base, "index"))
    tab = build(TABULAR, os.path.join(base, "coll_tab"), idx + "_enriched_tabular") #enriched idx sit next to the plain one
    full = build(FULL, os.path.join(base, "coll_full"), idx + "_enriched_full")
    qpath, qrels_path, abbrev_path, codes_path = write_inputs(os.path.join(base, "inputs"))
    return {"base": base, "index": idx, "tabular": tab, "full": full, "queries": qpath, "qrels": qrels_path,
            "abbrev": abbrev_path, "codes": codes_path}


@pytest.fixture(scope="module")
def same_toy(tmp_path_factory):
    base = str(tmp_path_factory.mktemp("wiring_same")) #both variants the same -> ties go to tabular
    idx = build(DOCS, os.path.join(base, "coll"), os.path.join(base, "index"))
    build(TABULAR, os.path.join(base, "coll_tab"), idx + "_enriched_tabular")
    build(TABULAR, os.path.join(base, "coll_full"), idx + "_enriched_full")
    return {"index": idx}


def abbrevs_dict(toy):
    import expansion
    return expansion.load_abbreviations(toy["abbrev"])


def test_enriched_dirs_next_to_index(toy):
    d = tune.enriched_dirs(toy["index"])
    assert d == {"tabular": toy["index"] + "_enriched_tabular", "full": toy["index"] + "_enriched_full"}
    assert list(d) == ["tabular", "full"]
    assert tune.available_enriched(d) == d
    assert tune.available_enriched({"tabular": toy["tabular"], "full": os.path.join(toy["base"], "nope")}) == \
        {"tabular": toy["tabular"]}


def test_enriched_dirs_default_index_matches_enrich():
    import enrich
    d = tune.enriched_dirs(common.INDEX_DIR)
    for v in enrich.VARIANTS:
        assert os.path.normpath(d[v]) == os.path.normpath(enrich.enriched_index_dir(v))


def test_tune_enriched_methods_constant():
    assert tune.ENRICHED_METHODS == ["tfidf_enriched", "bm25_enriched", "ql_enriched", "bm25_enriched_expand",
                                     "ql_enriched_expand"]


def test_tune_enriched_picks_full_variant(toy):
    dirs = tune.enriched_dirs(toy["index"]) #q002 only matches I10 in the full docs
    params, scores, rows = tune.tune_enriched(dirs, dev_queries(), QRELS, abbrevs_dict(toy), grids=SMALL_GRIDS)
    #print(params, scores) #debug 1
    assert list(params) == tune.ENRICHED_METHODS
    for m in tune.ENRICHED_METHODS:
        assert params[m]["variant"] == "full", m
    assert params["tfidf_enriched"] == {"variant": "full"}
    for m in ["bm25_enriched", "bm25_enriched_expand"]:
        assert set(params[m]) == {"variant", "k1", "b"}
        assert params[m]["k1"] in [0.9, 1.2] and params[m]["b"] in [0.4, 0.75]
    for m in ["ql_enriched", "ql_enriched_expand"]:
        assert set(params[m]) == {"variant", "mu"}
        assert params[m]["mu"] in [10.0, 1000.0]
    counts = {} #2 variants x grid size
    for r in rows:
        counts[r["method"]] = counts.get(r["method"], 0) + 1
    assert counts == {"tfidf_enriched": 2, "bm25_enriched": 8, "ql_enriched": 4, "bm25_enriched_expand": 8,
                      "ql_enriched_expand": 4}

    dev = dev_queries() #my own ndcg on plain pyserini
    for m, kind in [("bm25_enriched", "bm25"), ("ql_enriched", "ql")]:
        run = raw_run(dirs[params[m]["variant"]], kind, params[m], dev)
        mine = sum(ref_ndcg10([d for d, _ in run[q["qid"]]], QRELS[q["qid"]]) for q in dev) / len(dev)
        assert scores[m]["nDCG@10"] == pytest.approx(mine, abs=1e-6)
        assert all(r["nDCG@10"] <= scores[m]["nDCG@10"] + 1e-12 for r in rows if r["method"] == m)
        tab_best = max(r["nDCG@10"] for r in rows if r["method"] == m and r["variant"] == "tabular") #q002 alone is 0.25 of the dev mean
        assert scores[m]["nDCG@10"] >= tab_best + 0.2


def test_tune_enriched_ties_go_to_tabular(same_toy):
    dirs = tune.enriched_dirs(same_toy["index"])
    params, _, _ = tune.tune_enriched(dirs, dev_queries(), QRELS, {}, grids=SMALL_GRIDS)
    for m in tune.ENRICHED_METHODS:
        assert params[m]["variant"] == "tabular", m


def test_tune_enriched_dev_only(toy):
    dirs = tune.enriched_dirs(toy["index"])
    with pytest.raises(ValueError):
        tune.tune_enriched(dirs, dev_queries() + split_test_queries()[:1], QRELS, {}, grids=SMALL_GRIDS)
    with pytest.raises(ValueError):
        tune.tune_enriched({}, dev_queries(), QRELS, {}, grids=SMALL_GRIDS)


def test_tune_enriched_ignores_test_labels(toy):
    dirs = tune.enriched_dirs(toy["index"])
    p1, s1, _ = tune.tune_enriched(dirs, dev_queries(), QRELS, abbrevs_dict(toy), grids=SMALL_GRIDS)
    weird = dict(QRELS)
    for qid in ["q005", "q006", "q007", "q008", "q009"]:
        weird[qid] = {"R0602": 2}
    p2, s2, _ = tune.tune_enriched(dirs, dev_queries(), weird, abbrevs_dict(toy), grids=SMALL_GRIDS)
    assert p1 == p2 and s1 == s2


def test_add_enriched_keeps_old_keys():
    best = json.loads(json.dumps(PARAMS))
    before = json.dumps(best, indent=2)
    params = {"bm25_enriched": {"variant": "full", "k1": 0.9, "b": 0.4}, "tfidf_enriched": {"variant": "tabular"}}
    scores = {"bm25_enriched": {"nDCG@10": 0.5, "MRR": 0.6}, "tfidf_enriched": {"nDCG@10": 0.3, "MRR": 0.4}}
    tune.add_enriched(best, params, scores)
    old = json.loads(before)
    assert list(best)[:len(old)] == list(old)
    for k in old:
        if(k != "dev_scores"):
            assert json.dumps(best[k]) == json.dumps(old[k])
    assert list(best["dev_scores"])[:1] == ["bm25"]
    assert best["dev_scores"]["bm25"] == old["dev_scores"]["bm25"]
    assert set(list(best)[len(old):]) == {"bm25_enriched", "tfidf_enriched"}
    assert best["dev_scores"]["bm25_enriched"] == {"nDCG@10": 0.5, "MRR": 0.6}


def test_tune_main_enriched_only_keeps_existing_bytes(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "GRIDS", SMALL_GRIDS)
    out = str(tmp_path / "best_params.json")
    old_text = json.dumps(PARAMS, indent=2) + "\n"
    with open(out, "w") as f:
        f.write(old_text)
    res = tmp_path / "res"
    os.makedirs(res)
    tune.main(["--index", toy["index"], "--queries", toy["queries"], "--qrels", toy["qrels"], "--out", out,
               "--results-dir", str(res), "--abbrev", toy["abbrev"], "--enriched-only"])
    with open(out) as f:
        new = json.load(f)
    old = PARAMS
    assert list(new)[:len(old)] == list(old)
    for k in old:
        if(k == "dev_scores"):
            for m in old["dev_scores"]:
                assert json.dumps(new["dev_scores"][m]) == json.dumps(old["dev_scores"][m])
            assert list(new["dev_scores"])[:len(old["dev_scores"])] == list(old["dev_scores"])
        else:
            assert json.dumps(new[k]) == json.dumps(old[k])
    assert new["best_tier1"] == "bm25"
    assert list(new)[len(old):] == tune.ENRICHED_METHODS
    for m in tune.ENRICHED_METHODS:
        assert new[m]["variant"] == "full"
        assert set(new["dev_scores"][m]) == {"nDCG@10", "MRR"}
    new_text = open(out).read()
    for k in ["tuned_on", "n_queries", "objective", "bm25", "ql", "bm25_rm3", "ql_rm3"]:
        chunk = json.dumps({k: old[k]}, indent=2)[2:-2]
        assert chunk in new_text
    assert sorted(os.listdir(res)) == ["tuning_enriched.tsv"] #only tuning_enriched.tsv written
    rows, cols = read_tsv(res / "tuning_enriched.tsv")
    assert cols == ["method", "variant", "k1", "b", "mu"] + evaluation.METRICS
    assert {r["method"] for r in rows} == set(tune.ENRICHED_METHODS)
    assert {r["variant"] for r in rows} == {"tabular", "full"}


def test_tune_main_enriched_only_needs_index(tmp_path, monkeypatch, toy):
    idx = build(DOCS, str(tmp_path / "coll"), str(tmp_path / "lonely")) #no enriched siblings -> clean exit
    out = str(tmp_path / "best_params.json")
    with open(out, "w") as f:
        f.write(json.dumps(PARAMS, indent=2) + "\n")
    before = open(out).read()
    with pytest.raises(SystemExit):
        tune.main(["--index", idx, "--queries", toy["queries"], "--qrels", toy["qrels"], "--out", out,
                   "--results-dir", str(tmp_path / "res"), "--abbrev", toy["abbrev"], "--enriched-only"])
    assert open(out).read() == before


def test_tune_main_plain_run_old_part_unchanged(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "GRIDS", SMALL_GRIDS)
    out = str(tmp_path / "bp.json")
    res = tmp_path / "res"
    os.makedirs(res)
    tune.main(["--index", toy["index"], "--queries", toy["queries"], "--qrels", toy["qrels"], "--out", out,
               "--results-dir", str(res), "--abbrev", toy["abbrev"]])
    with open(out) as f:
        new = json.load(f)
    old, _ = tune.tune(toy["index"], dev_queries(), QRELS, grids=SMALL_GRIDS)
    old = json.loads(json.dumps(old))
    assert list(new)[:len(old)] == list(old)
    assert list(new)[len(old):] == tune.ENRICHED_METHODS
    for k in old:
        if(k != "dev_scores"):
            assert new[k] == old[k]
    for m in old["dev_scores"]:
        assert new["dev_scores"][m] == old["dev_scores"][m]
    assert list(new["dev_scores"])[:len(old["dev_scores"])] == list(old["dev_scores"])
    assert new["best_tier1"] == old["best_tier1"]
    for f in ["tuning_bm25.tsv", "tuning_ql.tsv", "tuning_bm25_rm3.tsv", "tuning_ql_rm3.tsv", "tuning_summary.md",
              "tuning_enriched.tsv"]:
        assert os.path.exists(res / f), f


def test_method_order_appends_enriched_after_old():
    assert significance.METHOD_ORDER[:len(OLD_ORDER)] == OLD_ORDER
    assert significance.METHOD_ORDER[len(OLD_ORDER):] == NEW_METHODS
    mixed = ["hybrid_enriched", "bm25_enriched", "zzz", "bm25", "tfidf_enriched", "tfidf"]
    assert significance.order_methods(mixed) == ["tfidf", "bm25", "tfidf_enriched", "bm25_enriched",
                                                 "hybrid_enriched", "zzz"]


def params_with_enriched():
    p = json.loads(json.dumps(PARAMS))
    p.update(json.loads(json.dumps(ENR_PARAMS)))
    return p


@pytest.fixture(scope="module")
def runs_both(toy, tmp_path_factory):
    out = tmp_path_factory.mktemp("wiring_runs")
    plain = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], PARAMS, str(out / "runs0"),
                              str(out / "res0"), toy["abbrev"], codes_file=toy["codes"],
                              embeddings_dir=str(out / "emb"), use_dense=False, enriched_dirs={})
    enr = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], params_with_enriched(),
                            str(out / "runs1"), str(out / "res1"), toy["abbrev"], codes_file=toy["codes"],
                            embeddings_dir=str(out / "emb"), use_dense=False)
    #print("debug 10", list(plain), list(enr))
    return {"out": out, "plain": plain, "enr": enr}


def test_run_split_enriched_after_old(runs_both):
    assert list(runs_both["plain"]) == LEXICAL_OLD
    assert list(runs_both["enr"]) == LEXICAL_OLD + NEW_METHODS[:-1] #no dense -> no hybrid_enriched
    info = json.loads((runs_both["out"] / "res1" / "run_info_test.json").read_text())
    assert info["methods"] == LEXICAL_OLD + NEW_METHODS[:-1]
    assert "hybrid_enriched" in info["enriched"]
    for m in NEW_METHODS[:-1]:
        assert info["params"][m] == ENR_PARAMS[m]
        assert os.path.exists(runs_both["out"] / "runs1" / "test" / (m + ".trec"))


def test_run_split_old_outputs_identical(runs_both):
    out = runs_both["out"]
    for m in LEXICAL_OLD:
        assert (out / "runs0" / "test" / (m + ".trec")).read_bytes() == \
            (out / "runs1" / "test" / (m + ".trec")).read_bytes(), m
    for sub in ["feedback/bm25_rocchio_fb.trec", "residual/bm25_residual.trec",
                "residual/bm25_rocchio_fb_residual.trec", "residual/qrels_residual.txt"]:
        assert (out / "runs0" / "test" / sub).read_bytes() == (out / "runs1" / "test" / sub).read_bytes()
    l0 = (out / "res0" / "metrics_test.tsv").read_text().splitlines()
    l1 = (out / "res1" / "metrics_test.tsv").read_text().splitlines()
    assert l1[:len(l0)] == l0
    assert [line.split("\t")[0] for line in l1[len(l0):]] == NEW_METHODS[:-1]
    p0 = (out / "res0" / "per_query_test.tsv").read_text().splitlines()
    p1 = (out / "res1" / "per_query_test.tsv").read_text().splitlines()
    assert p1[:len(p0)] == p0
    assert {line.split("\t")[2] for line in p1[len(p0):]} == set(NEW_METHODS[:-1])
    t0 = (out / "res0" / "metrics_by_type_test.md").read_text().splitlines()
    t1 = (out / "res1" / "metrics_by_type_test.md").read_text().splitlines()
    assert set(t0) <= set(t1)
    assert (out / "res0" / "expanded_queries_test.tsv").read_bytes() == \
        (out / "res1" / "expanded_queries_test.tsv").read_bytes()


def test_run_split_enriched_runs_use_variant_and_params(toy, runs_both):
    runs = runs_both["enr"]
    tq = split_test_queries()
    dirs = {"tabular": toy["tabular"], "full": toy["full"]}
    for m, kind in [("bm25_enriched", "bm25"), ("ql_enriched", "ql")]:
        p = ENR_PARAMS[m]
        want = raw_run(dirs[p["variant"]], kind, p, tq)
        for q in tq:
            assert [d for d, _ in runs[m][q["qid"]]] == [d for d, _ in want[q["qid"]]], (m, q["qid"])
    p = ENR_PARAMS["bm25_enriched_expand"] #htn -> essential hypertension by hand
    exp_q = [{"qid": "q008", "query": "HTN with heart disease essential hypertension"}]
    want = raw_run(dirs[p["variant"]], "bm25", p, exp_q)
    assert [d for d, _ in runs["bm25_enriched_expand"]["q008"]] == [d for d, _ in want["q008"]]
    assert runs["bm25_enriched"]["q009"][0][0] == "J441"
    assert runs["tfidf_enriched"]["q009"][0][0] == "J441"


def test_run_split_missing_enriched_index_skips(toy, tmp_path, capsys):
    runs = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], params_with_enriched(),
                             str(tmp_path / "runs"), str(tmp_path / "res"), toy["abbrev"], codes_file=toy["codes"],
                             embeddings_dir=str(tmp_path / "emb"), use_dense=False,
                             enriched_dirs={"tabular": str(tmp_path / "no1"), "full": str(tmp_path / "no2")})
    assert list(runs) == LEXICAL_OLD
    text = capsys.readouterr().out
    assert "note" in text and "enriched" in text
    info = json.loads((tmp_path / "res" / "run_info_test.json").read_text())
    assert info["enriched"].startswith("skipped")
    for m in NEW_METHODS:
        assert not os.path.exists(tmp_path / "runs" / "test" / (m + ".trec"))


def test_run_split_old_params_file_skips(toy, tmp_path):
    runs = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], PARAMS, str(tmp_path / "runs"), #old params file, no enriched keys
                             str(tmp_path / "res"), toy["abbrev"], codes_file=toy["codes"],
                             embeddings_dir=str(tmp_path / "emb"), use_dense=False)
    assert list(runs) == LEXICAL_OLD


def test_run_split_one_variant_missing(toy, tmp_path):
    runs = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], params_with_enriched(),
                             str(tmp_path / "runs"), str(tmp_path / "res"), toy["abbrev"], codes_file=toy["codes"],
                             embeddings_dir=str(tmp_path / "emb"), use_dense=False,
                             enriched_dirs={"tabular": toy["tabular"], "full": str(tmp_path / "missing")})
    assert list(runs) == LEXICAL_OLD + ["ql_enriched", "bm25_enriched_expand"]


def test_run_split_hybrid_enriched_with_dense(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(dense, "load_encoder", lambda *a, **kw: fake_encoder)
    monkeypatch.setattr(dense, "dense_available", lambda: True)
    runs = run_all.run_split("test", toy["index"], toy["queries"], toy["qrels"], params_with_enriched(),
                             str(tmp_path / "runs"), str(tmp_path / "res"), toy["abbrev"], codes_file=toy["codes"],
                             embeddings_dir=str(tmp_path / "emb"), use_dense=True)
    assert list(runs) == LEXICAL_OLD + ["dense", "hybrid"] + NEW_METHODS
    qid = "q009" #rrf k=60 by hand
    want = {}
    for ranking in [runs["bm25_enriched"][qid], runs["dense"][qid]]:
        for r, (d, _) in enumerate(ranking, 1):
            want[d] = want.get(d, 0.0) + 1.0 / (60 + r)
    got = runs["hybrid_enriched"][qid]
    #print(got[:5], want) #debug 12
    assert [d for d, _ in got] == sorted(want, key=lambda d: (-want[d], d))
    for d, s in got:
        assert s == pytest.approx(want[d], abs=1e-9)
    rows, _ = read_tsv(tmp_path / "res" / "metrics_test.tsv")
    assert [r["method"] for r in rows] == LEXICAL_OLD + ["dense", "hybrid"] + NEW_METHODS


BA_QRELS = {"a1": {"X1": 2}, "a2": {"X2": 2}, "a3": {"X3": 2}, "a4": {"X4": 2}}


def ba_runs():
    before = {"a1": [("X1", 3.0), ("Z", 1.0)], "a2": [("Z", 3.0), ("X2", 2.0)], "a3": [("X3", 3.0)], #before ranks 1,2,1,never; after rank 1
              "a4": [("Z", 3.0)]}
    after = {q: [("X" + q[1], 5.0)] for q in BA_QRELS}
    return before, after


def test_before_after_pairs_constant():
    assert before_after.PAIRS == [("tfidf", "tfidf_enriched"), ("bm25", "bm25_enriched"), ("ql", "ql_enriched"),
                                  ("bm25_expand", "bm25_enriched_expand"), ("ql_expand", "ql_enriched_expand"),
                                  ("hybrid", "hybrid_enriched")]


def test_before_after_hand_numbers():
    before, after = ba_runs()
    runs = {"bm25": before, "bm25_enriched": after, "ql": before, "ql_enriched": before}
    qids = ["a1", "a2", "a3", "a4"]
    rows, missing = before_after.compare_pairs(runs, BA_QRELS, qids)
    assert missing == ["tfidf -> tfidf_enriched", "bm25_expand -> bm25_enriched_expand",
                       "ql_expand -> ql_enriched_expand", "hybrid -> hybrid_enriched"]
    by = {(r["before"], r["metric"]): r for r in rows}
    assert len(rows) == 2 * len(evaluation.METRICS)
    assert [r["metric"] for r in rows if r["before"] == "bm25"] == evaluation.METRICS

    r = by[("bm25", "MRR")] #mrr before 1,1/2,1,0 -> 0.625
    assert r["after"] == "bm25_enriched" and r["n"] == 4
    assert r["before_mean"] == pytest.approx(0.625)
    assert r["after_mean"] == pytest.approx(1.0)
    assert r["change"] == pytest.approx(0.375)
    sd = math.sqrt(0.6875 / 3) #diffs 0,.5,0,1 -> mean .375, sd sqrt(.6875/3)
    t = 0.375 / (sd / 2)
    assert r["t_p"] == pytest.approx(2 * stats.t.sf(t, 3), rel=1e-9)
    assert r["wilcoxon_p"] == pytest.approx(0.5) #nonzero diffs .5,1 all positive -> exact p = 2*1/4
    assert r["marker"] == ""

    r = by[("bm25", "Acc@1")] #acc@1 before 1,0,1,0 -> 0.5
    assert r["before_mean"] == pytest.approx(0.5) and r["after_mean"] == pytest.approx(1.0)
    t = 0.5 / (math.sqrt(1 / 3) / 2)
    assert r["t_p"] == pytest.approx(2 * stats.t.sf(t, 3), rel=1e-9)

    for m in evaluation.METRICS:
        r = by[("ql", m)]
        assert r["change"] == 0 and r["t_p"] == 1.0 and r["wilcoxon_p"] == 1.0


def test_before_after_significant_marker():
    qrels = {f"b{i}": {f"Y{i}": 2} for i in range(12)} #all diffs 1 -> t undefined, wilcoxon p = 2/2^12
    before = {q: [("Z", 1.0)] for q in qrels}
    after = {q: [(list(qrels[q])[0], 1.0)] for q in qrels}
    rows, _ = before_after.compare_pairs({"tfidf": before, "tfidf_enriched": after}, qrels, list(qrels),
                                         pairs=[("tfidf", "tfidf_enriched")], metrics=["MRR"])
    assert len(rows) == 1
    assert rows[0]["wilcoxon_p"] == pytest.approx(2 / 2 ** 12)
    assert "†" in rows[0]["marker"]


def test_before_after_main_writes_files(tmp_path, capsys):
    before, after = ba_runs()
    runs_dir = tmp_path / "runs" / "test"
    common.write_run(before, str(runs_dir / "bm25.trec"), "bm25")
    common.write_run(after, str(runs_dir / "bm25_enriched.trec"), "bm25_enriched")
    qpath = tmp_path / "q.tsv"
    with open(qpath, "w") as f:
        f.write("qid\tquery\ttype\tsplit\n")
        for q in BA_QRELS:
            f.write(f"{q}\tx\tlay\ttest\n")
        f.write("d1\tx\tlay\tdev\n")
    qrels = dict(BA_QRELS)
    qrels["d1"] = {"X1": 2}
    common.write_qrels(qrels, str(tmp_path / "qrels.txt"))
    res = tmp_path / "res"
    before_after.main(["--split", "test", "--runs-dir", str(runs_dir), "--qrels", str(tmp_path / "qrels.txt"),
                       "--queries", str(qpath), "--results-dir", str(res)])
    rows, cols = read_tsv(res / "enrichment_before_after_test.tsv")
    assert cols[:3] == ["before", "after", "metric"]
    assert {"t_p", "wilcoxon_p"} <= set(cols)
    assert len(rows) == len(evaluation.METRICS)
    mrr = [r for r in rows if r["metric"] == "MRR"][0]
    assert float(mrr["before_mean"]) == pytest.approx(0.625)
    assert float(mrr["after_mean"]) == pytest.approx(1.0)
    assert int(mrr["n"]) == 4 #dev query left out
    md = (res / "enrichment_before_after_test.md").read_text()
    assert "bm25 → bm25_enriched" in md
    assert "0.6250 → 1.0000" in md
    assert md.strip().splitlines()[-1] == before_after.LEGEND
    assert "note: skipping tfidf -> tfidf_enriched" in capsys.readouterr().out
    assert sorted(os.listdir(res)) == ["enrichment_before_after_test.md", "enrichment_before_after_test.tsv"]


def test_before_after_main_no_pairs_exits(tmp_path):
    runs_dir = tmp_path / "runs"
    common.write_run({"a1": [("X1", 1.0)]}, str(runs_dir / "bm25.trec"), "bm25")
    qpath = tmp_path / "q.tsv"
    qpath.write_text("qid\tquery\ttype\tsplit\na1\tx\tlay\ttest\n")
    common.write_qrels({"a1": {"X1": 2}}, str(tmp_path / "qrels.txt"))
    with pytest.raises(SystemExit):
        before_after.main(["--split", "test", "--runs-dir", str(runs_dir), "--qrels", str(tmp_path / "qrels.txt"),
                           "--queries", str(qpath), "--results-dir", str(tmp_path / "res")])
    assert not os.path.exists(tmp_path / "res" / "enrichment_before_after_test.tsv")


def test_fix_table_adds_columns_only(tmp_path):
    qrels = {"e1": {"A": 2}, "e2": {"B": 2}, "e3": {"C": 2}}
    runs_old = {
        "bm25": {"e1": [("Z", 1.0), ("A", 0.5)], "e2": [("Z", 1.0)], "e3": [("Z", 1.0)]},
        "tfidf": {"e1": [("A", 1.0)], "e2": [("Z", 1.0)], "e3": [("Z", 1.0)]},
    }
    runs_new = dict(runs_old)
    runs_new["bm25_enriched"] = {"e1": [("A", 1.0)], "e2": [("B", 1.0)],
                                 "e3": [("Z", 1), ("Y", .9), ("X", .8), ("W", .7), ("C", .6)]}
    runs_new["tfidf_enriched"] = {"e1": [("A", 1.0)], "e2": [("Z", 1.0)], "e3": [("Z", 1.0)]}
    labels = tmp_path / "labels.tsv"
    labels.write_text("qid\tlabel\ne1\tabbrev_lay\ne2\tabbrev_lay\ne3\tmissing_detail\n")
    common.write_qrels(qrels, str(tmp_path / "qrels.txt"))

    outs = {}
    for name, runs in [("old", runs_old), ("new", runs_new)]:
        rd = tmp_path / ("runs_" + name)
        for m, run in runs.items():
            common.write_run(run, str(rd / (m + ".trec")), m)
        error_analysis.main(["table", "--labels", str(labels), "--runs-dir", str(rd), "--qrels",
                             str(tmp_path / "qrels.txt"), "--baseline", "bm25",
                             "--out-md", str(tmp_path / (name + ".md")),
                             "--out-tsv", str(tmp_path / (name + ".tsv"))])
        outs[name] = read_tsv(tmp_path / (name + ".tsv"))
    old_rows, old_cols = outs["old"]
    new_rows, new_cols = outs["new"]
    assert old_cols == ["label", "n", "tfidf@1", "tfidf@5", "bm25@1", "bm25@5"]
    assert new_cols == old_cols + ["tfidf_enriched@1", "tfidf_enriched@5", "bm25_enriched@1", "bm25_enriched@5"]
    for o, n in zip(old_rows, new_rows):
        for c in old_cols:
            assert o[c] == n[c]
    by = {r["label"]: r for r in new_rows} #hand counts, e3 at rank 5 -> @5 only
    assert (by["abbrev_lay"]["bm25_enriched@1"], by["abbrev_lay"]["bm25_enriched@5"]) == ("2", "2")
    assert (by["missing_detail"]["bm25_enriched@1"], by["missing_detail"]["bm25_enriched@5"]) == ("0", "1")
    assert (by["all"]["bm25_enriched@1"], by["all"]["bm25_enriched@5"]) == ("2", "3")
    assert (by["all"]["bm25@1"], by["all"]["bm25@5"]) == ("0", "1")
    md = (tmp_path / "new.md").read_text()
    header = [line for line in md.splitlines() if line.startswith("| Error type")][0]
    assert header == "| Error type | n | tfidf | bm25 | tfidf_enriched | bm25_enriched |"


def test_demo_constants():
    assert demo.DEFAULT_METHODS == ["tfidf", "bm25", "ql", "bm25_rm3", "bm25_expand", "bm25_enriched",
                                    "bm25_enriched_expand", "dense", "hybrid"]
    want = {"bm25_enriched": "BM25+enr", "ql_enriched": "QL+enr", "bm25_enriched_expand": "BM25+enr+exp",
            "tfidf_enriched": "TF-IDF+enr", "ql_enriched_expand": "QL+enr+exp", "hybrid_enriched": "Hybrid+enr"}
    for m, name in want.items():
        assert demo.DISPLAY[m] == name
    old = {"tfidf": "TF-IDF", "bm25": "BM25", "ql": "QL", "bm25_rm3": "BM25+RM3", "ql_rm3": "QL+RM3",
           "bm25_expand": "BM25+exp", "ql_expand": "QL+exp", "dense": "SapBERT", "hybrid": "Hybrid"}
    for m, name in old.items():
        assert demo.DISPLAY[m] == name
    assert len(demo.DISPLAY) == len(old) + len(want)


def test_demo_drops_enriched_when_index_missing(toy, tmp_path):
    p = params_with_enriched()
    methods = ["bm25", "bm25_enriched", "bm25_enriched_expand", "tfidf_enriched"]
    state = demo.load_methods(toy["index"], p, methods, False, toy["abbrev"], str(tmp_path / "emb"),
                              enriched_dirs={"tabular": str(tmp_path / "x"), "full": str(tmp_path / "y")})
    assert state["methods"] == ["bm25"]
    assert demo.ENRICHED_NOTE in state["notes"]


def test_demo_drops_enriched_when_not_tuned(toy, tmp_path):
    state = demo.load_methods(toy["index"], PARAMS, ["bm25", "bm25_enriched"], False, toy["abbrev"],
                              str(tmp_path / "emb"))
    assert state["methods"] == ["bm25"]
    assert demo.ENRICHED_NOTE in state["notes"]


def test_demo_enriched_search(toy, tmp_path):
    p = params_with_enriched()
    methods = ["bm25", "bm25_enriched", "ql_enriched", "tfidf_enriched"]
    state = demo.load_methods(toy["index"], p, methods, False, toy["abbrev"], str(tmp_path / "emb"))
    assert state["methods"] == methods
    assert demo.ENRICHED_NOTE not in state["notes"]
    res = demo.search_methods(state, "lung flare up", k=3)
    want = raw_run(toy["full"], "bm25", ENR_PARAMS["bm25_enriched"], [{"qid": "x", "query": "lung flare up"}], k=3)
    assert [d for d, _ in res["bm25_enriched"]] == [d for d, _ in want["x"]]
    assert res["bm25_enriched"][0][0] == "J441"
    assert res["tfidf_enriched"][0][0] == "J441"
    assert all(d != "J441" for d, _ in res["ql_enriched"]) #ql_enriched is on tabular, no flare there


def test_demo_main_without_enriched_prints_note(tmp_path, capsys, make_index):
    idx = make_index({"I10": "Essential (primary) hypertension", "I509": "Heart failure, unspecified"})
    codes = tmp_path / "codes.txt"
    codes.write_text("I10     Essential (primary) hypertension\nI509    Heart failure, unspecified\n")
    abbrev = tmp_path / "ab.tsv"
    abbrev.write_text("term\texpansion\nhtn\thypertension\n")
    params = tmp_path / "bp.json"
    params.write_text(json.dumps(params_with_enriched()))
    demo.main(["--query", "hypertension", "--index", idx, "--codes", str(codes), "--params", str(params),
               "--abbrev", str(abbrev), "--embeddings-dir", str(tmp_path / "emb"), "--no-dense",
               "--methods", "bm25,bm25_enriched,bm25_enriched_expand"])
    out = capsys.readouterr().out
    assert demo.ENRICHED_NOTE in out
    header = [line for line in out.splitlines() if line.startswith("rank")][0]
    assert "BM25+enr" not in header and "BM25" in header


def test_demo_side_by_side_long_name_no_runover():
    results = {"bm25_enriched_expand": [("I10", 1.0)], "bm25": [("I509", 1.0)]}
    out = demo.format_side_by_side(results, {"I10": "x", "I509": "y"}, k=1)
    header = out.splitlines()[0]
    assert header.split() == ["rank", "BM25+enr+exp", "BM25"]
    assert "BM25+enr+expBM25" not in header
    out2 = demo.format_side_by_side({"bm25": [("I10", 1.0)], "ql": [("I10", 1.0)]}, {"I10": "x"}, k=1) #old only layout is the fixed 10 char grid
    assert out2.splitlines()[0] == "rank      BM25      QL"


def test_tune_main_enriched_rows_use_same_grids(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "GRIDS", SMALL_GRIDS) #per variant 1+4+2+4+2 = 13, x2 = 26
    out = str(tmp_path / "best_params.json")
    with open(out, "w") as f:
        f.write(json.dumps(PARAMS, indent=2) + "\n")
    res = tmp_path / "res"
    os.makedirs(res)
    tune.main(["--index", toy["index"], "--queries", toy["queries"], "--qrels", toy["qrels"], "--out", out,
               "--results-dir", str(res), "--abbrev", toy["abbrev"], "--enriched-only"])
    rows, _ = read_tsv(res / "tuning_enriched.tsv")
    assert len(rows) == 26
    k1s = {r["k1"] for r in rows if r["method"] == "bm25_enriched"}
    mus = {r["mu"] for r in rows if r["method"] == "ql_enriched_expand"}
    assert {float(x) for x in k1s} == {0.9, 1.2}
    assert {float(x) for x in mus} == {10.0, 1000.0}


def test_before_after_worse_and_missing_query():
    before = {"a1": [("X1", 3.0)], "a2": [("X2", 3.0)], "a3": [("X3", 3.0)], "a4": [("X4", 3.0)]} #a1 lost, a3 drops to rank 2
    after = {"a2": [("X2", 3.0)], "a3": [("Z", 3.0), ("X3", 2.0)], "a4": [("X4", 3.0)]}
    rows, missing = before_after.compare_pairs({"ql": before, "ql_enriched": after}, BA_QRELS,
                                               ["a1", "a2", "a3", "a4"], pairs=[("ql", "ql_enriched")],
                                               metrics=["MRR"])
    assert missing == []
    r = rows[0]
    assert r["n"] == 4
    assert r["before_mean"] == pytest.approx(1.0) #mrr after 0,1,.5,1 -> .625
    assert r["after_mean"] == pytest.approx(0.625)
    assert r["change"] == pytest.approx(-0.375)
    var = (0.625 ** 2 + 0.375 ** 2 + 0.125 ** 2 + 0.375 ** 2) / 3 #sample var by hand
    t = -0.375 / (math.sqrt(var) / 2)
    assert r["t_p"] == pytest.approx(2 * stats.t.sf(abs(t), 3), rel=1e-9)
    assert r["wilcoxon_p"] == pytest.approx(0.5) #nonzero diffs -1,-.5 -> exact p = 2*1/4
    assert r["marker"] == ""
