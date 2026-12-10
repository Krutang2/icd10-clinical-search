import math
import os

import numpy as np
import pytest
import scipy.sparse as sp
from pyserini.search.lucene import LuceneSearcher

import build_index
import common
import lexical
import tfidf
from conftest import TOY_DOCS

LUCENE_TOL = 2e-4 #anserini rounds scores to 4 decimals
TFIDF_TOL = 1e-5

TOY_TERMS = { #porter stem + stopwords, checked vs reader.analyze below
    "D1": ["acut", "heart", "failur"],
    "D2": ["chronic", "heart", "failur"],
    "D3": ["acut", "kidnei", "failur"],
}


def assert_hits(hits, expected, tol):
    assert [d for d, _ in hits] == [d for d, _ in expected], hits
    for (_, got), (_, want) in zip(hits, expected):
        assert got == pytest.approx(want, abs=tol)


def ref_bm25(query_terms, k1, b):
    n = len(TOY_TERMS)
    avgdl = sum(len(t) for t in TOY_TERMS.values()) / n
    scores = {}
    for d, terms in TOY_TERMS.items():
        s = 0.0
        matched = False
        for q in query_terms:
            tf = terms.count(q)
            if(tf == 0):
                continue
            matched = True
            df = sum(1 for t in TOY_TERMS.values() if q in t)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            s += idf * tf / (tf + k1 * (1 - b + b * len(terms) / avgdl))
        if(matched):
            scores[d] = s
        #print("debug 13", d, s)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def ref_ql(query_terms, mu):
    total = sum(len(t) for t in TOY_TERMS.values())
    scores = {}
    for d, terms in TOY_TERMS.items():
        s = 0.0
        matched = False
        for q in query_terms:
            tf = terms.count(q)
            if(tf == 0):
                continue
            matched = True
            cf = sum(t.count(q) for t in TOY_TERMS.values())
            p = (cf + 1) / (total + 1)
            s += max(0.0, math.log(1 + tf / (mu * p)) + math.log(mu / (len(terms) + mu)))
        if(matched):
            scores[d] = s
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def ref_tfidf(query_terms):
    n = len(TOY_TERMS)
    df = {}
    for terms in TOY_TERMS.values():
        for t in set(terms):
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n + 1) / c) for t, c in df.items()}

    def unit(counts):
        w = {t: c * idf[t] for t, c in counts.items() if t in idf}
        norm = math.sqrt(sum(v * v for v in w.values()))
        return {t: v / norm for t, v in w.items()} if norm else {}

    q = unit({t: query_terms.count(t) for t in query_terms})
    out = []
    for d, terms in TOY_TERMS.items():
        dv = unit({t: terms.count(t) for t in terms})
        s = sum(q[t] * dv.get(t, 0.0) for t in q)
        if(s > 0):
            out.append((d, s))
    return sorted(out, key=lambda x: (-x[1], x[0]))


@pytest.fixture(scope="module")
def searcher(toy_index):
    return lexical.open_searcher(toy_index)


@pytest.fixture(scope="module")
def model(toy_index):
    return tfidf.build_tfidf(toy_index)


def test_toy_analyzer_matches_reference(searcher):
    reader = searcher.index_reader
    for d, text in TOY_DOCS.items():
        assert reader.analyze(text) == TOY_TERMS[d]
    assert reader.analyze("chronic heart failure") == ["chronic", "heart", "failur"]


def test_defaults_constant():
    assert lexical.DEFAULTS == {
        "bm25": {"k1": 0.9, "b": 0.4},
        "ql": {"mu": 1000.0},
        "rm3": {"fb_docs": 10, "fb_terms": 10, "original_query_weight": 0.5},
    }


def test_open_searcher_type(searcher):
    assert isinstance(searcher, LuceneSearcher)


def test_configure_returns_searcher_and_defaults(searcher):
    assert lexical.configure(searcher, "bm25") is searcher
    assert searcher.get_similarity().toString() == "BM25(k1=0.9,b=0.4)"
    assert not searcher.is_using_rm3()
    lexical.configure(searcher, "ql")
    assert searcher.get_similarity().toString() == "LM Dirichlet(1000.000000)"
    lexical.configure(searcher, "bm25", {"k1": 1.5}) #missing b comes from defaults
    assert searcher.get_similarity().toString() == "BM25(k1=1.5,b=0.4)"


def test_configure_rm3_turned_off_when_switching(searcher):
    lexical.configure(searcher, "bm25_rm3", {"k1": 0.9, "b": 0.4, "fb_docs": 5, "fb_terms": 7,
                                             "original_query_weight": 0.6})
    assert searcher.is_using_rm3()
    lexical.configure(searcher, "bm25", {"k1": 1.2, "b": 0.75})
    assert not searcher.is_using_rm3() #pyserini gives None here not False
    assert searcher.get_similarity().toString() == "BM25(k1=1.2,b=0.75)"

    lexical.configure(searcher, "ql", {"mu": 10})
    assert searcher.get_similarity().toString() == "LM Dirichlet(10.000000)"
    assert not searcher.is_using_rm3()

    lexical.configure(searcher, "ql_rm3", {"mu": 10, "fb_docs": 3, "fb_terms": 5, "original_query_weight": 0.5})
    assert searcher.is_using_rm3()
    assert searcher.get_similarity().toString() == "LM Dirichlet(10.000000)"
    lexical.configure(searcher, "ql", {"mu": 10})
    assert not searcher.is_using_rm3()
    assert not searcher.is_using_rocchio()


def test_configure_unknown_method(searcher):
    for bad in ["tfidf", "BM25", "", "dense", "bm25_expand"]:
        with pytest.raises(ValueError):
            lexical.configure(searcher, bad)


def test_configure_rocchio_unset(searcher):
    searcher.set_rocchio()
    assert searcher.is_using_rocchio()
    lexical.configure(searcher, "bm25")
    assert not searcher.is_using_rocchio()


class SpySearcher: #records what configure calls so the keywords can be checked
    def __init__(self):
        self.calls = []

    def unset_rm3(self):
        self.calls.append(("unset_rm3",))

    def unset_rocchio(self):
        self.calls.append(("unset_rocchio",))

    def set_bm25(self, *args, **kwargs):
        self.calls.append(("set_bm25", args, kwargs))

    def set_qld(self, *args, **kwargs):
        self.calls.append(("set_qld", args, kwargs))

    def set_rm3(self, *args, **kwargs):
        self.calls.append(("set_rm3", args, kwargs))


def test_configure_call_order_and_keywords():
    spy = SpySearcher()
    lexical.configure(spy, "bm25_rm3", {"k1": "1.2", "b": 0.75, "fb_docs": 5.0, "fb_terms": 20,
                                        "original_query_weight": 0.3})
    names = [c[0] for c in spy.calls]
    assert names[:2] == ["unset_rm3", "unset_rocchio"] or names[:2] == ["unset_rocchio", "unset_rm3"]
    assert names[2:] == ["set_bm25", "set_rm3"]
    _, args, kwargs = spy.calls[2]
    assert args == () and kwargs == {"k1": 1.2, "b": 0.75}
    assert all(isinstance(v, float) for v in kwargs.values())
    _, args, kwargs = spy.calls[3]
    assert args == ()
    assert kwargs == {"fb_terms": 20, "fb_docs": 5, "original_query_weight": 0.3}
    assert isinstance(kwargs["fb_terms"], int) and isinstance(kwargs["fb_docs"], int)
    assert isinstance(kwargs["original_query_weight"], float)

    spy = SpySearcher()
    lexical.configure(spy, "ql_rm3", {"mu": 500})
    assert [c[0] for c in spy.calls][2:] == ["set_qld", "set_rm3"]
    assert spy.calls[2][2] == {"mu": 500.0} and isinstance(spy.calls[2][2]["mu"], float)
    assert spy.calls[3][2] == {"fb_terms": 10, "fb_docs": 10, "original_query_weight": 0.5}

    spy = SpySearcher()
    lexical.configure(spy, "ql")
    assert [c[0] for c in spy.calls][2:] == ["set_qld"]
    assert spy.calls[2][2] == {"mu": 1000.0}


def test_bm25_default_chronic_heart_failure(searcher):
    lexical.configure(searcher, "bm25", {"k1": 0.9, "b": 0.4})
    hits = lexical.search(searcher, "chronic heart failure")
    assert_hits(hits, [("D2", 0.8339), ("D1", 0.3177), ("D3", 0.0703)], LUCENE_TOL)
    assert_hits(hits, ref_bm25(["chronic", "heart", "failur"], 0.9, 0.4), LUCENE_TOL)
    assert all(isinstance(d, str) and isinstance(s, float) for d, s in hits)


def test_bm25_tuned_chronic_heart_failure(searcher):
    lexical.configure(searcher, "bm25", {"k1": 1.2, "b": 0.75})
    hits = lexical.search(searcher, "chronic heart failure")
    assert_hits(hits, [("D2", 0.7202), ("D1", 0.2743), ("D3", 0.0607)], LUCENE_TOL)
    assert_hits(hits, ref_bm25(["chronic", "heart", "failur"], 1.2, 0.75), LUCENE_TOL)


def test_bm25_tie_and_kidney(searcher):
    lexical.configure(searcher, "bm25")
    hits = lexical.search(searcher, "heart failure")
    assert [d for d, _ in hits][:2] == ["D1", "D2"]
    assert hits[0][1] == pytest.approx(0.3177, abs=LUCENE_TOL)
    assert hits[1][1] == pytest.approx(0.3177, abs=LUCENE_TOL)
    assert_hits(lexical.search(searcher, "kidney"), [("D3", 0.5162)], LUCENE_TOL)
    lexical.configure(searcher, "bm25", {"k1": 1.2, "b": 0.75})
    assert_hits(lexical.search(searcher, "kidney"), [("D3", 0.4458)], LUCENE_TOL)
    assert_hits(lexical.search(searcher, "kidney"), ref_bm25(["kidnei"], 1.2, 0.75), LUCENE_TOL)


def test_ql_mu10(searcher):
    lexical.configure(searcher, "ql", {"mu": 10})
    hits = lexical.search(searcher, "chronic heart failure")
    assert_hits(hits, [("D2", 0.1684), ("D1", 0.0253), ("D3", 0.0)], LUCENE_TOL)
    assert_hits(hits, ref_ql(["chronic", "heart", "failur"], 10), LUCENE_TOL)
    assert_hits(lexical.search(searcher, "kidney"), [("D3", 0.1431)], LUCENE_TOL)


def test_ql_default_mu_matches_reference(searcher):
    lexical.configure(searcher, "ql")
    hits = lexical.search(searcher, "acute heart failure")
    assert_hits(hits, ref_ql(["acut", "heart", "failur"], 1000.0), LUCENE_TOL)


def test_search_matches_raw_pyserini(toy_index, searcher):
    ref = LuceneSearcher(toy_index)
    ref.set_bm25(k1=1.2, b=0.75)
    lexical.configure(searcher, "bm25", {"k1": 1.2, "b": 0.75})
    for q in ["acute failure", "heart", "chronic kidney"]:
        want = [(h.docid, h.score) for h in ref.search(q, k=1000)]
        got = lexical.search(searcher, q)
        assert [d for d, _ in got] == [d for d, _ in want]
        assert [s for _, s in got] == pytest.approx([s for _, s in want], abs=1e-9)


def test_search_edge_cases(searcher):
    for method in lexical.METHODS if hasattr(lexical, "METHODS") else ["bm25", "ql", "bm25_rm3", "ql_rm3"]:
        lexical.configure(searcher, method)
        assert lexical.search(searcher, "") == []
        assert lexical.search(searcher, "   \t ") == []
        assert lexical.search(searcher, "the of and") == []
        assert lexical.search(searcher, "zebra") == []
        assert len(lexical.search(searcher, "failure", k=1000)) == 3
        assert len(lexical.search(searcher, "failure", k=2)) == 2
        lexical.search(searcher, 'pain (L) knee?? x 5 days / s/p fall: "bad" +ve heart')


def test_rm3_runs_on_toy(searcher):
    lexical.configure(searcher, "bm25_rm3", {"k1": 0.9, "b": 0.4, "fb_docs": 10, "fb_terms": 10,
                                             "original_query_weight": 0.5})
    hits = lexical.search(searcher, "heart failure")
    assert {d for d, _ in hits} <= set(TOY_DOCS)
    assert len(hits) >= 2
    lexical.configure(searcher, "ql_rm3", {"mu": 10, "fb_docs": 2, "fb_terms": 5, "original_query_weight": 0.7})
    hits = lexical.search(searcher, "chronic heart failure")
    assert hits and hits[0][0] == "D2"


def test_search_all(searcher):
    lexical.configure(searcher, "bm25")
    queries = [{"qid": "a", "query": "the of"}, {"qid": "b", "query": "kidney"},
               {"qid": "c", "query": ""}, {"qid": "0", "query": "heart"}]
    run = lexical.search_all(searcher, queries)
    assert list(run) == ["a", "b", "c", "0"]
    assert run["a"] == [] and run["c"] == []
    assert [d for d, _ in run["b"]] == ["D3"]
    assert run["b"][0][1] == pytest.approx(0.5162, abs=LUCENE_TOL)
    assert [d for d, _ in run["0"]] == ["D1", "D2"]
    assert lexical.search_all(searcher, []) == {}
    run = lexical.search_all(searcher, [{"qid": "x", "query": "failure"}], k=1)
    assert len(run["x"]) == 1


def test_tfidf_model_shape(model):
    assert sorted(model["docids"]) == ["D1", "D2", "D3"]
    assert list(model["vocab"]) == sorted(model["vocab"])
    assert model["vocab"] == {"acut": 0, "chronic": 1, "failur": 2, "heart": 3, "kidnei": 4}
    assert isinstance(model["idf"], np.ndarray)
    assert sp.isspmatrix_csr(model["matrix"]) or isinstance(model["matrix"], sp.csr_array)
    assert model["matrix"].shape == (3, 5)
    want_idf = {"acut": 0.693147, "heart": 0.693147, "failur": 0.287682, "chronic": 1.386294, "kidnei": 1.386294}
    for term, val in want_idf.items():
        assert model["idf"][model["vocab"][term]] == pytest.approx(val, abs=TFIDF_TOL)
    norms = np.sqrt(np.asarray(model["matrix"].multiply(model["matrix"]).sum(axis=1)).ravel())
    assert norms == pytest.approx([1.0, 1.0, 1.0], abs=1e-9)


def test_tfidf_matrix_entries(model):
    row = model["docids"].index("D1")
    dense_row = model["matrix"][row].toarray().ravel()
    v = model["vocab"]
    norm = math.sqrt(2 * math.log(2)**2 + math.log(4/3)**2) #D1 = acut, heart, failur
    assert dense_row[v["acut"]] == pytest.approx(math.log(2) / norm, abs=1e-9)
    assert dense_row[v["failur"]] == pytest.approx(math.log(4 / 3) / norm, abs=1e-9)
    assert dense_row[v["chronic"]] == 0.0 and dense_row[v["kidnei"]] == 0.0


def test_tfidf_query_vector(model):
    q = tfidf.query_vector(model, "heart failure")
    assert set(q) == {"heart", "failur"}
    norm = math.sqrt(math.log(2)**2 + math.log(4/3)**2)
    assert q["heart"] == pytest.approx(math.log(2) / norm, abs=1e-9)
    assert q["failur"] == pytest.approx(math.log(4 / 3) / norm, abs=1e-9)
    q = tfidf.query_vector(model, "heart heart zebra")
    assert q == pytest.approx({"heart": 1.0})
    assert tfidf.query_vector(model, "the of") == {}
    assert tfidf.query_vector(model, "zebra") == {}
    assert tfidf.query_vector(model, "") == {}


def test_tfidf_scores(model):
    assert_hits(tfidf.tfidf_search(model, "heart failure"),
                [("D1", 0.734608), ("D2", 0.476070), ("D3", 0.069956)], TFIDF_TOL)
    assert_hits(tfidf.tfidf_search(model, "chronic heart failure"),
                [("D2", 1.000000), ("D1", 0.349725), ("D3", 0.033304)], TFIDF_TOL)
    assert_hits(tfidf.tfidf_search(model, "kidney"), [("D3", 0.879407)], TFIDF_TOL)
    for q, terms in [("heart failure", ["heart", "failur"]), ("acute heart heart", ["acut", "heart", "heart"]),
                     ("chronic kidney", ["chronic", "kidnei"])]:
        assert_hits(tfidf.tfidf_search(model, q), ref_tfidf(terms), TFIDF_TOL)
    assert tfidf.tfidf_search(model, "the of") == []
    assert tfidf.tfidf_search(model, "zebra") == []
    assert tfidf.tfidf_search(model, "   ") == []
    hits = tfidf.tfidf_search(model, "heart failure")
    assert all(isinstance(d, str) and isinstance(s, float) for d, s in hits)


def test_tfidf_k_and_ties(model):
    assert [d for d, _ in tfidf.tfidf_search(model, "heart failure", k=2)] == ["D1", "D2"]
    assert len(tfidf.tfidf_search(model, "failure", k=1000)) == 3
    hits = tfidf.tfidf_search(model, "failure") #D2 and D3 same norm so they tie -> docid order, D1 smaller norm
    assert [d for d, _ in hits] == ["D1", "D2", "D3"]
    assert hits[1][1] == pytest.approx(hits[2][1], abs=1e-12)


def test_tfidf_search_all(model):
    queries = [{"qid": "a", "query": "the of"}, {"qid": "b", "query": "kidney"}, {"qid": "c", "query": "zebra"}]
    run = tfidf.tfidf_search_all(model, queries)
    assert list(run) == ["a", "b", "c"]
    assert run["a"] == [] and run["c"] == []
    assert_hits(run["b"], [("D3", 0.879407)], TFIDF_TOL)
    run = tfidf.tfidf_search_all(model, [{"qid": "x", "query": "failure"}], k=2)
    assert len(run["x"]) == 2


def test_tfidf_empty_doc(make_index):
    idx = make_index({"A1": "acute heart failure", "A2": "the of and", "A3": "kidney failure"}) #A2 only stopwords -> zero row
    m = tfidf.build_tfidf(idx)
    assert len(m["docids"]) == 3
    row = m["docids"].index("A2")
    assert m["matrix"][row].nnz == 0
    hits = tfidf.tfidf_search(m, "failure")
    assert "A2" not in [d for d, _ in hits]
    assert len(hits) == 2


def test_no_torch_or_dense_import():
    src = os.path.join(common.ROOT, "src")
    for name in ["lexical.py", "tfidf.py", "build_index.py"]:
        with open(os.path.join(src, name)) as f:
            text = f.read()
        assert "import torch" not in text
        assert "import dense" not in text and "from dense" not in text
        assert "transformers" not in text


CMS_LINES = [
    "I10     Essential (primary) hypertension",
    "I214    Non-ST elevation (NSTEMI) myocardial infarction",
    "N179    Acute kidney failure, unspecified",
]


def write_codes(tmp_path, lines):
    path = tmp_path/"codes.txt"
    path.write_text("\n".join(lines)+"\n")
    return str(path)


def test_build_small(tmp_path):
    codes = write_codes(tmp_path, CMS_LINES)
    n = build_index.build(codes, str(tmp_path/"coll"), str(tmp_path/"idx"), threads=1)
    assert n == 3
    s = lexical.configure(lexical.open_searcher(str(tmp_path/"idx")), "bm25")
    assert lexical.search(s, "hypertension")[0][0] == "I10"
    assert lexical.search(s, "kidney")[0][0] == "N179"
    assert build_index.build(codes, str(tmp_path/"coll"), str(tmp_path/"idx"), threads=1) == 3 #no overwrite so it skips the build


def test_build_mismatch_raises(tmp_path, monkeypatch):
    codes = write_codes(tmp_path, CMS_LINES)
    real_load = common.load_codes
    build_index.build(codes, str(tmp_path/"coll"), str(tmp_path/"idx"), threads=1)
    monkeypatch.setattr(common, "build_index", lambda *a, **k: None) #3 doc index, then claim 4 codes
    monkeypatch.setattr(common, "write_collection", lambda *a, **k: 4)
    monkeypatch.setattr(common, "load_codes", lambda path=None: {**real_load(codes), "Z999": "extra"})
    with pytest.raises(RuntimeError):
        build_index.build(codes, str(tmp_path/"coll"), str(tmp_path/"idx"), threads=1)


def test_build_stale_index_raises(tmp_path):
    codes3 = write_codes(tmp_path, CMS_LINES)
    build_index.build(codes3, str(tmp_path/"coll"), str(tmp_path/"idx"), threads=1)
    codes2 = write_codes(tmp_path, CMS_LINES[:2])
    with pytest.raises(RuntimeError):
        build_index.build(codes2, str(tmp_path/"coll"), str(tmp_path/"idx"), threads=1)
    assert build_index.build(codes2, str(tmp_path/"coll"), str(tmp_path/"idx"), threads=1,
                             overwrite=True) == 2


def test_build_main(tmp_path, capsys):
    codes = write_codes(tmp_path, CMS_LINES)
    build_index.main(["--codes", codes, "--collection", str(tmp_path/"coll"), "--index", str(tmp_path/"idx"),
                      "--threads", "1"])
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out.startswith("indexed 3 documents into ")
    assert out.endswith("idx")


@pytest.fixture(scope="module")
def real_index(tmp_path_factory):
    base = tmp_path_factory.mktemp("real")
    n = build_index.build(common.CODES_FILE, str(base/"coll"), str(base/"idx"))
    return n, str(base/"idx")


def test_real_build_count(real_index):
    n, idx = real_index
    assert n == 74719
    assert n == len(common.load_codes())


def test_real_bm25_and_rm3(real_index):
    _, idx = real_index
    s = lexical.open_searcher(idx)
    lexical.configure(s, "bm25")
    assert lexical.search(s, "Non-ST elevation myocardial infarction")[0][0] == "I214"
    assert lexical.search(s, "essential hypertension")[0][0] == "I10"
    hits = lexical.search(s, "displaced fracture of femur")
    #print(hits[:5]) #debug 21
    assert len(hits) == 1000
    scores = [x for _, x in hits]
    assert scores == sorted(scores, reverse=True)
    assert len({d for d, _ in hits}) == 1000
    lexical.configure(s, "bm25_rm3")
    assert len(lexical.search(s, "CHF exacerbation")) == 1000
    lexical.configure(s, "ql_rm3")
    assert len(lexical.search(s, "CHF exacerbation")) == 1000
    lexical.configure(s, "ql")
    assert not s.is_using_rm3()
    assert lexical.search(s, "essential hypertension")[0][0] == "I10"


def test_real_tfidf(real_index):
    _, idx = real_index
    m = tfidf.build_tfidf(idx)
    assert len(m["docids"]) == 74719
    assert m["matrix"].shape[0] == 74719
    assert m["matrix"].shape[1] == len(m["vocab"])
    hits = tfidf.tfidf_search(m, "essential hypertension")
    assert hits[0][0] == "I10"
    assert hits[0][1] == pytest.approx(0.8803, abs=1e-3)
    assert tfidf.tfidf_search(m, "acute kidney failure")[0][0] == "N179"
    hits = tfidf.tfidf_search(m, "displaced fracture of femur")
    assert len(hits) == 1000
    assert all(0 < x <= 1 + 1e-9 for _, x in hits)
    assert hits == sorted(hits, key=lambda x: (-x[1], x[0]))
    assert tfidf.tfidf_search(m, "the of and") == []


def test_real_tfidf_exact_ties_by_docid(real_index):
    _, idx = real_index
    m = tfidf.build_tfidf(idx)
    order = [d for d, _ in tfidf.tfidf_search(m, "acute kidney failure")] #I5021 and I5031 same cosine, systol/diastol same df
    assert order.index("I5021") < order.index("I5031")
