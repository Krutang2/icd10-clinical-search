import math

import pytest

import common
import feedback
from conftest import TOY_DOCS

R2 = 1/math.sqrt(2) #q_hat of heart failure, each term
R3 = 1/math.sqrt(3) #d_hat of any toy doc, each term


@pytest.fixture(scope="module")
def reader(toy_index):
    from pyserini.index.lucene import LuceneIndexReader
    return LuceneIndexReader(toy_index)


@pytest.fixture
def searcher(toy_index):
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher(toy_index)
    s.set_bm25(0.9, 0.4)
    return s


def close_dict(got, want, tol):
    assert set(got) == set(want), (got, want)
    for t in want:
        assert got[t] == pytest.approx(want[t], abs=tol), (t, got[t], want[t])


def toy_idf(df): #bm25 by hand, N=3 and every dl = avgdl = 3 so tf part is 1/1.9
    return math.log(1 + (3 - df + 0.5) / (df + 0.5))


TOY_DF = {"acut": 2, "heart": 2, "failur": 3, "chronic": 1, "kidnei": 1}


def toy_bm25(weights, docid):
    terms = set(common_terms(docid))
    return sum(w*toy_idf(TOY_DF[t])/1.9 for t, w in weights.items() if t in terms)


def common_terms(docid):
    return {"D1": ["acut", "heart", "failur"],
            "D2": ["chronic", "heart", "failur"],
            "D3": ["acut", "kidnei", "failur"]}[docid]


def test_defaults():
    assert feedback.DEFAULTS == {"n_shown": 10, "alpha": 1.0, "beta": 0.75, "gamma": 0.15}


def test_simulate_user_basic():
    assert feedback.simulate_user([("D1", 3.0), ("D2", 2.0), ("D3", 1.0)], {"D2": 2}, n_shown=2) == (["D2"], ["D1"])


def test_simulate_user_grade1_and_grade0_and_order():
    hits = [("A", 5.0), ("B", 4.0), ("C", 3.0), ("D", 2.0), ("E", 1.0)]
    rels = {"E": 2, "C": 1, "B": 0, "A": 2}
    assert feedback.simulate_user(hits, rels, n_shown=4) == (["A", "C"], ["B", "D"]) #E is past n_shown
    assert feedback.simulate_user(hits, rels) == (["A", "C", "E"], ["B", "D"]) #default 10 shows everything
    assert feedback.simulate_user([], rels) == ([], [])
    assert feedback.simulate_user(hits, {}, n_shown=2) == ([], ["A", "B"])


def test_doc_vector(reader):
    assert feedback.doc_vector(reader, "D2") == {"chronic": 1, "heart": 1, "failur": 1}
    assert feedback.doc_vector(reader, "NOT_A_DOC") == {} #reader gives None here


def test_l2_normalize():
    v = {"a": 3, "b": 4}
    out = feedback.l2_normalize(v)
    close_dict(out, {"a": 0.6, "b": 0.8}, 1e-12)
    assert v == {"a": 3, "b": 4}
    assert out is not v
    assert feedback.l2_normalize({}) == {}
    assert feedback.l2_normalize({"a": 0, "b": 0}) == {"a": 0, "b": 0}


def test_rocchio_weights_plan_example(reader):
    got = feedback.rocchio_weights("heart failure", ["D2"], ["D3"], reader)
    want = {"heart": R2 + 0.75*R3, "failur": R2 + 0.6*R3, "chronic": 0.75*R3} #acut/kidnei go negative so dropped
    close_dict(got, want, 1e-9)
    close_dict(got, {"heart": 1.140119, "failur": 1.053517, "chronic": 0.433013}, 1e-5)
    assert "acut" not in got and "kidnei" not in got


def test_rocchio_weights_no_judgments(reader):
    got = feedback.rocchio_weights("heart failure", [], [], reader)
    close_dict(got, {"heart": 0.707107, "failur": 0.707107}, 1e-5)


def test_rocchio_weights_means_and_params(reader):
    got = feedback.rocchio_weights("heart heart failure", ["D1", "D2"], [], reader, alpha=1.0, beta=0.5, gamma=0.15)
    qh = 2/math.sqrt(5) #heart counted twice before normalizing
    qf = 1/math.sqrt(5)
    want = {
        "heart": qh + 0.5*R3,
        "failur": qf + 0.5*R3,
        "acut": 0.5*R3/2, #only D1 has it
        "chronic": 0.5*R3/2,
    }
    close_dict(got, want, 1e-9)

    got = feedback.rocchio_weights("heart failure", [], ["D3"], reader, gamma=1.5) #0.707107 - 1.5*0.57735 < 0
    close_dict(got, {"heart": R2}, 1e-9)

    assert feedback.rocchio_weights("heart failure", [], ["D3"], reader, alpha=0.0) == {}


def test_rocchio_weights_stopword_query(reader):
    assert feedback.rocchio_weights("the of", [], [], reader) == {}
    got = feedback.rocchio_weights("the of", ["D2"], [], reader)
    close_dict(got, {"heart": 0.75*R3, "failur": 0.75*R3, "chronic": 0.75*R3}, 1e-9)


def test_rocchio_weights_all_positive(reader):
    got = feedback.rocchio_weights("acute kidney failure", ["D1"], ["D2", "D3"], reader)
    assert all(w > 0 for w in got.values())


def test_weighted_query_string():
    q = feedback.weighted_query({"heart": 1.0, "failur": 0.5})
    s = q.toString()
    assert "contents:heart" in s and "contents:failur" in s
    assert "^0.5" in s and "^1.0" in s
    assert s.index("contents:failur") < s.index("contents:heart") #sorted order
    assert "+" not in s #should clauses not must
    s2 = feedback.weighted_query({"x": 2.0}, field="other").toString()
    assert "other:x" in s2


def test_feedback_search_plan_numbers(searcher, reader):
    before = searcher.get_similarity().toString()
    hits = feedback.feedback_search(searcher, reader, "heart failure", ["D2"], ["D3"])
    assert [d for d, s in hits] == ["D2", "D1", "D3"]
    want = {"D2": 0.5796, "D1": 0.3561, "D3": 0.0740}
    for d, s in hits:
        assert s == pytest.approx(want[d], abs=2e-4)
    w = {"heart": R2 + 0.75*R3, "failur": R2 + 0.6*R3, "chronic": 0.75*R3}
    for d, s in hits: #same thing from the hand bm25
        assert s == pytest.approx(toy_bm25(w, d), abs=2e-4)
    assert isinstance(hits[0][0], str) and isinstance(hits[0][1], float)
    assert searcher.get_similarity().toString() == before == "BM25(k1=0.9,b=0.4)"
    assert not searcher.is_using_rm3()
    assert not searcher.is_using_rocchio()


def test_feedback_search_no_judgments_matches_plain_bm25_order(searcher, reader):
    plain = common.hits_to_list(searcher.search("heart failure", k=10))
    fb = feedback.feedback_search(searcher, reader, "heart failure", [], [], k=10) #all term weights equal so same order
    assert [d for d, s in fb] == [d for d, s in plain]
    for (d1, s1), (d2, s2) in zip(fb, plain):
        assert s1 == pytest.approx(R2*s2, abs=2e-4)


def test_feedback_search_k_and_empty(searcher, reader):
    assert len(feedback.feedback_search(searcher, reader, "heart failure", ["D2"], ["D3"], k=2)) == 2
    assert feedback.feedback_search(searcher, reader, "the of", [], []) == []


def test_feedback_search_keeps_qld(toy_index, reader):
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher(toy_index)
    s.set_qld(500.0)
    before = s.get_similarity().toString()
    hits = feedback.feedback_search(s, reader, "heart failure", ["D2"], ["D3"])
    assert len(hits) == 3
    assert s.get_similarity().toString() == before


def test_feedback_run(searcher, reader):
    queries = [
        {"qid": "q1", "query": "heart failure", "type": "lay", "split": "dev"},
        {"qid": "q2", "query": "kidney", "type": "lay", "split": "dev"},
        {"qid": "q3", "query": "the of", "type": "lay", "split": "dev"},
        {"qid": "q4", "query": "chronic", "type": "lay", "split": "dev"}, #not in base run
    ]
    base_run = {
        "q1": common.hits_to_list(searcher.search("heart failure", k=10)),
        "q2": common.hits_to_list(searcher.search("kidney", k=10)),
        "q3": [],
    }
    qrels = {"q1": {"D2": 2}, "q2": {"D3": 2, "D1": 1}}
    run = feedback.feedback_run(searcher, reader, queries, base_run, qrels, n_shown=2)
    #print("debug 6", run)
    assert list(run) == ["q1", "q2", "q3", "q4"]
    assert run["q3"] == []
    acc, rej = feedback.simulate_user(base_run["q1"], qrels["q1"], n_shown=2)
    assert run["q1"] == feedback.feedback_search(searcher, reader, "heart failure", acc, rej)
    assert run["q1"][0][0] == "D2"
    assert [d for d, s in run["q4"]] == ["D2"] #no base hits so plain q_hat search
    for hits in run.values():
        assert all(isinstance(d, str) and isinstance(s, float) for d, s in hits)
    assert searcher.get_similarity().toString() == "BM25(k1=0.9,b=0.4)"


def test_feedback_run_round_trips_through_trec(searcher, reader, tmp_path):
    queries = [{"qid": "q1", "query": "heart failure", "type": "lay", "split": "dev"}]
    base_run = {"q1": common.hits_to_list(searcher.search("heart failure", k=10))}
    run = feedback.feedback_run(searcher, reader, queries, base_run, {"q1": {"D2": 2}})
    path = str(tmp_path / "fb.trec")
    common.write_run(run, path, "bm25_rocchio_fb")
    back = common.read_run(path)
    assert [d for d, s in back["q1"]] == [d for d, s in run["q1"]]


def test_seen_and_residual():
    run = {"q1": [("D1", 3), ("D2", 2), ("D3", 1)]}
    seen = feedback.seen_docs(run, n_shown=2)
    assert seen == {"q1": {"D1", "D2"}}
    assert feedback.residual_run(run, seen) == {"q1": [("D3", 1)]}
    assert run == {"q1": [("D1", 3), ("D2", 2), ("D3", 1)]}
    assert feedback.residual_qrels({"q1": {"D2": 2, "D3": 1}}, seen) == {}
    assert feedback.residual_qrels({"q1": {"D3": 2}}, seen) == {"q1": {"D3": 2}}


def test_seen_default_and_empty():
    run = {"q1": [("D%d" % i, 20-i) for i in range(15)], "q2": []}
    seen = feedback.seen_docs(run)
    assert seen["q1"] == {"D%d" % i for i in range(10)}
    assert seen["q2"] == set()


def test_residual_keeps_order_and_unseen_qids():
    seen = {"q1": {"B"}}
    run = {"q1": [("C", 3.0), ("B", 2.0), ("A", 1.0)], "q2": [("B", 5.0)]}
    assert feedback.residual_run(run, seen) == {"q1": [("C", 3.0), ("A", 1.0)], "q2": [("B", 5.0)]}


def test_residual_qrels_more():
    seen = {"q1": {"A"}}
    qrels = {
        "q1": {"A": 2, "B": 2, "C": 1},
        "q2": {"A": 2}, #no seen entry so unchanged
        "q3": {"Z": 1}, #never had a grade 2
    }
    assert feedback.residual_qrels(qrels, seen) == {"q1": {"B": 2, "C": 1}, "q2": {"A": 2}}
    assert qrels["q1"] == {"A": 2, "B": 2, "C": 1}


def test_residual_feedback_does_not_score_seen_docs(searcher, reader):
    queries = [{"qid": "q1", "query": "heart failure", "type": "lay", "split": "dev"}]
    base = {"q1": common.hits_to_list(searcher.search("heart failure", k=10))}
    fb = feedback.feedback_run(searcher, reader, queries, base, {"q1": {"D2": 2}}, n_shown=1)
    seen = feedback.seen_docs(base, n_shown=1)
    for r in (feedback.residual_run(base, seen), feedback.residual_run(fb, seen)):
        assert not ({d for d, s in r["q1"]} & seen["q1"])
        assert len(r["q1"]) == 2


def test_toy_docs_unchanged():
    assert TOY_DOCS == {"D1": "acute heart failure", "D2": "chronic heart failure", "D3": "acute kidney failure"} #hand numbers depend on this


def test_feedback_search_does_not_touch_rm3_setting(toy_index, reader):
    from pyserini.search.lucene import LuceneSearcher
    s = LuceneSearcher(toy_index)
    s.set_bm25(0.9, 0.4)
    s.set_rm3(fb_terms=10, fb_docs=10, original_query_weight=0.5)
    with pytest.raises(NotImplementedError): #pyserini refuses a lucene query obj while rm3 is on
        feedback.feedback_search(s, reader, "heart failure", ["D2"], ["D3"])
    assert s.is_using_rm3()
    assert s.get_similarity().toString() == "BM25(k1=0.9,b=0.4)"
