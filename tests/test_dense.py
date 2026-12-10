import ast
import os
import subprocess
import sys

import numpy as np
import pytest

import common
import dense
import fusion


def make_fake_encode(): #letter counts a-z, l2 normalized, so no model needed
    calls = []

    def encode(texts):
        texts = list(texts)
        calls.append(texts)
        out = np.zeros((len(texts), 26), dtype=np.float32)
        for i, text in enumerate(texts):
            for ch in text.lower():
                if("a" <= ch <= "z"):
                    out[i, ord(ch)-ord("a")] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out/norms

    return encode, calls


SMALL_CODES = {
    "I10": "Essential (primary) hypertension",
    "I214": "Non-ST elevation (NSTEMI) myocardial infarction",
    "J449": "Chronic obstructive pulmonary disease, unspecified",
}


def test_dense_search_plan_example():
    q = np.array([1.0, 0.0])
    docids = ["A", "B", "C"]
    m = np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    res = dense.dense_search(q, docids, m, k=2)
    assert [d for d, _ in res] == ["A", "B"]
    assert res[0][1] == pytest.approx(1.0, abs=1e-6)
    assert res[1][1] == pytest.approx(0.6, abs=1e-6)
    assert all(type(s) is float for _, s in res)

    res = dense.dense_search(q, docids, m, k=10)
    assert [d for d, _ in res] == ["A", "B", "C"]
    assert res[2][1] == pytest.approx(0.0, abs=1e-6)

    assert [d for d, _ in dense.dense_search(q, docids, m, k=3)] == ["A", "B", "C"] #k == n gives everything too


def test_dense_search_ties_in_docid_order():
    q = np.array([1.0, 0.0])
    docids = ["Z", "A", "B", "C"] #Z and B tie at 0.6, out of order on purpose
    m = np.array([[0.6, 0.8], [1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32)
    res = dense.dense_search(q, docids, m, k=10)
    assert [d for d, _ in res] == ["A", "B", "Z", "C"]
    res = dense.dense_search(q, docids, m, k=2)
    assert [d for d, _ in res] == ["A", "B"] #tie at the cutoff keeps B not Z


def test_dense_search_tie_at_cutoff_many():
    docids = ["d%02d" % i for i in range(30)]
    scores = np.array([0.5]*30, dtype=np.float32)
    scores[[3, 17]] = 0.9
    m = np.stack([scores, np.zeros(30, dtype=np.float32)], axis=1)
    res = dense.dense_search(np.array([1.0, 0.0]), docids[::-1], m[::-1], k=5) #argpartition alone would pick random ties
    assert [d for d, _ in res] == ["d03", "d17", "d00", "d01", "d02"]


def test_dense_search_negative_scores_and_random_vs_bruteforce():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(200, 8)).astype(np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    docids = ["c%03d" % i for i in range(200)]
    q = rng.normal(size=8).astype(np.float32)
    q /= np.linalg.norm(q)
    scores = m @ q
    expected = sorted(zip(docids, scores.tolist()), key=lambda x: (-x[1], x[0]))
    for k in [1, 7, 50, 199, 200, 1000]:
        res = dense.dense_search(q, docids, m, k=k)
        #print("debug 5", k, res[:3])
        assert [d for d, _ in res] == [d for d, _ in expected[:k]]
        assert np.allclose([s for _, s in res], [s for _, s in expected[:k]], atol=1e-6)
    res = dense.dense_search(q, docids, m, k=1000)
    assert len(res) == 200
    assert min(s for _, s in res) < 0 #k >= N keeps the negative ones


def test_cache_paths(tmp_path):
    npy, ids = dense.cache_paths(str(tmp_path))
    assert npy == os.path.join(str(tmp_path), "sapbert_icd10cm_2026.npy")
    assert ids == os.path.join(str(tmp_path), "sapbert_icd10cm_2026_ids.txt")
    npy, ids = dense.cache_paths()
    assert os.path.dirname(npy) == common.EMBEDDINGS_DIR
    assert os.path.basename(ids) == "sapbert_icd10cm_2026_ids.txt"


def test_cache_build_then_load(tmp_path):
    encode, calls = make_fake_encode()
    npy, ids = dense.cache_paths(str(tmp_path / "emb" / "sub")) #folder isnt there yet
    docids, m = dense.load_or_build_doc_embeddings(SMALL_CODES, encode, npy, ids)
    assert len(calls) == 1
    assert calls[0] == list(SMALL_CODES.values())
    assert docids == list(SMALL_CODES)
    assert os.path.exists(npy) and os.path.exists(ids)
    assert open(ids).read() == "I10\nI214\nJ449\n"
    assert m.shape == (3, 26)
    assert m.dtype == np.float32
    assert np.allclose(np.load(npy), m)

    docids2, m2 = dense.load_or_build_doc_embeddings(SMALL_CODES, encode, npy, ids)
    assert len(calls) == 1 #2nd call loads, no encode
    assert docids2 == docids
    assert np.allclose(m2, m)
    assert m2.dtype == np.float32


def test_cache_rebuild_when_codes_change(tmp_path):
    encode, calls = make_fake_encode()
    npy, ids = dense.cache_paths(str(tmp_path))
    dense.load_or_build_doc_embeddings(SMALL_CODES, encode, npy, ids)
    assert len(calls) == 1

    more = dict(SMALL_CODES)
    more["E119"] = "Type 2 diabetes mellitus without complications"
    docids, m = dense.load_or_build_doc_embeddings(more, encode, npy, ids)
    assert len(calls) == 2
    assert docids == list(more)
    assert m.shape == (4, 26)
    assert open(ids).read().splitlines() == list(more)

    reordered = {c: more[c] for c in ["J449", "E119", "I10", "I214"]} #same codes diff order
    docids, m = dense.load_or_build_doc_embeddings(reordered, encode, npy, ids)
    assert len(calls) == 3
    assert docids == ["J449", "E119", "I10", "I214"]
    assert open(ids).read().splitlines() == ["J449", "E119", "I10", "I214"]
    assert np.allclose(m[0], encode([reordered["J449"]])[0])

    dense.load_or_build_doc_embeddings(reordered, encode, npy, ids)
    assert len(calls) == 4 #4th is the manual encode above, loader didnt encode


def test_cache_rebuild_flag_and_bad_npy(tmp_path, capsys):
    encode, calls = make_fake_encode()
    npy, ids = dense.cache_paths(str(tmp_path))
    dense.load_or_build_doc_embeddings(SMALL_CODES, encode, npy, ids)
    dense.load_or_build_doc_embeddings(SMALL_CODES, encode, npy, ids, rebuild=True)
    dense.load_or_build_doc_embeddings(SMALL_CODES, encode, npy, ids, rebuild=True)
    assert len(calls) == 3
    out = capsys.readouterr().out
    assert out.count("\n") >= 3

    np.save(npy, np.zeros((2, 26), dtype=np.float32)) #wrong row count, ids still match
    docids, m = dense.load_or_build_doc_embeddings(SMALL_CODES, encode, npy, ids)
    assert len(calls) == 4
    assert m.shape == (3, 26)

    os.remove(ids)
    dense.load_or_build_doc_embeddings(SMALL_CODES, encode, npy, ids)
    assert len(calls) == 5
    assert os.path.exists(ids)


def test_dense_search_all_one_encode_call(tmp_path):
    encode, calls = make_fake_encode()
    npy, ids = dense.cache_paths(str(tmp_path))
    docids, m = dense.load_or_build_doc_embeddings(SMALL_CODES, encode, npy, ids)
    queries = [
        {"qid": "q001", "query": "htn", "type": "abbrev", "split": "dev"},
        {"qid": "q002", "query": "heart attack", "type": "lay", "split": "dev"},
        {"qid": "q003", "query": "copd", "type": "abbrev", "split": "test"},
        {"qid": "q004", "query": "123 !!", "type": "lay", "split": "test"}, #zero vector
    ]
    nB = len(calls)
    run = dense.dense_search_all(queries, encode, docids, m, k=2)
    assert len(calls) == nB+1
    assert calls[-1] == ["htn", "heart attack", "copd", "123 !!"]
    assert list(run) == ["q001", "q002", "q003", "q004"]
    for qid, ranking in run.items():
        assert len(ranking) == 2
    qv = encode(["heart attack"])[0]
    assert run["q002"] == dense.dense_search(qv, docids, m, k=2)
    run = dense.dense_search_all(queries, encode, docids, m)
    assert all(len(r) == 3 for r in run.values())


def test_rrf_by_hand(): #1/(k+rank) summed by hand
    A = [("a", 9.0), ("b", 8.0), ("c", 7.0)]
    B = [("b", 0.3), ("c", 0.2), ("d", 0.1)]
    res = fusion.rrf([A, B], k=60)
    assert [d for d, _ in res] == ["b", "c", "a", "d"]
    expected = {"b": 1/62 + 1/61, "c": 1/63 + 1/62, "a": 1/61, "d": 1/63}
    for d, s in res:
        assert s == pytest.approx(expected[d], abs=1e-12)
    assert round(res[0][1], 6) == 0.032522
    assert round(res[1][1], 6) == 0.032002
    assert round(res[2][1], 6) == 0.016393
    assert round(res[3][1], 6) == 0.015873


def test_rrf_ties_and_depth():
    res = fusion.rrf([[("y", 1)], [("x", 1)]])
    assert [d for d, _ in res] == ["x", "y"]
    assert res[0][1] == pytest.approx(1/61)
    assert res[1][1] == pytest.approx(1/61)

    A = [("a", 1), ("b", 1), ("c", 1)]
    B = [("c", 1), ("d", 1), ("e", 1)]
    res = fusion.rrf([A, B], k=60, depth=2)
    assert [d for d, _ in res] == ["a", "c"]
    assert res[0][1] == pytest.approx(1/61)
    assert res[1][1] == pytest.approx(1/61) #A got cut at depth 2 so c only counts once


def test_rrf_other_k_and_scores_ignored():
    A = [("a", -5.0), ("b", 100.0)]
    res = fusion.rrf([A], k=1)
    assert res == [("a", pytest.approx(1/2)), ("b", pytest.approx(1/3))] #only position matters not score
    assert fusion.rrf([]) == []
    assert fusion.rrf([[], []]) == []


def test_rrf_runs_union_of_qids():
    run1 = {"q2": [("a", 1.0), ("b", 0.5)], "q1": [("c", 3.0)]}
    run2 = {"q1": [("d", 1.0), ("c", 0.5)], "q3": [("e", 1.0)]}
    fused = fusion.rrf_runs([run1, run2], k=60)
    assert list(fused) == ["q2", "q1", "q3"]
    assert [d for d, _ in fused["q2"]] == ["a", "b"]
    assert fused["q2"][0][1] == pytest.approx(1/61)
    assert [d for d, _ in fused["q1"]] == ["c", "d"]
    assert fused["q1"][0][1] == pytest.approx(1/61 + 1/62)
    assert fused["q3"] == [("e", pytest.approx(1/61))]
    fused = fusion.rrf_runs([{"q9": []}, {}])
    assert fused == {"q9": []}


def test_main_build_and_query(tmp_path, monkeypatch, capsys):
    codes_file = tmp_path / "codes.txt"
    lines = ["I10     Essential (primary) hypertension",
             "I214    Non-ST elevation (NSTEMI) myocardial infarction",
             "J449    Chronic obstructive pulmonary disease, unspecified"]
    codes_file.write_text("\n".join(lines)+"\n")
    codes = common.load_codes(str(codes_file))
    assert list(codes) == ["I10", "I214", "J449"]

    encode, calls = make_fake_encode()
    monkeypatch.setattr(dense, "load_encoder", lambda *a, **kw: encode)
    emb = tmp_path / "emb"
    dense.main(["--build", "--codes", str(codes_file), "--embeddings-dir", str(emb)])
    out = capsys.readouterr().out
    assert "(3, 26)" in out
    npy, ids = dense.cache_paths(str(emb))
    assert os.path.exists(npy) and os.path.exists(ids)
    n = len(calls)

    dense.main(["--query", "myocardial infarction", "--k", "2", "--codes", str(codes_file),
                "--embeddings-dir", str(emb)])
    out = capsys.readouterr().out.strip().splitlines()
    assert len(calls) == n+1 #cache loaded so only the query gets encoded
    assert len(out) == 2
    first = out[0].split("\t")
    assert first[0] == "I21.4"
    expected = float(encode(["myocardial infarction"])[0] @ encode([codes["I214"]])[0])
    assert float(first[1]) == pytest.approx(expected, abs=1e-4)
    assert first[2] == codes["I214"]


def test_main_needs_an_action():
    with pytest.raises(SystemExit):
        dense.main([])


def test_no_top_level_torch_import():
    src = open(dense.__file__).read()
    tree = ast.parse(src)
    top = set()
    for node in tree.body:
        if(isinstance(node, ast.Import)):
            top.update(a.name.split(".")[0] for a in node.names)
        elif(isinstance(node, ast.ImportFrom) and node.module):
            top.add(node.module.split(".")[0])
    assert "torch" not in top
    assert "transformers" not in top
    code = ("import sys; sys.path.insert(0, %r); import dense, fusion; "
            "print('torch' in sys.modules, 'transformers' in sys.modules)") % os.path.dirname(dense.__file__) #fresh python shouldnt pull torch in
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False False"


def test_dense_available_and_device():
    assert dense.dense_available() is True
    assert dense.pick_device() in ("mps", "cuda", "cpu")
    assert dense.MODEL_NAME == "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"


@pytest.fixture(scope="module")
def real_encode():
    with pytest.MonkeyPatch.context() as mp: #offline only while this module runs
        mp.setenv("HF_HUB_OFFLINE", "1")
        try:
            enc = dense.load_encoder(batch_size=2)
        except Exception as e:
            pytest.skip("sapbert not loadable offline: %s" % e) #model not cached
        yield enc


def test_real_sapbert_encode(real_encode):
    vecs = real_encode(["heart attack", "myocardial infarction", "fracture of femur"])
    assert vecs.shape == (3, 768)
    assert vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)
    cos_mi = float(vecs[0] @ vecs[1])
    cos_fx = float(vecs[0] @ vecs[2])
    #print(cos_mi, cos_fx) #debug 12
    assert cos_mi > cos_fx
    assert real_encode([]).shape == (0, 768)
    alone = real_encode(["fracture of femur"])
    assert np.allclose(alone[0], vecs[2], atol=1e-3) #batch of 2 vs alone should match


def test_real_sapbert_search_small(real_encode, tmp_path):
    codes = {
        "I214": "Non-ST elevation (NSTEMI) myocardial infarction",
        "S72001A": "Fracture of unspecified part of neck of right femur, initial encounter for closed fracture",
        "J449": "Chronic obstructive pulmonary disease, unspecified",
        "I10": "Essential (primary) hypertension",
    }
    npy, ids = dense.cache_paths(str(tmp_path))
    docids, m = dense.load_or_build_doc_embeddings(codes, real_encode, npy, ids)
    assert m.shape == (4, 768)
    queries = [{"qid": "q1", "query": "heart attack", "type": "lay", "split": "dev"},
               {"qid": "q2", "query": "broken hip bone", "type": "lay", "split": "dev"},
               {"qid": "q3", "query": "high blood pressure", "type": "lay", "split": "dev"}]
    run = dense.dense_search_all(queries, real_encode, docids, m, k=4)
    assert run["q1"][0][0] == "I214"
    assert run["q2"][0][0] == "S72001A"
    assert run["q3"][0][0] == "I10"
