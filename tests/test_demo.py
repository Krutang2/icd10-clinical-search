import builtins
import os
import re

import numpy as np
import pytest
from pyserini.search.lucene import LuceneSearcher

import common
import demo
import dense

COL = 10

TOY_CODES = { #real fy2026 codes from the cms file
    "I10": "Essential (primary) hypertension",
    "I110": "Hypertensive heart disease with heart failure",
    "I219": "Acute myocardial infarction, unspecified",
    "I509": "Heart failure, unspecified",
}


def write_codes_file(path, codes):
    with open(path, "w", encoding="latin-1") as f: #cms format, code padded to 8 then desc
        for code, desc in codes.items():
            f.write(code.ljust(8) + desc + "\n")
    return str(path)


def write_abbrev_file(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("term\texpansion\n")
        for term, exp in rows:
            f.write(f"{term}\t{exp}\n")
    return str(path)


@pytest.fixture
def toy_setup(tmp_path, make_index):
    index_dir = make_index(TOY_CODES)
    codes_file = write_codes_file(tmp_path / "codes.txt", TOY_CODES)
    abbrev_file = write_abbrev_file(tmp_path / "abbrev.tsv", [("heart attack", "myocardial infarction"),
                                                              ("htn", "hypertension")])
    params_file = str(tmp_path / "no_such_dir" / "best_params.json")
    emb_dir = str(tmp_path / "emb_empty")
    os.makedirs(emb_dir)
    return {"index": index_dir, "codes": codes_file, "abbrev": abbrev_file, "params": params_file,
            "emb": emb_dir, "tmp": tmp_path}


def base_args(s):
    return ["--index", s["index"], "--codes", s["codes"], "--params", s["params"], "--abbrev", s["abbrev"],
            "--embeddings-dir", s["emb"]]


def parse_table(text):
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("rank"))
    header = lines[start]
    starts = [m.start() for m in re.finditer(r"\S+", header)][1:] #col starts from the header, some cols are wider
    names = [header[a:b].strip() for a, b in zip(starts, starts[1:] + [len(header)])]
    bounds = list(zip(starts, starts[1:] + [None]))
    rows = []
    i = start + 1
    while(i < len(lines) and lines[i].strip() != ""):
        rows.append(lines[i])
        i += 1
    cols = {name: [] for name in names}
    for row in rows:
        for (a, b), name in zip(bounds, names):
            cols[name].append(row[a:b].strip())
    legend = []
    assert lines[i] == ""
    assert lines[i + 1] == "codes shown:"
    i += 2
    while(i<len(lines) and lines[i].startswith("  ")):
        legend.append(lines[i])
        i += 1
    return header, names, rows, cols, legend


def test_format_side_by_side_plan_example():
    results = {"bm25": [("I214", 3.0), ("I219", 2.0)], "tfidf": [("I219", 0.9)]}
    codes = {"I214": "Non-ST elevation (NSTEMI) myocardial infarction",
             "I219": "Acute myocardial infarction, unspecified"}
    out = demo.format_side_by_side(results, codes, k=2)
    lines = out.split("\n")

    assert lines[0].rstrip() == "rank      BM25      TF-IDF" #worked out by hand, 10 wide cols
    assert lines[0].index("BM25") < lines[0].index("TF-IDF")
    assert lines[1].rstrip() == "1         I21.4     I21.9"
    assert lines[2].rstrip() == "2         I21.9     -"
    assert lines[3] == ""
    assert lines[4] == "codes shown:"
    assert lines[5] == "  I21.4     Non-ST elevation (NSTEMI) myocardial infarction"
    assert lines[6] == "  I21.9     Acute myocardial infarction, unspecified"
    assert len(lines) == 7
    assert out.count("I21.4     Non-ST") == 1 and out.count("I21.9     Acute") == 1


def test_format_side_by_side_column_positions():
    results = {"bm25": [("I214", 3.0), ("I219", 2.0)], "tfidf": [("I219", 0.9)]}
    codes = {"I214": "x", "I219": "y"}
    header, names, rows, cols, legend = parse_table(demo.format_side_by_side(results, codes, k=2))
    assert names == ["BM25", "TF-IDF"]
    assert cols["BM25"] == ["I21.4", "I21.9"]
    assert cols["TF-IDF"] == ["I21.9", "-"]
    assert [r[:COL].strip() for r in rows] == ["1", "2"]


def test_format_side_by_side_long_description_cut_to_70():
    long_desc = "Pressure ulcer of unspecified part of left lower back, unstageable plus some more words here"
    assert len(long_desc) > 70
    out = demo.format_side_by_side({"bm25": [("L89159", 1.0)]}, {"L89159": long_desc}, k=1)
    legend = out.split("codes shown:\n")[1].split("\n")
    assert legend[0] == "  L89.159   " + long_desc[:70]
    assert len(legend[0]) == 2 + 9 + 1 + 70


def test_format_side_by_side_legend_order_rank_major():
    results = {"bm25": [("A", 1), ("B", 1), ("C", 1)],
               "ql": [("D", 1), ("A", 1)],
               "tfidf": [("B", 1), ("E", 1), ("F", 1)]}
    codes = {c: c.lower() for c in "ABCDEF"}
    out = demo.format_side_by_side(results, codes, k=3)
    legend = [line.split()[0] for line in out.split("codes shown:\n")[1].split("\n")]
    assert legend == ["A", "D", "B", "E", "C", "F"] #rank1 A D B, rank2 B A(seen) E, rank3 C F


def test_format_side_by_side_all_display_names_fit_and_k_rows():
    results = {m: [("I10", 1.0)] for m in demo.DISPLAY}
    out = demo.format_side_by_side(results, {"I10": "Essential (primary) hypertension"}, k=3)
    header, names, rows, cols, legend = parse_table(out)
    assert names == [demo.DISPLAY[m] for m in demo.DISPLAY]
    assert len(rows) == 3
    for name in names:
        assert cols[name] == ["I10", "-", "-"]
    assert legend == ["  I10       Essential (primary) hypertension"]


def test_constants_match_plan():
    assert demo.DEFAULT_METHODS == ["tfidf", "bm25", "ql", "bm25_rm3", "bm25_expand", "bm25_enriched",
                                    "bm25_enriched_expand", "dense", "hybrid"]
    assert demo.DISPLAY == {"tfidf": "TF-IDF", "bm25": "BM25", "ql": "QL", "bm25_rm3": "BM25+RM3",
                            "ql_rm3": "QL+RM3", "bm25_expand": "BM25+exp", "ql_expand": "QL+exp",
                            "dense": "SapBERT", "hybrid": "Hybrid",
                            "bm25_enriched": "BM25+enr", "ql_enriched": "QL+enr",
                            "bm25_enriched_expand": "BM25+enr+exp", "tfidf_enriched": "TF-IDF+enr",
                            "ql_enriched_expand": "QL+enr+exp", "hybrid_enriched": "Hybrid+enr"}


def test_main_one_shot_toy(toy_setup, capsys, monkeypatch):
    monkeypatch.setattr(dense, "load_encoder", lambda *a, **kw: pytest.fail("load_encoder called")) #--no-dense never touches dense
    ret = demo.main(["--query", "heart attack", "--k", "3", "--no-dense"] + base_args(toy_setup))
    assert ret is None
    out = capsys.readouterr().out
    lines = out.splitlines()

    assert lines[0] == "untuned defaults: run src/tune.py first"
    assert "dense skipped" not in out #--no-dense is a choice not a missing cache
    assert "note: heart attack" in lines
    assert "expanded: heart attack myocardial infarction" in lines
    assert lines.index("note: heart attack") > 0
    assert lines[lines.index("note: heart attack") + 1] == "expanded: heart attack myocardial infarction"

    header, names, rows, cols, legend = parse_table(out)
    assert names == ["TF-IDF", "BM25", "QL", "BM25+RM3", "BM25+exp"]
    assert "SapBERT" not in out and "Hybrid" not in out
    assert len(rows) == 3

    assert cols["BM25"][0] != "I21.9" #only heart matches => I110 then I509, never the mi code
    assert "I21.9" not in cols["BM25"]
    assert cols["BM25+exp"][0] == "I21.9" #expansion adds myocardial infarction

    shown = []
    for r in range(len(rows)): #rank 1 left to right, then rank 2
        for name in names:
            c = cols[name][r]
            if(c != "-" and c not in shown):
                shown.append(c)
    assert [line.split()[0] for line in legend] == shown
    by_display = {common.format_code(c): d for c, d in TOY_CODES.items()}
    for line in legend:
        code = line.split()[0]
        assert line == "  " + code.ljust(9) + " " + by_display[code]


def test_main_one_shot_matches_reference_pyserini(toy_setup, capsys):
    demo.main(["--query", "heart attack", "--k", "3", "--no-dense", "--methods", "bm25,bm25_expand,ql"]
              + base_args(toy_setup))
    out = capsys.readouterr().out
    header, names, rows, cols, legend = parse_table(out)
    assert names == ["BM25", "BM25+exp", "QL"]

    ref = LuceneSearcher(toy_setup["index"])
    ref.set_bm25(k1=0.9, b=0.4) #plain pyserini at the default 0.9/0.4

    def col_for(query, k=3):
        hits = [common.format_code(h.docid) for h in ref.search(query, k=k)]
        return hits + ["-"] * (k - len(hits))

    assert cols["BM25"] == col_for("heart attack")
    assert cols["BM25+exp"] == col_for("heart attack myocardial infarction")
    assert cols["BM25+exp"][0] == "I21.9"
    ref.set_qld(mu=1000.0)
    assert cols["QL"] == col_for("heart attack")


def test_main_one_shot_no_expansion_line_when_nothing_matches(toy_setup, capsys):
    demo.main(["--query", "heart failure", "--k", "2", "--no-dense"] + base_args(toy_setup))
    out = capsys.readouterr().out
    assert "note: heart failure" in out
    assert "expanded:" not in out


def test_main_tuned_params_used(toy_setup, capsys):
    import json
    params_path = toy_setup["tmp"] / "best_params.json"
    params = {"tuned_on": "dev", "bm25": {"k1": 1.2, "b": 0.75}, "ql": {"mu": 50.0},
              "bm25_rm3": {"k1": 1.5, "b": 0.5, "fb_docs": 2, "fb_terms": 3, "original_query_weight": 0.7},
              "ql_rm3": {"mu": 75.0, "fb_docs": 2, "fb_terms": 3, "original_query_weight": 0.6}}
    params_path.write_text(json.dumps(params))
    methods = ["tfidf", "bm25", "ql", "bm25_rm3", "ql_rm3", "bm25_expand", "ql_expand"]
    state = demo.load_methods(toy_setup["index"], params, methods, False, toy_setup["abbrev"], toy_setup["emb"])
    assert state["notes"] == []
    s = state["searchers"]
    assert s["bm25"].get_similarity().toString() == "BM25(k1=1.2,b=0.75)"
    assert s["bm25_expand"].get_similarity().toString() == "BM25(k1=1.2,b=0.75)"
    assert s["bm25_rm3"].get_similarity().toString() == "BM25(k1=1.5,b=0.5)"
    assert s["ql"].get_similarity().toString() == "LM Dirichlet(50.000000)"
    assert s["ql_expand"].get_similarity().toString() == "LM Dirichlet(50.000000)"
    assert s["ql_rm3"].get_similarity().toString() == "LM Dirichlet(75.000000)"
    assert s["bm25_rm3"].is_using_rm3() and s["ql_rm3"].is_using_rm3()
    assert not s["bm25"].is_using_rm3() and not s["bm25_expand"].is_using_rm3()
    assert not s["ql"].is_using_rm3() and not s["ql_expand"].is_using_rm3()
    assert len({id(v) for v in s.values()}) == len(s) #one searcher each, not shared

    demo.main(["--query", "heart attack", "--k", "2", "--no-dense", "--params", str(params_path),
               "--index", toy_setup["index"], "--codes", toy_setup["codes"], "--abbrev", toy_setup["abbrev"]])
    out = capsys.readouterr().out
    assert "untuned defaults" not in out


def test_untuned_defaults_configure(toy_setup):
    state = demo.load_methods(toy_setup["index"], {}, ["bm25", "ql", "bm25_rm3"], False, toy_setup["abbrev"],
                              toy_setup["emb"])
    assert state["notes"] == ["untuned defaults: run src/tune.py first"]
    assert state["searchers"]["bm25"].get_similarity().toString() == "BM25(k1=0.9,b=0.4)"
    assert state["searchers"]["ql"].get_similarity().toString() == "LM Dirichlet(1000.000000)"
    assert state["searchers"]["bm25_rm3"].is_using_rm3()


def test_search_methods_order_and_k(toy_setup):
    methods = ["ql_expand", "tfidf", "bm25", "ql_rm3"]
    state = demo.load_methods(toy_setup["index"], {}, methods, False, toy_setup["abbrev"], toy_setup["emb"])
    res = demo.search_methods(state, "htn heart", k=2)
    assert list(res) == methods
    for m in methods:
        assert len(res[m]) <= 2
        for docid, score in res[m]:
            assert docid in TOY_CODES and isinstance(score, float)
    assert {d for d, _ in res["ql_expand"]} & {"I10", "I110"} #searches htn heart hypertension


def fake_input(answers):
    it = iter(answers)

    def _input(prompt=""):
        assert prompt == "note> "
        val = next(it)
        if(isinstance(val, BaseException)):
            raise val
        return val
    return _input


def test_interactive_exit(toy_setup, capsys, monkeypatch):
    monkeypatch.setattr(builtins, "input", fake_input(["acute heart failure", "exit"]))
    ret = demo.main(["--no-dense", "--k", "3"] + base_args(toy_setup))
    assert ret is None
    out = capsys.readouterr().out
    assert out.count("codes shown:") == 1
    assert out.count("note: acute heart failure") == 1
    assert out.startswith("untuned defaults: run src/tune.py first")
    header, names, rows, cols, legend = parse_table(out)
    assert cols["BM25"][0] in ("I50.9", "I11.0")


@pytest.mark.parametrize("stop", ["quit", "", "   ", "EXIT", EOFError()])
def test_interactive_stops(toy_setup, capsys, monkeypatch, stop):
    monkeypatch.setattr(builtins, "input", fake_input(["heart failure", "htn", stop, "should not be read"]))
    demo.main(["--no-dense", "--k", "2", "--methods", "bm25,bm25_expand"] + base_args(toy_setup))
    out = capsys.readouterr().out
    assert out.count("codes shown:") == 2
    assert "expanded: htn hypertension" in out


def test_interactive_eof_first(toy_setup, capsys, monkeypatch):
    monkeypatch.setattr(builtins, "input", fake_input([EOFError()]))
    demo.main(["--no-dense"] + base_args(toy_setup))
    out = capsys.readouterr().out
    assert "codes shown:" not in out


def test_dense_skipped_when_cache_missing(toy_setup, capsys, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("load_encoder must not be called without a cache")
    monkeypatch.setattr(dense, "load_encoder", boom)
    monkeypatch.setattr(dense, "load_or_build_doc_embeddings", boom)
    demo.main(["--query", "heart attack", "--k", "3"] + base_args(toy_setup))
    out = capsys.readouterr().out
    assert "dense skipped: run python src/dense.py --build first" in out
    assert "untuned defaults: run src/tune.py first" in out
    header, names, rows, cols, legend = parse_table(out)
    assert names == ["TF-IDF", "BM25", "QL", "BM25+RM3", "BM25+exp"]
    assert os.listdir(toy_setup["emb"]) == [] #nothing written


def test_dense_skipped_when_embeddings_dir_does_not_exist(toy_setup, capsys, monkeypatch):
    monkeypatch.setattr(dense, "load_encoder", lambda *a, **kw: pytest.fail("load_encoder called"))
    missing = str(toy_setup["tmp"] / "nope")
    demo.main(["--query", "heart attack", "--methods", "bm25,hybrid", "--index", toy_setup["index"],
               "--codes", toy_setup["codes"], "--params", toy_setup["params"], "--abbrev", toy_setup["abbrev"],
               "--embeddings-dir", missing])
    out = capsys.readouterr().out
    assert "dense skipped" in out
    assert not os.path.exists(missing)
    header, names, rows, cols, legend = parse_table(out)
    assert names == ["BM25"]


def test_dense_skipped_when_cache_is_stale(toy_setup, capsys, monkeypatch):
    npy, ids = dense.cache_paths(toy_setup["emb"]) #cache for different codes, should skip not re-encode
    np.save(npy, np.ones((2, 4), dtype=np.float32))
    with open(ids, "w") as f:
        f.write("I10\nI509\n")
    monkeypatch.setattr(dense, "load_encoder", lambda *a, **kw: pytest.fail("load_encoder called"))
    demo.main(["--query", "heart attack"] + base_args(toy_setup))
    out = capsys.readouterr().out
    assert "dense skipped" in out


def make_fake_dense_cache(emb_dir):
    docids = list(TOY_CODES)
    matrix = np.array([[0.1, 0.9, 0.0], #I10, query vec is [1,0,0]
                       [0.5, 0.5, 0.0],
                       [0.9, 0.1, 0.0],
                       [0.3, 0.7, 0.0]],
                      dtype=np.float32)
    npy, ids = dense.cache_paths(emb_dir)
    np.save(npy, matrix)
    with open(ids, "w") as f:
        for d in docids:
            f.write(d + "\n")
    return docids, matrix


def test_dense_and_hybrid_with_cache(toy_setup, capsys, monkeypatch):
    make_fake_dense_cache(toy_setup["emb"])
    calls = []

    def fake_encode(texts):
        texts = list(texts)
        calls.append(texts)
        assert len(texts) == 1, "doc embeddings must come from the cache, not be re-encoded"
        return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(dense, "dense_available", lambda: True)
    monkeypatch.setattr(dense, "load_encoder", lambda *a, **kw: fake_encode)

    k = 4
    demo.main(["--query", "heart attack", "--k", str(k), "--methods", "bm25,dense,hybrid"] + base_args(toy_setup))
    out = capsys.readouterr().out
    assert "dense skipped" not in out
    header, names, rows, cols, legend = parse_table(out)
    assert names == ["BM25", "SapBERT", "Hybrid"]

    assert cols["SapBERT"] == ["I21.9", "I11.0", "I50.9", "I10"] #by hand 0.9, 0.5, 0.3, 0.1

    ref = LuceneSearcher(toy_setup["index"])
    ref.set_bm25(k1=0.9, b=0.4)
    bm25 = [h.docid for h in ref.search("heart attack", k=1000)]
    assert cols["BM25"][:len(bm25)] == [common.format_code(d) for d in bm25]
    dense_rank = ["I219", "I110", "I509", "I10"]
    fused = {}
    for ranking in (bm25, dense_rank): #rrf by hand k=60
        for r, d in enumerate(ranking, 1):
            fused[d] = fused.get(d, 0.0) + 1.0 / (60 + r)
    expected = sorted(fused, key=lambda d: (-fused[d], d))[:k]
    assert cols["Hybrid"] == [common.format_code(d) for d in expected] + ["-"] * (k - len(expected))
    assert calls == [["heart attack"]] #query encoded once for dense and hybrid


def test_hybrid_alone_still_uses_bm25(toy_setup, monkeypatch):
    make_fake_dense_cache(toy_setup["emb"])
    monkeypatch.setattr(dense, "dense_available", lambda: True)
    monkeypatch.setattr(dense, "load_encoder",
                        lambda *a, **kw: (lambda texts: np.array([[1.0, 0.0, 0.0]], dtype=np.float32)))
    codes = common.load_codes(toy_setup["codes"])
    state = demo.load_methods(toy_setup["index"], {}, ["hybrid"], True, toy_setup["abbrev"], toy_setup["emb"],
                              codes=codes)
    assert state["notes"] == ["untuned defaults: run src/tune.py first"]
    res = demo.search_methods(state, "heart failure", k=3)
    assert list(res) == ["hybrid"]
    #print(res["hybrid"]) #debug 9
    assert [d for d, _ in res["hybrid"]] == ["I110", "I509", "I219"] #bm25 by hand I110 1.157*idf > I509 1.094*idf, rrf I110 1/61+1/62
    assert res["hybrid"][0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert res["hybrid"][1][1] == pytest.approx(1 / 62 + 1 / 63)
    assert res["hybrid"][2][1] == pytest.approx(1 / 61)
