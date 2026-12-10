import os

import common


def test_load_codes_real_file():
    codes = common.load_codes()
    assert len(codes) == 74719
    assert list(codes)[0] == "A000"
    assert codes["I214"] == "Non-ST elevation (NSTEMI) myocardial infarction"
    assert codes["I10"] == "Essential (primary) hypertension"
    assert "S72001A" in codes


def test_format_code_and_category():
    assert common.format_code("I214") == "I21.4"
    assert common.format_code("I10") == "I10"
    assert common.format_code("S72001A") == "S72.001A"
    assert common.code_category("I21.4") == "I21"
    assert common.code_category("S72001A") == "S72"


def test_qrels_round_trip(tmp_path):
    qrels = {"q002": {"J441": 2, "J449": 1}, "q001": {"I219": 1, "I214": 2}}
    path = str(tmp_path/"qrels.txt")
    common.write_qrels(qrels, path)
    lines = open(path).read().splitlines()
    assert lines[0] == "q001 0 I214 2"
    assert lines[1] == "q001 0 I219 1"
    assert common.load_qrels(path) == qrels


def test_run_round_trip(tmp_path):
    run = {"q1": [("I219", 3.5), ("I214", 2.25)], "q2": [("J441", 1.0)]}
    path = str(tmp_path/"x.trec")
    common.write_run(run, path, "bm25")
    assert open(path).readline() == "q1 Q0 I219 1 3.5 bm25\n"
    assert common.read_run(path) == run


def test_write_run_breaks_ties_so_score_order_matches_rank(tmp_path):
    run = {"q1": [("B", 0.5), ("A", 0.5), ("C", 0.5), ("D", 0.1)]} #trec_eval sorts by score so ties cant reorder the run
    path = str(tmp_path/"t.trec")
    common.write_run(run, path, "x")
    back = common.read_run(path)["q1"]
    #print(back) #debug 3
    assert [d for d, _ in back] == ["B", "A", "C", "D"]
    scores = [s for _, s in back]
    assert all(a > b for a, b in zip(scores, scores[1:]))
    import numpy
    run2 = {"q1": [("Y", 44.0685997), ("Z", 44.06859969), ("X", 44.0685996)]}
    common.write_run(run2, path, "x")
    s32 = [numpy.float32(s) for _, s in common.read_run(path)["q1"]]
    assert all(a > b for a, b in zip(s32, s32[1:]))
    by_score = sorted(back, key=lambda x: (-x[1], x[0]))
    assert [d for d, _ in by_score] == ["B", "A", "C", "D"]


def test_load_queries_quotes_and_split(tmp_path):
    path = tmp_path/"q.tsv"
    path.write_text("qid\tquery\ttype\tsplit\n"
                    "q001\tpt says \"chest hurts\"\tlay\tdev\n"
                    "q002\tCHF exac\tabbrev\ttest\n")
    rows = common.load_queries(str(path))
    assert rows[0]["query"] == 'pt says "chest hurts"'
    assert [r["qid"] for r in common.load_queries(str(path), split="test")] == ["q002"]
    assert len(common.load_queries(str(path), split="all")) == 2


def test_toy_index_builds(toy_index):
    from pyserini.index.lucene import LuceneIndexReader
    reader = LuceneIndexReader(toy_index)
    assert reader.stats()["documents"] == 3
    assert reader.get_document_vector("D2") == {"chronic": 1, "heart": 1, "failur": 1}
    assert os.path.isdir(toy_index)


def test_markdown_table():
    md = common.markdown_table([{"method": "bm25", "MAP": 0.5}], ["method", "MAP"])
    assert md == "| method | MAP |\n|---|---|\n| bm25 | 0.5000 |\n"
