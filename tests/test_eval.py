import math
import os
import random

import pytest
from scipy import stats

import common
import evaluation
import significance
from evaluation import METRICS

LEGEND = ("* paired t-test p < 0.05; † Wilcoxon signed-rank p < 0.05 (two-sided, each method vs the baseline "
          "on the same queries). P@5, MAP, MRR, R@20 and Acc@1 count only the exact code (grade 2) as relevant; "
          "nDCG@10 uses the graded labels (2 exact, 1 acceptable); CatAcc@1 = top code has the right "
          "3-character category.")

RELS_A = {"I214": 2, "I219": 1, "I2109": 2}
RANKED_A = ["I219", "I214", "E119", "I2109", "J449"]
RELS_B = {"J441": 2, "J449": 1}
RANKED_B = ["J449", "J440", "J441"]


def approx(x):
    return pytest.approx(x, abs=1e-6)


def test_metrics_list():
    assert METRICS == ["P@5", "MAP", "nDCG@10", "MRR", "R@20", "Acc@1", "CatAcc@1"]


def test_example_a_each_function():
    assert evaluation.precision_at_k(RANKED_A, RELS_A) == approx(0.4)
    assert evaluation.average_precision(RANKED_A, RELS_A) == approx(0.5) #exact codes at ranks 2 and 4: (1/2+2/4)/2
    dcg = 1+2/math.log2(3)+2/math.log2(5)
    idcg = 2+2/math.log2(3)+1/2
    assert dcg == approx(3.123213)
    assert idcg == approx(3.761860)
    assert evaluation.ndcg_at_k(RANKED_A, RELS_A) == approx(0.830231)
    assert evaluation.ndcg_at_k(RANKED_A, RELS_A) == approx(dcg/idcg)
    assert evaluation.reciprocal_rank(RANKED_A, RELS_A) == approx(0.5)
    assert evaluation.recall_at_k(RANKED_A, RELS_A) == approx(1.0)
    assert evaluation.exact_acc_at_1(RANKED_A, RELS_A) == 0.0
    assert evaluation.category_acc_at_1(RANKED_A, RELS_A) == 1.0
    assert evaluation.first_rank(RANKED_A, RELS_A) == 2
    assert evaluation.first_rank(RANKED_A, RELS_A, min_grade=1) == 1


def test_example_a_evaluate_query():
    res = evaluation.evaluate_query(RANKED_A, RELS_A)
    assert list(res) == METRICS
    want = {"P@5": 0.4, "MAP": 0.5, "nDCG@10": 0.830231, "MRR": 0.5, "R@20": 1.0, "Acc@1": 0.0, "CatAcc@1": 1.0}
    for m in METRICS:
        assert res[m] == approx(want[m]), m
        assert isinstance(res[m], float), m


def test_example_b():
    res = evaluation.evaluate_query(RANKED_B, RELS_B)
    want = {"P@5": 0.2, "MAP": 1/3, "nDCG@10": 0.760188, "MRR": 1/3, "R@20": 1.0, "Acc@1": 0.0, "CatAcc@1": 1.0}
    assert want["nDCG@10"] == approx(2/(2+1/math.log2(3))) #dcg = 1/log2(2)+2/log2(4) = 2, idcg = 2+1/log2(3)
    for m in METRICS:
        assert res[m] == approx(want[m]), m
    assert evaluation.first_rank(RANKED_B, RELS_B) == 3


def test_evaluate_run_a_plus_b():
    run = {"q1": [(d, 10.0-i) for i, d in enumerate(RANKED_A)],
           "q2": [(d, 10.0-i) for i, d in enumerate(RANKED_B)]}
    qrels = {"q1": RELS_A, "q2": RELS_B}
    per_query, means = evaluation.evaluate_run(run, qrels)
    assert list(per_query) == ["q1", "q2"]
    want = {"P@5": 0.3, "MAP": 0.416667, "nDCG@10": 0.795209, "MRR": 0.416667, "R@20": 1.0, "Acc@1": 0.0,
            "CatAcc@1": 1.0}
    for m in METRICS:
        assert means[m] == approx(want[m]), m


def test_empty_ranking_all_zero():
    res = evaluation.evaluate_query([], RELS_A)
    for m in METRICS:
        assert res[m] == 0.0, m
    assert evaluation.first_rank([], RELS_A) == None


def test_duplicates_count_once():
    rels = {"I214": 2}
    assert evaluation.dedupe(["I214", "I214", "X", "I214", "Y"]) == ["I214", "X", "Y"]
    res = evaluation.evaluate_query(["I214", "I214", "X"], rels)
    assert res["P@5"] == approx(0.2)
    assert res["MAP"] == approx(1.0)
    assert res["R@20"] == approx(1.0)
    assert res["nDCG@10"] == approx(1.0)
    res2 = evaluation.evaluate_query(["X", "X", "I214"], rels)
    assert res2["MRR"] == approx(0.5) #dup gets removed before ranking


def test_exact_at_rank_21():
    ranked = [f"Z{i:02d}" for i in range(20)]+["I214"]
    rels = {"I214": 2}
    res = evaluation.evaluate_query(ranked, rels)
    assert res["R@20"] == 0.0
    assert res["MRR"] == approx(1/21)
    assert res["MAP"] == approx(1/21)
    assert res["P@5"] == 0.0
    assert res["nDCG@10"] == 0.0


def test_precision_always_divides_by_5():
    rels = {"A01": 2, "A02": 2}
    assert evaluation.precision_at_k(["A01"], rels) == approx(0.2)
    assert evaluation.evaluate_query(["A01", "A02"], rels)["P@5"] == approx(0.4)


def test_grade1_not_relevant_for_binary_metrics():
    rels = {"I214": 2, "I213": 1}
    res = evaluation.evaluate_query(["I213"], rels)
    assert res["P@5"] == 0.0
    assert res["MAP"] == 0.0
    assert res["MRR"] == 0.0
    assert res["Acc@1"] == 0.0
    assert res["R@20"] == 0.0
    assert res["nDCG@10"] == approx(1/(2+1/math.log2(3))) #grade 1 at rank 1, idcg = 2+1/log2(3)


def test_missing_qid_counts_as_zero_and_only_grade1_skipped(capsys):
    run = {"q1": [("I214", 3.0)]}
    qrels = {"q1": {"I214": 2}, "q2": {"J441": 2}, "q3": {"E119": 1}, "q4": {"E11": 1}}
    per_query, means = evaluation.evaluate_run(run, qrels)
    assert list(per_query) == ["q1", "q2"]
    for m in METRICS:
        assert per_query["q2"][m] == 0.0
        if(m == "P@5"):
            want = 0.2 #perfect single hit, p@5 = 1/5
        else:
            want=1.0
        assert per_query["q1"][m] == approx(want)
        assert means[m] == approx(want/2)
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if "skipped" in l]
    assert lines == ["skipped 2 queries with no exact code in qrels"]


def test_evaluate_run_qids_order_and_nothing_evaluated(capsys):
    run = {"q1": [("I214", 3.0)], "q2": [("X", 1.0)]}
    qrels = {"q1": {"I214": 2}, "q2": {"J441": 2}}
    per_query, _ = evaluation.evaluate_run(run, qrels, qids=["q2", "q1"])
    assert list(per_query) == ["q2", "q1"]
    assert "skipped" not in capsys.readouterr().out #nothing skipped here
    per_query, means = evaluation.evaluate_run(run, qrels, qids=[])
    assert per_query == {}
    assert means == {m: 0.0 for m in METRICS}
    per_query, means = evaluation.evaluate_run(run, {"q1": {"E11": 1}}, qids=["q1", "q9"]) #q9 not in qrels at all
    assert per_query == {}
    assert means == {m: 0.0 for m in METRICS}
    assert "skipped 2 queries" in capsys.readouterr().out


def test_category_accuracy():
    rels = {"I214": 2}
    assert evaluation.category_acc_at_1(["I213", "I214"], rels) == 1.0
    assert evaluation.category_acc_at_1(["E119", "I214"], rels) == 0.0
    assert evaluation.category_acc_at_1([], rels) == 0.0
    assert evaluation.category_acc_at_1(["E110"], {"I214": 2, "E119": 1}) == 0.0 #only grade 2 sets the category
    assert evaluation.category_acc_at_1(["E110"], {"I214": 2, "E119": 2}) == 1.0
    assert evaluation.exact_acc_at_1(["I214"], rels) == 1.0
    assert evaluation.exact_acc_at_1(["I213"], {"I214": 2, "I213": 1}) == 0.0


def test_ndcg_cutoff_and_ideal_top10():
    rels = {f"A{i:02d}": 2 for i in range(12)}
    ranked = [f"Z{i}" for i in range(10)]+["A00", "A01"]
    assert evaluation.ndcg_at_k(ranked, rels) == 0.0 #hits only at 11 and 12
    assert evaluation.ndcg_at_k(sorted(rels), rels) == approx(1.0) #idcg only uses top 10 grades
    assert evaluation.ndcg_at_k(["A00"], {}) == 0.0


def test_cross_check_ir_measures():
    import ir_measures
    from ir_measures import P, AP, nDCG, RR, R

    rng = random.Random(410)
    pool = [f"C{i:03d}" for i in range(60)]
    qrels = {}
    run = {}
    for q in range(25):
        qid = f"q{q:03d}"
        docs = rng.sample(pool, 8)
        n_exact = rng.randint(1, 3)
        n_ok = rng.randint(0, 3)
        rels = {d: 2 for d in docs[:n_exact]}
        rels.update({d: 1 for d in docs[n_exact:n_exact+n_ok]})
        qrels[qid] = rels
        depth = rng.randint(0, 40)
        ranked = rng.sample(pool, depth)
        run[qid] = [(d, 100.0-i*0.5) for i, d in enumerate(ranked)] #no ties
    per_query, means = evaluation.evaluate_run(run, qrels)
    #print("debug 31", means)

    measures = {"P@5": P(rel=2) @ 5, "MAP": AP(rel=2), "nDCG@10": nDCG @ 10, "MRR": RR(rel=2),
                "R@20": R(rel=2) @ 20, "Acc@1": P(rel=2) @ 1}
    ir_qrels = [ir_measures.Qrel(qid, d, g) for qid, rels in qrels.items() for d, g in rels.items()]
    ir_run = [ir_measures.ScoredDoc(qid, d, s) for qid, hits in run.items() for d, s in hits]
    got = {}
    for m in ir_measures.iter_calc(list(measures.values()), ir_qrels, ir_run):
        got[(m.query_id, str(m.measure))] = m.value
    checked = 0
    for qid in per_query:
        for name, measure in measures.items():
            ref = got.get((qid, str(measure)), 0.0)
            assert per_query[qid][name] == approx(ref), (qid, name)
            checked += 1
    assert checked == 25*6


def test_paired_tests_examples():
    t_p, w_p = significance.paired_tests([0.5, 1.0, 0.0, 0.333, 1.0, 0.25], [1.0, 1.0, 0.5, 0.5, 0.0, 1.0])
    assert t_p == approx(0.575015)
    assert w_p == approx(0.625)
    assert significance.marker(t_p, w_p) == ""

    base = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    other = [0.2, 0.25, 0.5, 0.45, 0.9, 0.65, 0.95, 1.0]
    t_p, w_p = significance.paired_tests(base, other)
    assert t_p == approx(0.007782)
    assert w_p == approx(0.0078125)
    assert significance.marker(t_p, w_p) == "*†"

    assert significance.paired_tests([0.1, 0.5, 1.0], [0.1, 0.5, 1.0]) == (1.0, 1.0)

    t_p, w_p = significance.paired_tests([1, 2, 3], [2, 3, 4])
    assert t_p == approx(0.0)
    assert w_p == approx(0.25)
    assert significance.marker(t_p, w_p) == "*"

    with pytest.raises(ValueError):
        significance.paired_tests([1, 2, 3], [1, 2])


def test_paired_tests_match_scipy_on_random_values():
    rng = random.Random(7)
    for _ in range(5):
        base = [rng.choice([0.0, 0.25, 0.5, 1.0]) for _ in range(30)]
        other = [rng.choice([0.0, 0.25, 0.5, 1.0]) for _ in range(30)]
        t_p, w_p = significance.paired_tests(base, other)
        assert t_p == approx(stats.ttest_rel(other, base).pvalue)
        assert w_p == approx(stats.wilcoxon(other, base).pvalue)


def test_paired_tests_identical_does_not_call_scipy(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("scipy should not be called")
    monkeypatch.setattr(significance.stats, "ttest_rel", boom)
    monkeypatch.setattr(significance.stats, "wilcoxon", boom)
    assert significance.paired_tests([0, 1, 0], [0, 1, 0]) == (1.0, 1.0)
    assert significance.paired_tests([], []) == (1.0, 1.0)


def test_paired_tests_nan_and_wilcoxon_error(monkeypatch):
    class R:
        pvalue = float("nan")

    monkeypatch.setattr(significance.stats, "ttest_rel", lambda a, b: R())

    def raise_value_error(a, b):
        raise ValueError("nope")

    monkeypatch.setattr(significance.stats, "wilcoxon", raise_value_error)
    assert significance.paired_tests([0, 1], [1, 1]) == (1.0, 1.0)


def test_marker_strict():
    assert significance.marker(0.05, 0.05) == ""
    assert significance.marker(0.049, 0.05) == "*"
    assert significance.marker(0.05, 0.049) == "†"
    assert significance.marker(0.01, 0.01) == "*†"
    assert significance.marker(0.2, 0.2, alpha=0.3) == "*†"


def test_order_methods():
    assert significance.order_methods(["hybrid", "zzz", "bm25", "tfidf", "aaa"]) == \
        ["tfidf", "bm25", "hybrid", "aaa", "zzz"]
    assert significance.METHOD_ORDER == ["tfidf", "bm25_default", "bm25", "ql_default", "ql", "bm25_rm3", "ql_rm3",
                                         "bm25_expand", "ql_expand", "dense", "hybrid", "bm25_residual",
                                         "bm25_rocchio_fb_residual", "bm25_rocchio_fb",
                                         "tfidf_enriched", "bm25_enriched", "ql_enriched",
                                         "bm25_enriched_expand", "ql_enriched_expand", "hybrid_enriched"]
    assert significance.order_methods(list(reversed(significance.METHOD_ORDER))) == significance.METHOD_ORDER
    assert significance.order_methods([]) == []


def test_compare_methods_rows_and_alignment():
    base_pq = {"q1": {m: 0.0 for m in METRICS}, "q2": {m: 1.0 for m in METRICS},
               "q3": {m: 0.5 for m in METRICS}}
    other_pq = {"q3": {m: 1.0 for m in METRICS}, "q1": {m: 1.0 for m in METRICS}, #different order, still lined up by qid
                "q2": {m: 1.0 for m in METRICS}}
    rows = significance.compare_methods({"zeta": other_pq, "bm25": base_pq, "tfidf": other_pq}, "bm25")
    assert len(rows) == 2*len(METRICS)
    assert [r["method"] for r in rows] == ["tfidf"]*7+["zeta"]*7
    assert [r["metric"] for r in rows[:7]] == METRICS
    cols = {"method", "metric", "baseline", "base_mean", "method_mean", "diff", "t_p", "wilcoxon_p", "n", "marker"}
    for r in rows:
        assert set(r) == cols
        assert r["baseline"] == "bm25"
        assert r["n"] == 3
        assert r["base_mean"] == approx(0.5)
        assert r["method_mean"] == approx(1.0)
        assert r["diff"] == approx(0.5)
        assert r["t_p"] == approx(stats.ttest_rel([1, 1, 1], [0, 1, 0.5]).pvalue)
        assert r["wilcoxon_p"] == approx(stats.wilcoxon([1, 1, 1], [0, 1, 0.5]).pvalue)
    with pytest.raises(ValueError):
        significance.compare_methods({"tfidf": other_pq}, "bm25")


def test_results_markdown_format():
    means = {"ql": {m: 0.25 for m in METRICS}, "bm25": {m: 0.5 for m in METRICS},
             "tfidf": {m: 0.123456 for m in METRICS}}
    sig = [{"method": "ql", "metric": "MAP", "marker": "*"}, {"method": "tfidf", "metric": "MRR", "marker": "*†"},
           {"method": "bm25", "metric": "MAP", "marker": "*"}]
    md = significance.results_markdown(means, sig, "bm25", 12, "Results on the test split")
    lines = md.splitlines()
    assert lines[0] == "## Results on the test split (n = 12 queries, baseline: bm25)"
    assert lines[1] == ""
    assert lines[2] == "| Method | P@5 | MAP | nDCG@10 | MRR | R@20 | Acc@1 | CatAcc@1 |"
    rows = [l for l in lines[4:] if l.startswith("| ")]
    assert rows[0] == "| tfidf | 0.1235 | 0.1235 | 0.1235 | 0.1235*† | 0.1235 | 0.1235 | 0.1235 |"
    assert rows[1] == "| bm25 (baseline) | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |"
    assert rows[2] == "| ql | 0.2500 | 0.2500* | 0.2500 | 0.2500 | 0.2500 | 0.2500 | 0.2500 |"
    assert LEGEND in lines


def write_queries(path, rows):
    with open(path, "w") as f:
        f.write("qid\tquery\ttype\tsplit\n")
        for qid, split in rows:
            f.write(f"{qid}\tsome \"note\" text\tlay\t{split}\n")


def make_cli_files(tmp_path):
    queries = tmp_path / "queries.tsv"
    write_queries(queries, [("q001", "test"), ("q002", "test"), ("q003", "test"), ("q004", "dev"),
                            ("q005", "test"), ("q006", "test")])
    qrels = {"q001": {"I214": 2, "I219": 1}, "q002": {"J441": 2, "J449": 1}, "q003": {"E119": 2},
             "q004": {"I10": 2}, "q005": {"K219": 2}, "q006": {"R51": 1}}
    common.write_qrels(qrels, str(tmp_path / "qrels.txt"))
    runs_dir = tmp_path / "runs"
    bm25 = {"q001": [("I219", 3.0), ("I214", 2.0)], "q002": [("J441", 2.0)], "q003": [("E110", 1.0)],
            "q004": [("I10", 1.0)], "q005": [("K210", 2.0), ("K219", 1.0)], "q006": [("R51", 1.0)]}
    ql = {"q001": [("I214", 3.0)], "q002": [("J440", 2.0), ("J441", 1.0)], "q003": [("E119", 1.0)],
          "q004": [("X", 1.0)], "q006": [("R51", 1.0)]}
    tfidf = {"q001": [("A00", 1.0)], "q003": [("E119", 1.0)]}
    common.write_run(bm25, str(runs_dir / "bm25.trec"), "bm25")
    common.write_run(ql, str(runs_dir / "ql.trec"), "ql")
    common.write_run(tfidf, str(runs_dir / "tfidf.trec"), "tfidf")
    common.write_run(ql, str(runs_dir / "residual" / "bm25_residual.trec"), "bm25_residual") #subfolder, shouldnt get loaded
    (runs_dir / "notes.txt").write_text("not a run\n")
    return queries, tmp_path / "qrels.txt", runs_dir, bm25, ql, tfidf, qrels


def test_load_method_runs(tmp_path):
    _, _, runs_dir, bm25, ql, tfidf, _ = make_cli_files(tmp_path)
    runs = significance.load_method_runs(str(runs_dir))
    assert sorted(runs) == ["bm25", "ql", "tfidf"]
    assert runs["bm25"] == bm25
    assert runs["ql"] == ql


def test_split_qids(tmp_path):
    queries, *_ = make_cli_files(tmp_path)
    assert evaluation.split_qids(str(queries), "test") == ["q001", "q002", "q003", "q005", "q006"]
    assert evaluation.split_qids(str(queries), "dev") == ["q004"]
    assert evaluation.split_qids(str(queries), "all") == ["q001", "q002", "q003", "q004", "q005", "q006"]
    assert evaluation.split_qids(str(queries)) == ["q001", "q002", "q003", "q005", "q006"]


def results_snapshot():
    out = {}
    for root, _, files in os.walk(common.RESULTS_DIR):
        for f in files:
            p = os.path.join(root, f)
            out[p] = os.path.getmtime(p)
    return out


def test_evaluation_cli(tmp_path, capsys):
    queries, qrels_path, runs_dir, *_ = make_cli_files(tmp_path)
    before = results_snapshot()
    per_query, means = evaluation.main(["--run", str(runs_dir / "bm25.trec"), "--qrels", str(qrels_path),
                                        "--queries", str(queries), "--per-query"])
    out = capsys.readouterr().out
    assert list(per_query) == ["q001", "q002", "q003", "q005"] #q006 only grade 1, q004 is dev
    assert "skipped 1 queries with no exact code in qrels" in out
    assert "| run | split | n | P@5 | MAP | nDCG@10 | MRR | R@20 | Acc@1 | CatAcc@1 |" in out
    assert "| q001 |" in out and "| q005 |" in out
    assert means["Acc@1"] == approx(0.25)
    assert means["MRR"] == approx((0.5+1+0+0.5)/4)
    assert means["CatAcc@1"] == approx(1.0)
    table_row = [l for l in out.splitlines() if l.startswith("| ") and "bm25.trec" in l][0]
    assert [c.strip() for c in table_row.split("|")[2:4]] == ["test", "4"]
    assert results_snapshot() == before

    per_query, _ = evaluation.main(["--run", str(runs_dir / "bm25.trec"), "--qrels", str(qrels_path),
                                    "--queries", str(queries), "--split", "dev"])
    assert list(per_query) == ["q004"]
    with pytest.raises(SystemExit):
        evaluation.main(["--qrels", str(qrels_path)])


def test_significance_cli(tmp_path, capsys):
    queries, qrels_path, runs_dir, bm25, ql, tfidf, qrels = make_cli_files(tmp_path)
    out_tsv = tmp_path / "out" / "sig.tsv"
    out_md = tmp_path / "out" / "results.md"
    before = results_snapshot()
    significance.main(["--runs-dir", str(runs_dir), "--qrels", str(qrels_path), "--queries", str(queries),
                       "--split", "test", "--baseline", "bm25", "--out-tsv", str(out_tsv), "--out-md", str(out_md)])
    printed = capsys.readouterr().out
    assert results_snapshot() == before

    lines = out_tsv.read_text().splitlines()
    assert lines[0].split("\t") == ["method", "metric", "baseline", "base_mean", "method_mean", "diff", "t_p",
                                    "wilcoxon_p", "n", "marker"]
    body = [l.split("\t") for l in lines[1:]]
    assert len(body) == (3-1)*7
    assert [r[0] for r in body] == ["tfidf"]*7+["ql"]*7
    assert all(r[2] == "bm25" and r[8] == "4" for r in body)

    base_rr = [0.5, 1.0, 0.0, 0.5] #q001 q002 q003 q005 by hand
    ql_rr = [1.0, 0.5, 1.0, 0.0]
    row = [r for r in body if r[0] == "ql" and r[1] == "MRR"][0]
    assert float(row[3]) == approx(round(sum(base_rr)/4, 4))
    assert float(row[4]) == approx(round(sum(ql_rr)/4, 4))
    assert float(row[6]) == pytest.approx(stats.ttest_rel(ql_rr, base_rr).pvalue, abs=1e-4)
    assert float(row[7]) == pytest.approx(stats.wilcoxon(ql_rr, base_rr).pvalue, abs=1e-4)

    md = out_md.read_text()
    assert md.splitlines()[0] == "## Results on the test split (n = 4 queries, baseline: bm25)"
    assert "| bm25 (baseline) |" in md
    assert LEGEND in md
    method_rows = [l.split(" | ")[0][2:] for l in md.splitlines() if l.startswith("| ") and "Method" not in l]
    assert method_rows == ["tfidf", "bm25 (baseline)", "ql"]
    assert md.strip() in printed


def test_significance_cli_title_default_baseline_and_missing(tmp_path, monkeypatch, capsys):
    queries, qrels_path, runs_dir, *_ = make_cli_files(tmp_path)
    monkeypatch.setattr(common, "load_best_params", lambda *a, **k: {"best_tier1": "ql"})
    out_tsv = tmp_path / "s.tsv"
    out_md = tmp_path / "r.md"
    before = results_snapshot()
    significance.main(["--runs-dir", str(runs_dir), "--qrels", str(qrels_path), "--queries", str(queries),
                       "--out-tsv", str(out_tsv), "--out-md", str(out_md), "--title", "My table"])
    md = out_md.read_text()
    assert md.startswith("## My table (n = 4 queries, baseline: ql)")
    assert "| ql (baseline) |" in md
    assert results_snapshot() == before

    fake_results = tmp_path / "fake_results" #default outputs go under RESULTS_DIR
    monkeypatch.setattr(common, "RESULTS_DIR", str(fake_results))
    significance.main(["--runs-dir", str(runs_dir), "--qrels", str(qrels_path), "--queries", str(queries),
                       "--baseline", "bm25", "--split", "dev"])
    assert (fake_results / "significance_dev.tsv").exists()
    md = (fake_results / "results_dev.md").read_text()
    assert md.startswith("## Results on the dev split (n = 1 queries, baseline: bm25)")

    with pytest.raises(SystemExit):
        significance.main(["--runs-dir", str(runs_dir), "--qrels", str(qrels_path), "--queries", str(queries),
                           "--baseline", "dense", "--out-tsv", str(out_tsv), "--out-md", str(out_md)])
