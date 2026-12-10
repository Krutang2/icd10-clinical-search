import os

import pytest

import common
import error_analysis as ea

TEMPLATE_HEAD = ["qid", "type", "query", "gold", "acceptable", "baseline", "baseline_rank", "baseline_top1",
                 "baseline_top1_desc", "suggested_label", "label", "note"]

CODES = { #desc only matters for top1_desc
    "I214": "Non-ST elevation (NSTEMI) myocardial infarction",
    "I219": "Acute myocardial infarction, unspecified",
    "J441": "Chronic obstructive pulmonary disease with (acute) exacerbation",
    "K219": "Gastro-esophageal reflux disease without esophagitis",
    "E119": "Type 2 diabetes mellitus without complications",
    "M1712": "Unilateral primary osteoarthritis, left knee",
    "N390": "Urinary tract infection, site not specified",
    "Z000": "Encounter for general adult medical examination",
}

QUERIES = [
    {"qid": "q1", "query": "heart attack last week", "type": "lay", "split": "test"},
    {"qid": "q2", "query": "copd flare", "type": "abbrev", "split": "test"},
    {"qid": "q3", "query": "sugar is high", "type": "lay", "split": "test"},
    {"qid": "q4", "query": "worn out joint on one side", "type": "paraphrase", "split": "test"},
    {"qid": "q5", "query": "the of and", "type": "neighbor", "split": "test"},
]

QRELS = {
    "q1": {"I214": 2, "I219": 1},
    "q2": {"J441": 2},
    "q3": {"E119": 2},
    "q4": {"M1712": 2},
    "q5": {"Z000": 2},
}

ABBREVS = {"copd": "chronic obstructive pulmonary disease", "htn": "hypertension"}


def as_run(rankings):
    run = {}
    for qid, docids in rankings.items():
        run[qid] = [(d, float(len(docids)-i)) for i, d in enumerate(docids)]
    return run


BASE = as_run({
    "q1": ["I219", "I214"],
    "q2": ["J441", "K219"],
    "q3": ["K219", "E119"],
    "q4": ["N390"],
    "q5": [],
})

OTHER = as_run({ #fixes q1 at 1, q3 top 5 only, never q4
    "q1": ["I214", "I219"],
    "q2": ["K219", "J441"],
    "q3": ["Z000", "E119"],
    "q4": ["N390", "K219"],
    "q5": ["Z000"],
})


def rows_by_qid(rows):
    return {r["qid"]: r for r in rows}



def test_failed_queries_basic():
    qids = [q["qid"] for q in QUERIES]
    assert ea.failed_queries(BASE, QRELS, qids) == ["q1", "q3", "q4", "q5"]


def test_failed_queries_keeps_input_order_and_skips_no_exact():
    qrels = dict(QRELS)
    qrels["q6"] = {"I219": 1} #only acceptable, no exact so ignored
    base = dict(BASE)
    base["q6"] = [("K219", 1.0)]
    assert ea.failed_queries(base, qrels, ["q5", "q6", "q4", "q2", "q1"]) == ["q5", "q4", "q1"]
    assert ea.failed_queries(base, qrels, ["q7"]) == []


def test_failed_queries_missing_from_run_counts_as_failed():
    run = {"q2": [("J441", 1.0)]}
    assert ea.failed_queries(run, QRELS, ["q1", "q2"]) == ["q1"]


def test_failed_queries_grade1_top1_is_still_failed():
    run = {"q1": [("I219", 1.0)]} #grade 1 at top still a fail
    assert ea.failed_queries(run, QRELS, ["q1"]) == ["q1"]



PICK_Q = {
    "a1": {"qid": "a1", "type": "abbrev"},
    "a2": {"qid": "a2", "type": "abbrev"},
    "a3": {"qid": "a3", "type": "abbrev"},
    "l1": {"qid": "l1", "type": "lay"},
    "l2": {"qid": "l2", "type": "lay"},
    "n1": {"qid": "n1", "type": "neighbor"},
}


def test_pick_queries_round_robin():
    failed = ["n1", "l2", "a3", "l1", "a2", "a1"] #scrambled on purpose
    assert ea.pick_queries(failed, PICK_Q, n=4) == ["a1", "a2", "l1", "n1"]


def test_pick_queries_round_robin_more():
    failed = ["n1", "l2", "a3", "l1", "a2", "a1"]
    assert ea.pick_queries(failed, PICK_Q, n=5) == ["a1", "a2", "l1", "l2", "n1"] #round 1 a1 l1 n1, round 2 a2 l2
    assert ea.pick_queries(failed, PICK_Q, n=1) == ["a1"]
    assert ea.pick_queries(failed, PICK_Q, n=3) == ["a1", "l1", "n1"]


def test_pick_queries_all_when_small():
    failed = ["n1", "l2", "a3", "l1", "a2", "a1"]
    expected = ["a1", "a2", "a3", "l1", "l2", "n1"]
    assert ea.pick_queries(failed, PICK_Q, n=6) == expected
    assert ea.pick_queries(failed, PICK_Q, n=20) == expected


def test_pick_queries_within_type_uses_sorted_qid_not_input_order():
    qmap = {
        "q01": {"type": "neighbor"},
        "q02": {"type": "paraphrase"},
        "q03": {"type": "lay"},
        "q04": {"type": "abbrev"},
        "q05": {"type": "abbrev"},
        "q06": {"type": "abbrev"},
    }
    failed = ["q06", "q05", "q04", "q03", "q02", "q01"]
    assert ea.pick_queries(failed, qmap, n=4) == ["q01", "q02", "q03", "q04"] #type order drives the round robin, not qid order
    assert ea.pick_queries(failed, qmap, n=2) == ["q03", "q04"]
    assert ea.pick_queries(failed, qmap, n=5) == ["q01", "q02", "q03", "q04", "q05"]



def test_suggest_label_near_neighbor():
    assert ea.suggest_label(QUERIES[0], QRELS["q1"], BASE["q1"], ABBREVS) == "near_neighbor"


def test_suggest_label_near_neighbor_beats_abbrev_lay():
    row = {"qid": "x", "query": "htn", "type": "abbrev"} #same category as gold so near_neighbor wins
    assert ea.suggest_label(row, {"I214": 2}, [("I213", 1.0)], ABBREVS) == "near_neighbor"


def test_suggest_label_lay():
    assert ea.suggest_label(QUERIES[2], QRELS["q3"], BASE["q3"], ABBREVS) == "abbrev_lay"


def test_suggest_label_abbrev_type():
    row = {"qid": "x", "query": "nothing in dict", "type": "abbrev"}
    assert ea.suggest_label(row, {"E119": 2}, [("K219", 1.0)], ABBREVS) == "abbrev_lay"


def test_suggest_label_dictionary_match_on_paraphrase():
    row = {"qid": "x", "query": "known HTN, now chest pain", "type": "paraphrase"}
    assert ea.suggest_label(row, {"E119": 2}, [("K219", 1.0)], ABBREVS) == "abbrev_lay"


def test_suggest_label_missing_detail():
    assert ea.suggest_label(QUERIES[3], QRELS["q4"], BASE["q4"], ABBREVS) == "missing_detail"


def test_suggest_label_empty_ranking():
    assert ea.suggest_label(QUERIES[4], QRELS["q5"], BASE["q5"], ABBREVS) == "missing_detail" #no top 1 so cant be near_neighbor


def test_suggest_label_never_bad_label():
    for q in QUERIES:
        assert ea.suggest_label(q, QRELS[q["qid"]], BASE[q["qid"]], ABBREVS) != "bad_label"



def test_select_rows_values():
    runs = {"bm25": BASE, "ql": OTHER}
    rows = ea.select_rows(runs, "bm25", QUERIES, QRELS, ABBREVS, CODES, n=20)
    #print("debug 3", [r["qid"] for r in rows])
    assert [r["qid"] for r in rows] == ["q1", "q3", "q4", "q5"] #q2 not failed
    by = rows_by_qid(rows)

    r1 = by["q1"]
    assert list(r1.keys()) == TEMPLATE_HEAD + ["rank_bm25", "rank_ql"]
    assert r1["type"] == "lay"
    assert r1["query"] == "heart attack last week"
    assert r1["gold"] == "I214"
    assert r1["acceptable"] == "I219"
    assert r1["baseline"] == "bm25"
    assert r1["baseline_rank"] == 2
    assert r1["baseline_top1"] == "I219"
    assert r1["baseline_top1_desc"] == CODES["I219"]
    assert r1["suggested_label"] == "near_neighbor"
    assert r1["label"] == "near_neighbor"
    assert r1["note"] == ""
    assert r1["rank_bm25"] == 2
    assert r1["rank_ql"] == 1

    r3 = by["q3"]
    assert r3["suggested_label"] == "abbrev_lay"
    assert r3["label"] == "abbrev_lay"
    assert r3["baseline_rank"] == 2
    assert r3["baseline_top1"] == "K219"
    assert r3["acceptable"] == ""
    assert r3["rank_ql"] == 2

    r4 = by["q4"]
    assert r4["suggested_label"] == "missing_detail"
    assert r4["baseline_rank"] == "-"
    assert r4["baseline_top1"] == "N390"
    assert r4["rank_bm25"] == "-"
    assert r4["rank_ql"] == "-"

    r5 = by["q5"]
    assert r5["baseline_top1"] == "-"
    assert r5["baseline_rank"] == "-"
    assert r5["baseline_top1_desc"] == ""
    assert r5["rank_bm25"] == "-"
    assert r5["rank_ql"] == 1


def test_select_rows_gold_and_acceptable_comma_joined():
    qrels = {"q1": {"I214": 2, "I213": 2, "I219": 1, "I21A1": 1}}
    runs = {"bm25": {"q1": [("I219", 1.0)]}}
    rows = ea.select_rows(runs, "bm25", QUERIES[:1], qrels, ABBREVS, CODES)
    assert sorted(rows[0]["gold"].split(",")) == ["I213", "I214"]
    assert sorted(rows[0]["acceptable"].split(",")) == ["I219", "I21A1"]


def test_select_rows_method_order_follows_significance_order():
    runs = {"zeta": BASE, "ql": OTHER, "bm25": BASE, "tfidf": OTHER, "alpha": OTHER}
    rows = ea.select_rows(runs, "bm25", QUERIES, QRELS, ABBREVS, CODES)
    rank_cols = [k for k in rows[0] if k.startswith("rank_")]
    assert rank_cols == ["rank_tfidf", "rank_bm25", "rank_ql", "rank_alpha", "rank_zeta"] #METHOD_ORDER first then unknown sorted


def test_select_rows_respects_n():
    runs = {"bm25": BASE}
    rows = ea.select_rows(runs, "bm25", QUERIES, QRELS, ABBREVS, CODES, n=2)
    assert [r["qid"] for r in rows] == ["q1", "q4"] #lay q1 then paraphrase q4



def test_fix_table_counts():
    label_rows = [{"qid": "q1", "label": "near_neighbor"}, {"qid": "q3", "label": "abbrev_lay"}]
    runs = {"X": as_run({"q1": ["I214", "I219"], "q3": ["A", "E119"]})}
    rows = ea.fix_table(label_rows, runs, QRELS, ["X"])
    assert [r["label"] for r in rows] == ["abbrev_lay", "near_neighbor", "missing_detail", "bad_label", "all"]
    by = {r["label"]: r for r in rows}
    assert by["near_neighbor"]["n"] == 1
    assert by["near_neighbor"]["X@1"] == 1
    assert by["near_neighbor"]["X@5"] == 1
    assert by["abbrev_lay"]["n"] == 1
    assert by["abbrev_lay"]["X@1"] == 0
    assert by["abbrev_lay"]["X@5"] == 1
    assert by["missing_detail"]["n"] == 0
    assert by["missing_detail"]["X@1"] == 0 and by["missing_detail"]["X@5"] == 0
    assert by["bad_label"]["n"] == 0
    assert by["all"]["n"] == 2
    assert by["all"]["X@1"] == 1
    assert by["all"]["X@5"] == 2

    md = ea.fix_table_markdown(rows, ["X"], "bm25", 2)
    lines = md.splitlines()
    assert lines[0] == "## Which method fixes which error type (2 failed test queries of bm25)"
    assert "| Error type | n | X |" in lines
    assert "| Near-neighbor confusion | 1 | 1 (1) |" in lines
    assert "| Abbreviation or lay term | 1 | 0 (1) |" in lines
    assert "| Missing detail | 0 | 0 (0) |" in lines
    assert "| Bad label | 0 | 0 (0) |" in lines
    all_line = [l for l in lines if l.startswith("|") and "| 2 |" in l]
    assert len(all_line) == 1 and all_line[0].endswith("| 1 (2) |")
    assert "Cell = queries where the method ranks an exact code first (in parentheses: an exact code in the top 5)." in lines


def test_fix_table_top5_boundary_and_two_methods():
    qrels = {"a": {"G": 2}, "b": {"G": 2}, "c": {"G": 2}} #rank 5 counts for @5, rank 6 doesnt
    runs = {
        "M": as_run({"a": ["x1", "x2", "x3", "x4", "G"], "b": ["x1", "x2", "x3", "x4", "x5", "G"]}),
        "N": as_run({"a": ["G"], "b": ["G"], "c": ["x", "G"]}),
    }
    label_rows = [{"qid": "a", "label": "missing_detail"}, {"qid": "b", "label": "missing_detail"},
                  {"qid": "c", "label": "bad_label"}]
    rows = ea.fix_table(label_rows, runs, qrels, ["M", "N"])
    by = {r["label"]: r for r in rows}
    assert (by["missing_detail"]["M@1"], by["missing_detail"]["M@5"]) == (0, 1)
    assert (by["missing_detail"]["N@1"], by["missing_detail"]["N@5"]) == (2, 2)
    assert (by["bad_label"]["M@1"], by["bad_label"]["M@5"]) == (0, 0)
    assert (by["bad_label"]["N@1"], by["bad_label"]["N@5"]) == (0, 1)
    assert (by["all"]["n"], by["all"]["M@1"], by["all"]["M@5"], by["all"]["N@1"], by["all"]["N@5"]) == (3, 0, 1, 2, 3)

    md = ea.fix_table_markdown(rows, ["M", "N"], "bm25", 3)
    assert "| Error type | n | M | N |" in md
    assert "| Missing detail | 2 | 0 (1) | 2 (2) |" in md
    assert "| Bad label | 1 | 0 (0) | 0 (1) |" in md


def test_fix_table_grade1_top1_not_counted():
    runs = {"X": as_run({"q1": ["I219", "Z1", "Z2", "I214"]})} #grade 1 at rank 1 isnt a fix
    rows = ea.fix_table([{"qid": "q1", "label": "near_neighbor"}], runs, QRELS, ["X"])
    by = {r["label"]: r for r in rows}
    assert (by["near_neighbor"]["X@1"], by["near_neighbor"]["X@5"]) == (0, 1)



def write_toy_files(tmp_path):
    runs_dir = tmp_path / "runs" / "test"
    common.write_run(BASE, str(runs_dir / "bm25.trec"), "bm25")
    common.write_run(OTHER, str(runs_dir / "ql.trec"), "ql")
    common.write_run(OTHER, str(runs_dir / "feedback" / "bm25_rocchio_fb.trec"), "bm25_rocchio_fb") #subfolders shouldnt count as methods

    queries = tmp_path / "queries.tsv"
    lines = ["qid\tquery\ttype\tsplit"]
    for q in QUERIES:
        lines.append(f"{q['qid']}\t{q['query']}\t{q['type']}\t{q['split']}")
    lines.append('q9\tdev "quoted" query\tlay\tdev')
    queries.write_text("\n".join(lines) + "\n")

    qrels = dict(QRELS)
    qrels["q9"] = {"I214": 2}
    common.write_qrels(qrels, str(tmp_path / "qrels.txt"))

    abbrev = tmp_path / "abbrev.tsv"
    abbrev.write_text("term\texpansion\n# comment\ncopd\tchronic obstructive pulmonary disease\nhtn\thypertension\n")

    codes = tmp_path / "codes.txt"
    codes.write_text("".join(f"{c:<8}{d}\n" for c, d in CODES.items()))
    return {
        "runs": str(runs_dir), "queries": str(queries), "qrels": str(tmp_path / "qrels.txt"),
        "abbrev": str(abbrev), "codes": str(codes),
    }


def snapshot_real_dirs():
    out = {}
    for d in (common.RESULTS_DIR, common.RUNS_DIR):
        if(os.path.isdir(d)):
            out[d] = sorted((p, os.path.getmtime(os.path.join(dp, p))) for dp, _, fs in os.walk(d) for p in fs)
        else:
            out[d] = None
    return out


def read_tsv_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f]


def run_select(f, out, extra=()):
    return ea.main(["select", "--runs-dir", f["runs"], "--baseline", "bm25", "--queries", f["queries"],
                    "--qrels", f["qrels"], "--abbrev", f["abbrev"], "--codes", f["codes"], "--out", out] + list(extra))


def test_cli_select_and_table(tmp_path):
    before = snapshot_real_dirs()
    f = write_toy_files(tmp_path)
    out = str(tmp_path / "out" / "template.tsv")
    run_select(f, out)

    lines = read_tsv_lines(out)
    assert lines[0] == TEMPLATE_HEAD + ["rank_bm25", "rank_ql"]
    body = {l[0]: dict(zip(lines[0], l)) for l in lines[1:]}
    assert sorted(body) == ["q1", "q3", "q4", "q5"] #test split only, q9 is dev
    assert body["q1"]["baseline_rank"] == "2"
    assert body["q1"]["suggested_label"] == "near_neighbor"
    assert body["q1"]["baseline_top1_desc"] == CODES["I219"]
    assert body["q3"]["label"] == "abbrev_lay"
    assert body["q4"]["label"] == "missing_detail"
    assert body["q4"]["rank_ql"] == "-"
    assert body["q5"]["baseline_top1"] == "-"
    assert body["q5"]["baseline_rank"] == "-"
    assert body["q5"]["rank_ql"] == "1"

    md_out = str(tmp_path / "out" / "fix.md")
    tsv_out = str(tmp_path / "out" / "fix.tsv")
    ea.main(["table", "--labels", out, "--runs-dir", f["runs"], "--qrels", f["qrels"], "--baseline", "bm25",
             "--out-md", md_out, "--out-tsv", tsv_out])

    t = read_tsv_lines(tsv_out)
    #print(t) #debug 8
    assert t[0] == ["label", "n", "bm25@1", "bm25@5", "ql@1", "ql@5"]
    tb = {l[0]: l[1:] for l in t[1:]}
    assert [l[0] for l in t[1:]] == ["abbrev_lay", "near_neighbor", "missing_detail", "bad_label", "all"]
    assert tb["near_neighbor"] == ["1", "0", "1", "1", "1"] #bm25 rank 2, ql rank 1
    assert tb["abbrev_lay"] == ["1", "0", "1", "0", "1"]
    assert tb["missing_detail"] == ["2", "0", "0", "1", "1"]
    assert tb["bad_label"] == ["0", "0", "0", "0", "0"]
    assert tb["all"] == ["4", "0", "2", "2", "3"]

    md = open(md_out, encoding="utf-8").read()
    assert md.splitlines()[0] == "## Which method fixes which error type (4 failed test queries of bm25)"
    assert "| Error type | n | bm25 | ql |" in md
    assert "| Near-neighbor confusion | 1 | 0 (1) | 1 (1) |" in md
    assert "| Missing detail | 2 | 0 (0) | 1 (1) |" in md

    assert snapshot_real_dirs() == before #nothing written outside tmp_path
    assert sorted(os.listdir(tmp_path / "out")) == ["fix.md", "fix.tsv", "template.tsv"]


def test_cli_select_n_and_split(tmp_path):
    f = write_toy_files(tmp_path)
    out = str(tmp_path / "t.tsv")
    run_select(f, out, ["--n", "2"])
    lines = read_tsv_lines(out)
    assert [l[0] for l in lines[1:]] == ["q1", "q4"]

    out2 = str(tmp_path / "t2.tsv") #q9 keeps its quotes
    run_select(f, out2, ["--split", "dev"])
    lines = read_tsv_lines(out2)
    assert [l[0] for l in lines[1:]] == ["q9"]
    assert lines[1][2] == 'dev "quoted" query'


def test_cli_table_after_human_edits(tmp_path):
    f = write_toy_files(tmp_path) #table follows label col not suggested_label
    out = str(tmp_path / "t.tsv")
    run_select(f, out)
    lines = read_tsv_lines(out)
    head = lines[0]
    li, ni = head.index("label"), head.index("note")
    for l in lines[1:]:
        if(l[0] == "q4"):
            l[li] = "bad_label"
            l[ni] = "gold looks wrong"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join("\t".join(l) for l in lines) + "\n")

    tsv_out = str(tmp_path / "fix.tsv")
    ea.main(["table", "--labels", out, "--runs-dir", f["runs"], "--qrels", f["qrels"], "--baseline", "bm25",
             "--out-md", str(tmp_path / "fix.md"), "--out-tsv", tsv_out])
    tb = {l[0]: l[1:] for l in read_tsv_lines(tsv_out)[1:]}
    assert tb["bad_label"][0] == "1"
    assert tb["missing_detail"][0] == "1"


def test_cli_table_minimal_labels_file(tmp_path):
    f = write_toy_files(tmp_path)
    labels = tmp_path / "labels.tsv"
    labels.write_text("qid\tlabel\nq1\tnear_neighbor\nq3\tabbrev_lay\n")
    tsv_out = str(tmp_path / "fix.tsv")
    ea.main(["table", "--labels", str(labels), "--runs-dir", f["runs"], "--qrels", f["qrels"],
             "--baseline", "bm25", "--out-md", str(tmp_path / "fix.md"), "--out-tsv", tsv_out])
    tb = {l[0]: l[1:] for l in read_tsv_lines(tsv_out)[1:]}
    assert tb["all"] == ["2", "0", "2", "1", "2"]


def test_cli_table_unknown_label_names_qid(tmp_path):
    f = write_toy_files(tmp_path)
    labels = tmp_path / "labels.tsv"
    labels.write_text("qid\tlabel\nq1\tnear_neighbor\nq3\ttypo_label\nq4\t\n")
    md_out = tmp_path / "fix.md"
    tsv_out = tmp_path / "fix.tsv"
    with pytest.raises(SystemExit) as e:
        ea.main(["table", "--labels", str(labels), "--runs-dir", f["runs"], "--qrels", f["qrels"],
                 "--baseline", "bm25", "--out-md", str(md_out), "--out-tsv", str(tsv_out)])
    msg = str(e.value)
    assert "q3" in msg
    assert "q4" in msg #blank label not allowed either
    assert "q1" not in msg
    assert not md_out.exists() and not tsv_out.exists()


def test_cli_table_needs_label_column(tmp_path):
    f = write_toy_files(tmp_path)
    labels = tmp_path / "labels.tsv"
    labels.write_text("qid\tsuggested_label\nq1\tnear_neighbor\n")
    with pytest.raises(SystemExit):
        ea.main(["table", "--labels", str(labels), "--runs-dir", f["runs"], "--qrels", f["qrels"],
                 "--baseline", "bm25", "--out-md", str(tmp_path / "m.md"), "--out-tsv", str(tmp_path / "t.tsv")])


def test_cli_table_labels_required():
    with pytest.raises(SystemExit):
        ea.main(["table"])


def test_cli_defaults_point_at_results():
    assert ea.TEMPLATE_FILE == os.path.join(common.RESULTS_DIR, "error_analysis_template.tsv")
    assert ea.FIX_MD_FILE == os.path.join(common.RESULTS_DIR, "error_fix_table.md")
    assert ea.FIX_TSV_FILE == os.path.join(common.RESULTS_DIR, "error_fix_table.tsv")


def test_labels_constants():
    assert ea.LABELS == ["abbrev_lay", "near_neighbor", "missing_detail", "bad_label"]
    assert ea.LABEL_NAMES == {"abbrev_lay": "Abbreviation or lay term", "near_neighbor": "Near-neighbor confusion",
                              "missing_detail": "Missing detail", "bad_label": "Bad label"}
