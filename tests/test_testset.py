import random
import re
import shutil

import pytest

import check_testset
import common
import make_split

@pytest.fixture(scope="module")
def real():
    queries = common.load_queries()
    qrels = common.load_qrels()
    codes = common.load_codes()
    return queries, qrels, codes


def test_real_check_has_no_errors(real):
    queries, qrels, codes = real
    errors, warnings, stats = check_testset.check(queries, qrels, codes)
    assert errors == []
    assert stats["n_queries"] == 120


def test_real_counts_by_type_and_split(real):
    queries, qrels, codes = real
    _, _, stats = check_testset.check(queries, qrels, codes)
    assert stats["by_type"] == {t: 30 for t in common.QUERY_TYPES}
    assert stats["by_split"] == {"dev": 40, "test": 80}
    for t in common.QUERY_TYPES:
        assert stats["by_type_split"][t + "/dev"] == 10
        assert stats["by_type_split"][t + "/test"] == 20
    for t in common.QUERY_TYPES:
        dev = [q for q in queries if q["type"] == t and q["split"] == "dev"]
        test = [q for q in queries if q["type"] == t and q["split"] == "test"]
        assert (len(dev), len(test)) == (10, 20)


def test_real_qids_exact(real):
    queries, qrels, codes = real
    assert [q["qid"] for q in queries] == ["q%03d" % i for i in range(1, 121)]
    assert sorted(qrels) == ["q%03d" % i for i in range(1, 121)]


def test_real_labels_valid(real):
    queries, qrels, codes = real
    assert len(codes) == 74719
    for q in queries:
        rels = qrels[q["qid"]]
        assert 1 <= len(rels) <= 6, q["qid"]
        assert any(g == 2 for g in rels.values()), q["qid"]
        assert sum(1 for g in rels.values() if g == 2) <= 3, q["qid"] #normally 1 grade-2 code, max 3
        for code, grade in rels.items():
            assert grade in (1, 2), (q["qid"], code)
            assert code in codes, (q["qid"], code)
            assert "." not in code


def test_real_stats_match_hand_count(real):
    queries, qrels, codes = real
    _, _, stats = check_testset.check(queries, qrels, codes)
    n = sum(len(r) for r in qrels.values())
    n2 = sum(1 for r in qrels.values() for g in r.values() if g == 2)
    n1 = sum(1 for r in qrels.values() for g in r.values() if g == 1)
    assert stats["n_qrels"] == n
    assert stats["n_grade2"] == n2
    assert stats["n_grade1"] == n1
    assert stats["mean_codes_per_query"] == pytest.approx(n / 120)
    assert (n, n2, n1) == (213, 121, 92) #labeling.md says 213 / 121 / 92


def test_real_queries_format(real):
    queries, qrels, codes = real
    with open(common.QUERIES_FILE, encoding="utf-8") as f:
        lines = f.read().split("\n")
    assert lines[0] == "qid\tquery\ttype\tsplit"
    assert lines[-1] == "" #ends with one newline
    for line in lines[1:-1]:
        parts = line.split("\t")
        assert len(parts) == 4, line
        assert parts[1] == parts[1].strip() and parts[1] != ""
    for q in queries:
        assert q["type"] in common.QUERY_TYPES
        assert q["split"] in common.SPLITS


def test_real_qrels_written_by_write_qrels(real, tmp_path):
    queries, qrels, codes = real
    out = tmp_path/"qrels.txt"
    common.write_qrels(qrels, str(out))
    with open(common.QRELS_FILE, "rb") as f:
        original = f.read()
    assert out.read_bytes() == original


def test_real_no_4gram_leakage_my_own_check(real):
    queries, qrels, codes = real

    def grams(text, n):
        toks = re.findall(r"[a-z0-9]+", text.lower())
        return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}

    for q in queries:
        for code in qrels[q["qid"]]:
            shared = grams(q["query"], 4) & grams(codes[code], 4)
            assert not shared, (q["qid"], code, shared)


def test_real_category_cap_my_own_check(real):
    queries, qrels, codes = real
    counts = {}
    for qid, rels in qrels.items():
        for cat in {c[:3] for c, g in rels.items() if g == 2}:
            counts[cat] = counts.get(cat, 0) + 1
    assert max(counts.values()) <= 4, sorted(counts.items(), key=lambda x: -x[1])[:3]
    letters = {cat[0] for cat in counts}
    for letter in "ADEFGHIJKLMNORS":
        assert letter in letters, letter


def test_real_check_main_exit_zero(capsys):
    with pytest.raises(SystemExit) as e:
        check_testset.main([])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "n_queries: 120" in out
    assert "errors (0)" in out


def test_pilot_spot_values(real):
    queries, qrels, codes = real
    by = {q["qid"]: q for q in queries}
    assert by["q001"]["query"] == "pt had a heart attack 2 days ago"
    assert qrels["q001"]["I219"] == 2
    assert by["q002"]["query"] == "HTN, well controlled on lisinopril"
    assert qrels["q002"]["I10"] == 2
    assert qrels["q026"]["M1712"] == 2
    assert "M1711" not in qrels["q026"]


def test_pilot_opposite_side_fixed(real):
    queries, qrels, codes = real
    #print(qrels["q025"], qrels["q027"])
    assert "H6692" not in qrels["q025"] and qrels["q025"]["H6691"] == 2 and qrels["q025"]["H6690"] == 1
    assert "L03115" not in qrels["q027"] and qrels["q027"]["L03116"] == 2 and qrels["q027"]["L03119"] == 1
    assert qrels["q026"]["M1710"] == 1
    assert "S72002A" not in qrels["q028"] and qrels["q028"]["S72001A"] == 2 and qrels["q028"]["S72009A"] == 1
    assert "left" in codes["H6692"].lower() and "right" in codes["H6691"].lower()
    assert "right" in codes["M1711"].lower() and "left" in codes["M1712"].lower()
    assert "left" in codes["S72002A"].lower()


def test_no_label_contradicts_stated_side(real):
    queries, qrels, codes = real
    right_words = re.compile(r"\b(r|right)\b", re.I)
    left_words = re.compile(r"\b(l|left)\b", re.I)
    for q in queries:
        says_r = bool(right_words.search(q["query"]))
        says_l = bool(left_words.search(q["query"]))
        #print("debug 17", q["qid"], says_r, says_l)
        if(says_r == says_l):
            continue
        for code in qrels[q["qid"]]:
            d = codes[code].lower()
            if(says_r):
                assert not re.search(r"\bleft\b", d), (q["qid"], code, codes[code])
            else:
                assert not re.search(r"\bright\b", d), (q["qid"], code, codes[code])


def my_split(queries, seed, frac):
    rng = random.Random(seed) #same algorithm redone here, not imported
    out = {}
    for t in sorted(set(q["type"] for q in queries)):
        ids = sorted(q["qid"] for q in queries if q["type"] == t)
        rng.shuffle(ids)
        k = round(len(ids) * frac)
        for i, qid in enumerate(ids):
            out[qid] = "dev" if i < k else "test"
    return out


def test_split_matches_file(real):
    queries, qrels, codes = real
    got = make_split.assign_split(queries, 410)
    assert got == {q["qid"]: q["split"] for q in queries}
    assert make_split.assign_split(queries, 410) == got
    assert got == my_split(queries, 410, 1 / 3)


def test_split_other_seed_differs_but_stays_stratified(real):
    queries, qrels, codes = real
    a = make_split.assign_split(queries, 1)
    assert a != make_split.assign_split(queries, 410)
    for t in common.QUERY_TYPES:
        assert sum(1 for q in queries if q["type"] == t and a[q["qid"]] == "dev") == 10


def test_split_main_is_byte_identical(tmp_path, capsys):
    copy = tmp_path/"queries.tsv"
    shutil.copy(common.QUERIES_FILE, copy)
    with open(common.QUERIES_FILE, "rb") as f:
        original = f.read()
    make_split.main(["--queries", str(copy)])
    assert copy.read_bytes() == original
    make_split.main(["--queries", str(copy)])
    assert copy.read_bytes() == original
    out = capsys.readouterr().out
    assert "abbrev" in out and "40" in out and "80" in out


def test_split_main_fills_missing_split_column(tmp_path):
    with open(common.QUERIES_FILE, encoding="utf-8") as f:
        lines = f.read().rstrip("\n").split("\n")
    stripped = ["\t".join(line.split("\t")[:3]) for line in lines]
    copy = tmp_path/"queries.tsv"
    copy.write_text("\n".join(stripped) + "\n", encoding="utf-8")
    make_split.main(["--queries", str(copy)])
    with open(common.QUERIES_FILE, "rb") as f:
        assert copy.read_bytes() == f.read()


def test_split_small_by_hand():
    qs = [{"qid": "q1", "type": "a"}, {"qid": "q2", "type": "a"}, {"qid": "q3", "type": "a"},
          {"qid": "q4", "type": "b"}, {"qid": "q5", "type": "b"}]
    s = make_split.assign_split(qs, 7) #round(3/3)=1 dev for a, round(2/3)=1 dev for b
    assert sorted(s) == ["q1", "q2", "q3", "q4", "q5"]
    assert sum(1 for q in ["q1", "q2", "q3"] if s[q] == "dev") == 1
    assert sum(1 for q in ["q4", "q5"] if s[q] == "dev") == 1
    assert s == my_split(qs, 7, 1 / 3)
    assert make_split.assign_split(list(reversed(qs)), 7) == s #ids sorted before the shuffle so order doesnt matter


def test_write_queries_quotes_round_trip_and_rejects_tabs(tmp_path):
    path = tmp_path/"q.tsv"
    qs = [{"qid": "q002", "query": 'pt says "my chest hurts"', "type": "lay", "split": "test"},
          {"qid": "q001", "query": "\"quoted\" start", "type": "abbrev", "split": "dev"}]
    make_split.write_queries(qs, str(path))
    text = path.read_text(encoding="utf-8")
    assert text == ('qid\tquery\ttype\tsplit\n'
                    'q001\t"quoted" start\tabbrev\tdev\n'
                    'q002\tpt says "my chest hurts"\tlay\ttest\n')
    back = common.load_queries(str(path))
    assert [q["query"] for q in back] == ['"quoted" start', 'pt says "my chest hurts"']
    with pytest.raises(ValueError):
        make_split.write_queries([{"qid": "q1", "query": "a\tb", "type": "lay", "split": "dev"}], str(path))
    with pytest.raises(ValueError):
        make_split.write_queries([{"qid": "q1", "query": "a\nb", "type": "lay", "split": "dev"}], str(path))


def test_leakage_by_hand():
    desc = "Acute kidney failure, unspecified"
    assert check_testset.leakage("acute kidney failure unspecified noted", desc) == ["acute kidney failure unspecified"]
    assert check_testset.leakage("pt with acute kidney failure today", desc) == []
    assert check_testset.leakage("pt with acute kidney failure today", desc, 3) == ["acute kidney failure"]
    assert check_testset.ngrams(["a", "b", "c"], 2) == {("a", "b"), ("b", "c")}
    assert check_testset.ngrams(["a"], 2) == set()
    assert check_testset.tokens("Type-2 DM, A1c 9.4!") == ["type", "2", "dm", "a1c", "9", "4"]
    got = check_testset.leakage("x a b c d e y", "a b c d e")
    assert got == ["a b c d", "b c d e"]


CODES = {
    "N179": "Acute kidney failure, unspecified",
    "I10": "Essential (primary) hypertension",
    "E119": "Type 2 diabetes mellitus without complications",
}


def good_set():
    queries = [
        {"qid": "q1", "query": "AKI, cr up", "type": "abbrev", "split": "dev"},
        {"qid": "q2", "query": "HTN on lisinopril", "type": "abbrev", "split": "test"},
        {"qid": "q3", "query": "sugar high, metformin", "type": "lay", "split": "test"},
    ]
    qrels = {"q1": {"N179": 2}, "q2": {"I10": 2}, "q3": {"E119": 2}}
    return queries, qrels


def test_check_clean_small_set():
    queries, qrels = good_set()
    errors, warnings, stats = check_testset.check(queries, qrels, CODES)
    assert errors == []
    assert stats["n_queries"] == 3
    assert stats["by_type"] == {"abbrev": 2, "lay": 1}
    assert stats["by_split"] == {"dev": 1, "test": 2}
    assert stats["by_type_split"] == {"abbrev/dev": 1, "abbrev/test": 1, "lay/test": 1}
    assert (stats["n_qrels"], stats["n_grade2"], stats["n_grade1"]) == (3, 3, 0)
    assert stats["mean_codes_per_query"] == pytest.approx(1.0)
    assert any("100-150" in w for w in warnings)
    assert any("paraphrase" in w for w in warnings)


def errs_for(queries, qrels):
    errors, _, _ = check_testset.check(queries, qrels, CODES)
    return errors


def test_check_unknown_code():
    queries, qrels = good_set()
    qrels["q1"]["XYZ99"] = 1
    errors = errs_for(queries, qrels)
    assert len(errors) == 1 and "q1" in errors[0] and "XYZ99" in errors[0]


def test_check_only_grade1():
    queries, qrels = good_set()
    qrels["q2"] = {"I10": 1}
    errors = errs_for(queries, qrels)
    assert len(errors) == 1 and "q2" in errors[0]


def test_check_duplicate_qid():
    queries, qrels = good_set()
    queries.append(dict(queries[0]))
    errors = errs_for(queries, qrels)
    assert len(errors) == 1 and "q1" in errors[0] and "duplicate" in errors[0]


def test_check_leakage_4_words():
    queries, qrels = good_set()
    queries[0]["query"] = "pt w/ acute kidney failure unspecified"
    errors = errs_for(queries, qrels)
    assert len(errors) == 1 and "q1" in errors[0] and "N179" in errors[0]


def test_check_3gram_is_warning_only():
    queries, qrels = good_set()
    queries[0]["query"] = "pt w/ acute kidney failure"
    errors, warnings, _ = check_testset.check(queries, qrels, CODES)
    assert errors == []
    assert any("q1" in w and "acute kidney failure" in w for w in warnings)


def test_check_bad_split():
    queries, qrels = good_set()
    queries[2]["split"] = "train"
    errors = errs_for(queries, qrels)
    assert len(errors) == 1 and "q3" in errors[0] and "train" in errors[0]


@pytest.mark.parametrize("change, qid", [
    (lambda qs, qr: qs[0].update(query=""), "q1"),
    (lambda qs, qr: qs[0].update(query="a\tb"), "q1"),
    (lambda qs, qr: qs[1].update(type="slang"), "q2"),
    (lambda qs, qr: qr.pop("q3"), "q3"),
    (lambda qs, qr: qr.update(q9={"I10": 2}), "q9"),
    (lambda qs, qr: qr["q1"].update(I10=3), "q1"),
    (lambda qs, qr: qr["q1"].update(I10=0), "q1"),
])
def test_check_other_errors(change, qid):
    queries, qrels = good_set()
    change(queries, qrels)
    errors = errs_for(queries, qrels)
    assert errors, "expected an error"
    assert all(qid in e for e in errors), errors


def test_check_too_many_codes():
    queries, qrels = good_set()
    codes = dict(CODES)
    for i in range(6):
        codes["Z%02d" % i] = "filler code number %d" % i
        qrels["q1"]["Z%02d" % i] = 1
    errors, _, _ = check_testset.check(queries, qrels, codes)
    assert len(errors) == 1 and "q1" in errors[0]
    qrels["q1"].pop("Z00") #6 codes is fine
    errors, _, _ = check_testset.check(queries, qrels, codes)
    assert errors == []


def test_check_category_cap_and_dev_warnings():
    codes = {"I10": "Essential (primary) hypertension"}
    queries = [{"qid": "q%d" % i, "query": "bp high %d" % i, "type": "abbrev", "split": "test"} for i in range(5)]
    qrels = {q["qid"]: {"I10": 2} for q in queries}
    errors, warnings, _ = check_testset.check(queries, qrels, codes)
    assert errors == []
    assert any("I10" in w for w in warnings) #5 queries share category I10
    assert any("dev" in w for w in warnings) #0 dev, want round(5/3)=2
    queries = queries[:4]
    qrels = {q["qid"]: {"I10": 2} for q in queries}
    _, warnings, _ = check_testset.check(queries, qrels, codes)
    assert not any("category" in w for w in warnings)


def test_check_main_exits_1_on_errors(tmp_path, capsys):
    qpath = tmp_path/"q.tsv"
    qpath.write_text("qid\tquery\ttype\tsplit\nq1\tAKI\tabbrev\ttrain\n", encoding="utf-8")
    rpath = tmp_path/"qrels.txt"
    common.write_qrels({"q1": {"XYZ99": 2}}, str(rpath))
    cpath = tmp_path/"codes.txt"
    cpath.write_text("N179    Acute kidney failure, unspecified\n", encoding="latin-1")
    with pytest.raises(SystemExit) as e:
        check_testset.main(["--queries", str(qpath), "--qrels", str(rpath), "--codes", str(cpath)])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "XYZ99" in out and "train" in out

