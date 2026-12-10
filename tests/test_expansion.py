import copy

import pytest

import common
import expansion

TOY_ROWS = [
    ("htn", "hypertension"), #toy dict, expected strings below done by hand from it
    ("chf", "congestive heart failure"),
    ("copd", "chronic obstructive pulmonary disease"),
    ("exac", "exacerbation"),
    ("heart attack", "myocardial infarction"),
    ("mi", "myocardial infarction"),
    ("s/p", "status post"),
    ("heart", "cardiac"),
]


def write_dict(path, rows, header="term\texpansion", extra_lines=()):
    lines = [header]+list(extra_lines)+[f"{t}\t{x}" for t, x in rows]
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def toy_path(tmp_path):
    return write_dict(tmp_path / "abbrev.tsv", TOY_ROWS)


@pytest.fixture
def d(toy_path):
    return expansion.load_abbreviations(toy_path)


def test_tokens():
    assert expansion.tokens("S/P Lt-hip FX, 2nd") == ["s", "p", "lt", "hip", "fx", "2nd"]
    assert expansion.tokens("") == []
    assert expansion.tokens("!!! ...") == []


def test_load_toy_dict(d):
    assert d == {
        "htn": "hypertension",
        "chf": "congestive heart failure",
        "copd": "chronic obstructive pulmonary disease",
        "exac": "exacerbation",
        "heart attack": "myocardial infarction",
        "mi": "myocardial infarction",
        "s p": "status post",
        "heart": "cardiac",
    }


def test_load_normalizes_key_case_and_punct(tmp_path):
    p = write_dict(tmp_path / "a.tsv", [("COPD", "chronic obstructive pulmonary disease"), ("W/O", "without")])
    got = expansion.load_abbreviations(p)
    assert got == {"copd": "chronic obstructive pulmonary disease", "w o": "without"}


def test_load_duplicate_after_normalization(tmp_path):
    p = write_dict(tmp_path / "a.tsv", [("HTN", "hypertension"), ("htn", "hypertension")])
    with pytest.raises(ValueError):
        expansion.load_abbreviations(p)
    p2 = write_dict(tmp_path / "b.tsv", [("s/p", "status post"), ("s p", "status post")])
    with pytest.raises(ValueError):
        expansion.load_abbreviations(p2)


def test_load_missing_header(tmp_path):
    p = tmp_path / "a.tsv"
    p.write_text("htn\thypertension\nchf\tcongestive heart failure\n", encoding="utf-8")
    with pytest.raises(ValueError):
        expansion.load_abbreviations(str(p))


def test_load_empty_file_is_missing_header(tmp_path):
    p = tmp_path / "a.tsv"
    p.write_text("# only a comment\n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        expansion.load_abbreviations(str(p))


def test_load_skips_comments_and_blank_lines(tmp_path):
    p = tmp_path / "a.tsv"
    p.write_text(
        "# header comment\n\nterm\texpansion\n# ---- cardio ----\nhtn\thypertension\n\n   \n"
        "  # indented comment\nchf\tcongestive heart failure\n",
        encoding="utf-8",
    )
    assert expansion.load_abbreviations(str(p)) == {"htn": "hypertension", "chf": "congestive heart failure"}


def test_load_three_columns_is_error(tmp_path):
    p = write_dict(tmp_path / "a.tsv", [("htn", "hypertension")], extra_lines=["chf\tcongestive\theart failure"])
    with pytest.raises(ValueError):
        expansion.load_abbreviations(p)


def test_load_one_column_is_error(tmp_path):
    p = write_dict(tmp_path / "a.tsv", [("htn", "hypertension")], extra_lines=["chf congestive heart failure"])
    with pytest.raises(ValueError):
        expansion.load_abbreviations(p)


def test_load_empty_key_or_expansion_is_error(tmp_path):
    p = write_dict(tmp_path / "a.tsv", [("htn", "")])
    with pytest.raises(ValueError):
        expansion.load_abbreviations(p)
    p2 = write_dict(tmp_path / "b.tsv", [("//", "something")]) #key normalizes to empty
    with pytest.raises(ValueError):
        expansion.load_abbreviations(p2)


def test_find_matches_order_and_consumption(d):
    assert expansion.find_matches("heart failure, chf", d) == [
        ("heart", "cardiac"),
        ("chf", "congestive heart failure"),
    ]


def test_find_matches_longest_wins(d):
    assert expansion.find_matches("pt had a heart attack", d) == [("heart attack", "myocardial infarction")]
    assert expansion.find_matches("heart then attack", d) == [("heart", "cardiac")] #heart alone still matches


def test_find_matches_repeated_and_multiword_punct(d):
    assert expansion.find_matches("HTN htn S/P", d) == [
        ("htn", "hypertension"),
        ("htn", "hypertension"),
        ("s p", "status post"),
    ]


def test_find_matches_whole_tokens_only(d):
    assert expansion.find_matches("chfx", d) == []
    assert expansion.find_matches("xchf mild", d) == []
    assert expansion.find_matches("", d) == []


def test_find_matches_empty_dict():
    assert expansion.find_matches("htn chf", {}) == []


def test_expand_query_single(d):
    assert expansion.expand_query("HTN, well controlled", d) == "HTN, well controlled hypertension"


def test_expand_query_two_in_order(d):
    assert expansion.expand_query("COPD exac", d) == "COPD exac chronic obstructive pulmonary disease exacerbation"


def test_expand_query_longest_match(d):
    assert expansion.expand_query("pt had a heart attack", d) == "pt had a heart attack myocardial infarction"


def test_expand_query_same_expansion_once(d):
    assert expansion.expand_query("MI and heart attack", d) == "MI and heart attack myocardial infarction"
    assert expansion.expand_query("htn HTN", d) == "htn HTN hypertension"


def test_expand_query_slash_term(d):
    assert expansion.expand_query("s/p fall", d) == "s/p fall status post"


def test_expand_query_no_partial_token(d):
    assert expansion.expand_query("chfx", d) == "chfx"


def test_expand_query_no_match_returns_same_string(d):
    q = "no match here"
    out = expansion.expand_query(q, d)
    assert out == "no match here"
    assert out is q
    q2 = "  odd   spacing, here!  " #spacing kept exactly when no match
    assert expansion.expand_query(q2, d) is q2


def test_expand_query_keeps_original_text_verbatim(d):
    q = "Pt w/ CHF  exac."
    assert expansion.expand_query(q, d) == "Pt w/ CHF  exac. congestive heart failure exacerbation"


def test_expand_queries_copies_and_sets_original(d):
    queries = [
        {"qid": "q1", "query": "COPD exac", "type": "abbrev", "split": "dev"},
        {"qid": "q2", "query": "no match here", "type": "lay", "split": "test"},
    ]
    before = copy.deepcopy(queries)
    out = expansion.expand_queries(queries, d)
    assert queries == before #input untouched
    assert out is not queries
    assert out[0] is not queries[0] and out[1] is not queries[1]
    assert out[0] == {
        "qid": "q1",
        "query": "COPD exac chronic obstructive pulmonary disease exacerbation",
        "original_query": "COPD exac",
        "type": "abbrev",
        "split": "dev",
    }
    assert out[1]["query"] == "no match here"
    assert out[1]["original_query"] == "no match here"
    assert out[1]["qid"] == "q2"


def test_expand_queries_empty(d):
    assert expansion.expand_queries([], d) == []


def test_main_text(toy_path, capsys):
    expansion.main(["COPD exac", "--abbrev", toy_path])
    assert capsys.readouterr().out == "COPD exac chronic obstructive pulmonary disease exacerbation\n"


def test_main_queries_split(tmp_path, toy_path, capsys):
    qfile = tmp_path / "queries.tsv"
    qfile.write_text(
        "qid\tquery\ttype\tsplit\n"
        "q001\tHTN, well controlled\tabbrev\tdev\n"
        "q002\tpt had a heart attack\tlay\ttest\n"
        "q003\tno match here\tlay\tdev\n",
        encoding="utf-8",
    )
    expansion.main(["--queries", str(qfile), "--split", "dev", "--abbrev", toy_path])
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "q001\tHTN, well controlled\tHTN, well controlled hypertension",
        "q003\tno match here\tno match here",
    ]
    expansion.main(["--queries", str(qfile), "--split", "all", "--abbrev", toy_path])
    out = capsys.readouterr().out.splitlines()
    assert [line.split("\t")[0] for line in out] == ["q001", "q002", "q003"]
    assert out[1] == "q002\tpt had a heart attack\tpt had a heart attack myocardial infarction"
    #print("debug 12", out)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["abbrev.tsv", "queries.tsv"] #no files written


def test_main_needs_input(toy_path):
    with pytest.raises(SystemExit):
        expansion.main(["--abbrev", toy_path])


@pytest.fixture(scope="module")
def real():
    return expansion.load_abbreviations()


def test_real_dict_default_path_and_size(real):
    assert expansion.load_abbreviations(common.ABBREV_FILE) == real
    assert 150 <= len(real) <= 250


def test_real_dict_entries_well_formed(real):
    for key, exp in real.items():
        assert exp.strip() != "", key
        assert key == " ".join(expansion.tokens(key))
        assert len(key) > 1, f"single-letter key {key!r}"
        assert len(key.replace(" ", "")) > 1, key #s/p type shorthand is ok


def test_real_dict_raw_terms_lowercase_and_header():
    lines = open(common.ABBREV_FILE, encoding="utf-8").read().splitlines()
    body = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    assert body[0] == "term\texpansion"
    for ln in body[1:]:
        term, exp = ln.split("\t")
        assert term == term.lower(), term
        assert term == term.strip() and exp == exp.strip(), ln
    head = "\n".join(lines[:10]).lower() #fairness note in the header
    assert "queries.tsv" in head and "qrels" in head


def test_real_dict_required_terms(real):
    for k in ["htn", "chf", "copd", "afib", "uti", "heart attack"]:
        assert k in real, k
    assert real["heart attack"] == "myocardial infarction"
    assert real["copd"] == "chronic obstructive pulmonary disease"
    assert real["gerd"] == "gastro-esophageal reflux disease"


def test_real_dict_shorthand_and_lay_terms(real):
    want = {
        "lt": "left",
        "rt": "right",
        "bilat": "bilateral",
        "fx": "fracture",
        "w o": "without",
        "exac": "exacerbation",
        "hx": "history",
        "high blood pressure": "hypertension",
        "kidney stone": "calculus of kidney",
        "pink eye": "conjunctivitis",
        "passed out": "syncope",
        "broken": "fracture",
        "flu": "influenza",
    }
    for k, v in want.items():
        assert real.get(k) == v, k
    assert real["lle"].startswith("left lower extremity")


def test_real_dict_no_common_english_words(real):
    common_words = {"a", "an", "and", "the", "of", "in", "on", "at", "to", "is", "it", "as", "or", "by", "be",
                    "no", "not", "with", "for", "pt", "patient", "was", "has", "had", "he", "she", "his", "her",
                    "pain", "left", "right", "acute", "chronic", "am", "pm", "do", "up", "me", "my", "so",
                    "go", "if", "us", "we", "all", "can", "may", "per", "day", "old", "new"}
    single = {k for k in real if " " not in k} #these would fire on normal words in a note
    assert not (single & common_words), single & common_words


def test_real_dict_expands_a_made_up_note(real):
    out = expansion.expand_query("72yo w/ CHF exac, hx HTN, s/p lt hip fx", real) #made up, not from test set
    assert out.startswith("72yo w/ CHF exac, hx HTN, s/p lt hip fx ")
    added = out[len("72yo w/ CHF exac, hx HTN, s/p lt hip fx "):]
    assert added == "congestive heart failure exacerbation history hypertension status post left fracture"
    assert expansion.expand_query("had a heart attack", real) == "had a heart attack myocardial infarction"


def test_real_dict_expansions_use_icd_vocabulary(real):
    vocab = set()
    for desc in common.load_codes().values():
        vocab.update(expansion.tokens(desc))
    words = [w for exp in real.values() for w in expansion.tokens(exp)]
    missing = [w for w in words if w not in vocab]
    assert len(missing)/len(words) < 0.05, missing #words not in icd descs cant help retrieval
