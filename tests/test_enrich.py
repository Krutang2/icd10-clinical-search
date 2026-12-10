import json
import os
import subprocess
import sys

import pytest

import common
import enrich
import lexical

SRC = os.path.join(common.ROOT, "src")

TABULAR = """<?xml version="1.0" encoding="utf-8"?>
<ICD10CM.tabular>
  <version>2026</version>
  <chapter>
    <name>9</name>
    <desc>Diseases of the circulatory system</desc>
    <section id="I10-I16">
      <desc>Hypertensive diseases</desc>
      <diag>
        <name>I10</name>
        <desc>Essential (primary) hypertension</desc>
        <includes>
          <note>high blood pressure</note>
          <note>ESSENTIAL (PRIMARY) HYPERTENSION</note>
        </includes>
        <excludes1>
          <note>excluded pregnancy thing</note>
        </excludes1>
      </diag>
    </section>
    <section id="I20-I25">
      <desc>Ischemic heart diseases</desc>
      <diag>
        <name>I21</name>
        <desc>Acute myocardial infarction</desc>
        <includes>
          <note>cardiac infarction</note>
        </includes>
        <diag>
          <name>I21.0</name>
          <desc>ST elevation myocardial infarction of anterior wall</desc>
          <diag>
            <name>I21.01</name>
            <desc>STEMI involving left main coronary artery</desc>
          </diag>
        </diag>
        <diag>
          <name>I21.9</name>
          <desc>Acute myocardial infarction, unspecified</desc>
          <inclusionTerm>
            <note>Myocardial infarction (acute) NOS</note>
          </inclusionTerm>
        </diag>
      </diag>
    </section>
  </chapter>
  <chapter>
    <name>19</name>
    <desc>Injury</desc>
    <section id="S50-S59">
      <desc>Injuries to the elbow and forearm</desc>
      <diag>
        <name>S52</name>
        <desc>Fracture of forearm</desc>
        <includes>
          <note>forearm break</note>
        </includes>
        <diag>
          <name>S52.5</name>
          <desc>Fracture of lower end of radius</desc>
          <includes>
            <note>wrist bone fracture</note>
          </includes>
          <diag>
            <name>S52.50</name>
            <desc>Unspecified fracture of the lower end of radius</desc>
            <diag>
              <name>S52.502</name>
              <desc>Unspecified fracture of the lower end of left radius</desc>
              <inclusionTerm>
                <note>broken left wrist</note>
              </inclusionTerm>
            </diag>
          </diag>
        </diag>
      </diag>
    </section>
  </chapter>
</ICD10CM.tabular>
"""

INDEX = """<?xml version="1.0" encoding="utf-8"?>
<ICD10CM.index>
  <version>2026</version>
  <letter>
    <title>A</title>
    <mainTerm>
      <title>Attack</title>
      <term level="1">
        <title>heart</title>
        <see>Infarct, myocardium</see>
      </term>
      <term level="1">
        <title>mystery</title>
        <see>Nothing, here</see>
      </term>
    </mainTerm>
  </letter>
  <letter>
    <title>B</title>
    <mainTerm>
      <title>Broken</title>
      <term level="1">
        <title>wrist</title>
        <see>Fracture, radius, styloid</see>
      </term>
    </mainTerm>
  </letter>
  <letter>
    <title>F</title>
    <mainTerm>
      <title>Fracture, traumatic</title>
      <term level="1">
        <title>radius</title>
        <term level="2">
          <title>lower end</title>
          <code>S52.50-</code>
        </term>
        <term level="2">
          <title>styloid</title>
          <code>S52.502-</code>
        </term>
      </term>
    </mainTerm>
  </letter>
  <letter>
    <title>H</title>
    <mainTerm>
      <title>Hypertension<nemod>(arterial) (essential)</nemod></title>
      <code>I10</code>
    </mainTerm>
    <mainTerm>
      <title>High blood pressure</title>
      <code>I10</code>
    </mainTerm>
  </letter>
  <letter>
    <title>I</title>
    <mainTerm>
      <title>Infarct, infarction</title>
      <code>I21</code>
      <term level="1">
        <title>myocardium<nemod>(acute)</nemod></title>
        <code>I21.9</code>
      </term>
      <term level="1">
        <title>left main</title>
        <code>I21.0-</code>
      </term>
    </mainTerm>
  </letter>
</ICD10CM.index>
"""

CODES = { #file order, not sorted on purpose
    "S52502A": "Unsp fracture of the lower end of left radius, init",
    "I10": "Essential (primary) hypertension",
    "I2101": "STEMI involving left main coronary artery",
    "S52509A": "Unsp fracture of the lower end of unsp radius, init",
    "I219": "Acute myocardial infarction, unspecified",
    "Z9999": "Code with no extra terms",
}


@pytest.fixture
def xml_files(tmp_path):
    tab = tmp_path / "tab.xml"
    idx = tmp_path / "idx.xml"
    tab.write_text(TABULAR, encoding="utf-8")
    idx.write_text(INDEX, encoding="utf-8")
    return str(tab), str(idx)


@pytest.fixture
def parsed(xml_files):
    tab, idx = xml_files
    return enrich.parse_tabular(tab), enrich.parse_index(idx, CODES)


def test_constants():
    assert enrich.VARIANTS == ["tabular", "full"]
    assert enrich.TABULAR_XML == os.path.join(common.DATA_DIR, "icd10cm_tabular_2026.xml")
    assert enrich.INDEX_XML == os.path.join(common.DATA_DIR, "icd10cm_index_2026.xml")


def test_dirs():
    assert enrich.enriched_index_dir("tabular") == os.path.join(common.INDEXES_DIR, "icd10cm_2026_enriched_tabular")
    assert enrich.enriched_index_dir("full") == os.path.join(common.INDEXES_DIR, "icd10cm_2026_enriched_full")
    coll = enrich.enriched_collection_dir("full")
    assert os.path.dirname(coll) == common.INDEXES_DIR
    assert coll != enrich.enriched_index_dir("full")
    assert coll != common.COLLECTION_DIR


def test_tabular_every_diag_node(xml_files):
    tab = enrich.parse_tabular(xml_files[0])
    assert set(tab) == {"I10", "I21", "I210", "I2101", "I219", "S52", "S525", "S5250", "S52502"}


def test_tabular_own_vs_inherited(xml_files):
    tab = enrich.parse_tabular(xml_files[0])
    assert tab["I10"]["own"] == ["high blood pressure", "ESSENTIAL (PRIMARY) HYPERTENSION"] #both includes notes, no excludes
    assert tab["I10"]["inherited"] == []
    assert tab["I21"]["own"] == ["cardiac infarction"]
    assert tab["I21"]["inherited"] == []
    assert tab["I219"]["own"] == ["Myocardial infarction (acute) NOS"] #inclusionTerm counts as own
    assert tab["I219"]["inherited"] == ["cardiac infarction"]
    assert tab["I2101"]["own"] == []
    assert tab["I2101"]["inherited"] == ["cardiac infarction"]
    assert tab["S52502"]["own"] == ["broken left wrist"]
    assert sorted(tab["S52502"]["inherited"]) == ["forearm break", "wrist bone fracture"] #all ancestors not just parent
    for code in tab:
        for t in tab[code]["own"] + tab[code]["inherited"]:
            assert "excluded" not in t


def test_tabular_terms_longest_prefix(xml_files):
    tab = enrich.parse_tabular(xml_files[0])
    assert sorted(enrich.tabular_terms("S52502A", tab)) == ["broken left wrist", "forearm break", "wrist bone fracture"]
    assert sorted(enrich.tabular_terms("S52509A", tab)) == ["forearm break", "wrist bone fracture"] #longest prefix is S5250
    assert enrich.tabular_terms("Z9999", tab) == []


def test_index_exact_code_with_nemod(parsed):
    _, idx = parsed
    assert "Hypertension (arterial) (essential)" in idx["I10"]
    assert "High blood pressure" in idx["I10"]
    assert "Infarct, infarction myocardium (acute)" in idx["I219"]


def test_index_partial_code_rule(parsed):
    _, idx = parsed
    for code in CODES: #S52.50- has 2 codes under it so nobody gets it
        assert "Fracture, traumatic radius lower end" not in idx.get(code, [])
    assert "Fracture, traumatic radius styloid" in idx["S52502A"]
    assert "Infarct, infarction left main" in idx["I2101"]
    for code in CODES: #I21 not billable + 2 codes under it
        assert "Infarct, infarction" not in idx.get(code, [])
    assert set(idx) <= set(CODES)


def test_index_see_pointers(xml_files, capsys):
    idx = enrich.parse_index(xml_files[1], CODES)
    out = capsys.readouterr().out
    assert "see pointers resolved: 2 of 3" in out #mystery doesnt resolve
    assert "Attack heart" in idx["I219"]
    assert "Broken wrist" in idx["S52502A"]
    assert "S52509A" not in idx
    for code in idx:
        assert "Attack mystery" not in idx[code]


def test_index_accepts_set(xml_files):
    a = enrich.parse_index(xml_files[1], CODES)
    b = enrich.parse_index(xml_files[1], set(CODES))
    assert a == b


def test_docs_tabular_variant(parsed):
    tab, idx = parsed
    docs = enrich.build_enriched_docs(CODES, tab, idx, "tabular")
    assert docs["I10"] == "Essential (primary) hypertension ; high blood pressure" #desc first, case dup dropped
    assert docs["I219"] == ("Acute myocardial infarction, unspecified ; Myocardial infarction (acute) NOS"
                            " ; cardiac infarction")
    assert docs["I2101"] == "STEMI involving left main coronary artery ; cardiac infarction"
    assert docs["Z9999"] == "Code with no extra terms"
    parts = docs["S52502A"].split(" ; ")
    assert parts[0] == CODES["S52502A"]
    assert sorted(parts[1:]) == ["broken left wrist", "forearm break", "wrist bone fracture"]
    parts = docs["S52509A"].split(" ; ")
    assert parts[0] == CODES["S52509A"]
    assert sorted(parts[1:]) == ["forearm break", "wrist bone fracture"]
    assert "Hypertension (arterial)" not in docs["I10"] #no index paths in tabular
    assert "Attack heart" not in docs["I219"]


def test_docs_full_variant(parsed):
    tab, idx = parsed
    docs = enrich.build_enriched_docs(CODES, tab, idx, "full")
    assert docs["I10"] == ( #High blood pressure from index is a case dup, kept once
                           "Essential (primary) hypertension ; high blood pressure"
                           " ; Hypertension (arterial) (essential)")
    parts = docs["I219"].split(" ; ")
    assert parts[0] == CODES["I219"]
    assert sorted(parts[1:]) == sorted(["Myocardial infarction (acute) NOS", "cardiac infarction",
                                        "Infarct, infarction myocardium (acute)", "Attack heart"])
    parts = docs["S52502A"].split(" ; ")
    assert sorted(parts[1:]) == sorted(["broken left wrist", "forearm break", "wrist bone fracture",
                                        "Fracture, traumatic radius styloid", "Broken wrist"])
    assert docs["S52509A"] == enrich.build_enriched_docs(CODES, tab, idx, "tabular")["S52509A"]
    assert docs["Z9999"] == "Code with no extra terms"


def test_docs_no_dups_and_order(parsed):
    tab, idx = parsed
    for variant in enrich.VARIANTS:
        docs = enrich.build_enriched_docs(CODES, tab, idx, variant)
        assert list(docs) == list(CODES)
        for code, text in docs.items():
            parts = text.split(" ; ")
            assert parts[0] == CODES[code]
            low = [p.lower() for p in parts]
            assert len(low) == len(set(low))


def test_docs_index_terms_exact_code_only(parsed):
    tab, _ = parsed
    docs = enrich.build_enriched_docs({"I2101": "x"}, tab, {"I210": ["should not show"]}, "full") #index terms dont go through prefixes
    assert docs["I2101"] == "x ; cardiac infarction"


def test_docs_unknown_variant(parsed):
    tab, idx = parsed
    with pytest.raises(ValueError):
        enrich.build_enriched_docs(CODES, tab, idx, "both")


def test_build_tmp_indexes(tmp_path, xml_files, monkeypatch, capsys):
    from pyserini.index.lucene import LuceneIndexReader

    tab, idx = xml_files
    monkeypatch.setattr(common, "INDEXES_DIR", str(tmp_path / "indexes"))
    monkeypatch.setattr(enrich, "load_all", lambda *a, **k: (dict(CODES), enrich.parse_tabular(tab),
                                                             enrich.parse_index(idx, CODES)))
    enrich.main(["--build", "--threads", "1"])
    out = capsys.readouterr().out
    #print(out) #debug 5
    for variant in enrich.VARIANTS:
        index_dir = enrich.enriched_index_dir(variant)
        assert index_dir.startswith(str(tmp_path))
        assert LuceneIndexReader(index_dir).stats()["documents"] == len(CODES)
        path = os.path.join(enrich.enriched_collection_dir(variant), "docs.jsonl")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        assert [r["id"] for r in rows] == list(CODES)
        assert f"[{variant}] indexed {len(CODES)} documents" in out
    s = lexical.configure(lexical.open_searcher(enrich.enriched_index_dir("full")), "bm25") #lay term only in full
    assert lexical.search(s, "attack heart")[0][0] == "I219"
    s = lexical.configure(lexical.open_searcher(enrich.enriched_index_dir("tabular")), "bm25")
    assert "I219" not in [d for d, _ in lexical.search(s, "attack")]


def test_build_one_variant(tmp_path, xml_files, monkeypatch):
    tab, idx = xml_files
    monkeypatch.setattr(common, "INDEXES_DIR", str(tmp_path / "indexes"))
    monkeypatch.setattr(enrich, "load_all", lambda *a, **k: (dict(CODES), enrich.parse_tabular(tab),
                                                             enrich.parse_index(idx, CODES)))
    enrich.main(["--build", "--variant", "tabular", "--threads", "1"])
    assert os.path.isdir(enrich.enriched_index_dir("tabular"))
    assert not os.path.exists(enrich.enriched_index_dir("full"))


def test_main_no_flags_prints_help(capsys):
    enrich.main([])
    assert "usage" in capsys.readouterr().out.lower()


def test_real_show_cli():
    env = dict(os.environ)
    p = subprocess.run([sys.executable, os.path.join(SRC, "enrich.py"), "--show", "I10"],
                       capture_output=True, text=True, env=env, cwd=common.ROOT, check=True)
    lines = [x for x in p.stdout.splitlines() if x.startswith("[")]
    assert len(lines) == 2
    assert lines[0].startswith("[tabular] I10: Essential (primary) hypertension ; ")
    assert lines[1].startswith("[full] I10: Essential (primary) hypertension ; ")
    assert "high blood pressure" in lines[0].lower()
    p = subprocess.run([sys.executable, os.path.join(SRC, "enrich.py"), "--show", "S52.502A",
                        "--variant", "full"], capture_output=True, text=True, env=env, cwd=common.ROOT, check=True)
    assert "[full] S52.502A: " in p.stdout
    assert "[tabular]" not in p.stdout


def test_real_build_cli(tmp_path):
    from pyserini.index.lucene import LuceneIndexReader

    script = ( #real cli + real xml, INDEXES_DIR goes to tmp_path
              "import sys; sys.path.insert(0, sys.argv[1]); import common; common.INDEXES_DIR = sys.argv[2]; "
              "import enrich; enrich.main(['--build', '--threads', '4'])")
    out_dir = str(tmp_path / "indexes")
    p = subprocess.run([sys.executable, "-c", script, SRC, out_dir], capture_output=True, text=True,
                       cwd=str(tmp_path), check=True)
    assert "see pointers resolved:" in p.stdout
    assert "indexed 74719 documents" in p.stdout
    real_indexes = os.path.join(common.ROOT, "indexes")
    for variant in enrich.VARIANTS:
        idx = os.path.join(out_dir, "icd10cm_2026_enriched_" + variant)
        assert LuceneIndexReader(idx).stats()["documents"] == 74719
        with open(os.path.join(out_dir, "collection_icd10cm_2026_enriched_" + variant, "docs.jsonl"),
                  encoding="utf-8") as f:
            docs = {}
            for line in f:
                row = json.loads(line)
                docs[row["id"]] = row["contents"]
        assert len(docs) == 74719
        assert list(docs) == list(common.load_codes())
        assert "high blood pressure" in docs["I10"].lower()
        assert "heart" in docs["I219"].lower()
        repo = os.path.join(real_indexes, "collection_icd10cm_2026_enriched_" + variant, "docs.jsonl")
        if(os.path.exists(repo)): #same as the repo collection if its built
            with open(repo, encoding="utf-8") as f:
                assert {json.loads(x)["id"]: json.loads(x)["contents"] for x in f} == docs
