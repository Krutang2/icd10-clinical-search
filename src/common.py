import csv
import json
import os
import subprocess
import sys

import numpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) #repo root so it runs from anywhere
DATA_DIR = os.path.join(ROOT, "data")
QUERIES_DIR = os.path.join(ROOT, "queries")
RESULTS_DIR = os.path.join(ROOT, "results")
RUNS_DIR = os.path.join(ROOT, "runs")
INDEXES_DIR = os.path.join(ROOT, "indexes")
EMBEDDINGS_DIR = os.path.join(ROOT, "embeddings")

CODES_FILE = os.path.join(DATA_DIR, "icd10cm_codes_2026.txt")
COLLECTION_DIR = os.path.join(INDEXES_DIR, "collection_icd10cm_2026") #jsonl lucene reads
INDEX_DIR = os.path.join(INDEXES_DIR, "icd10cm_2026")

QUERIES_FILE = os.path.join(QUERIES_DIR, "queries.tsv")
QRELS_FILE = os.path.join(QUERIES_DIR, "qrels.txt")
ABBREV_FILE = os.path.join(QUERIES_DIR, "abbreviations.tsv")
BEST_PARAMS_FILE = os.path.join(RESULTS_DIR, "best_params.json")

QUERY_TYPES = ["abbrev", "lay", "paraphrase", "neighbor"]
SPLITS = ["dev", "test"]


def load_codes(path=CODES_FILE):
    codes = {}
    with open(path, "r", encoding="latin-1") as f:
        for line_no, line in enumerate(f, 1): #cms file, code padded to 8 then the description
            line = line.rstrip("\r\n")
            if(line.strip() == ""):
                continue
            parts = line.split(None, 1)
            if(len(parts) != 2 or parts[1].strip() == ""):
                raise ValueError(f"bad codes line {line_no}: {line!r}")
            code = parts[0].strip()
            if(code in codes):
                raise ValueError(f"duplicate code {code} on line {line_no}")
            codes[code] = parts[1].strip()
    return codes


def format_code(code):
    code = code.replace(".", "")
    if(len(code)<=3):
        return code
    return code[:3]+"."+code[3:] #I214 -> I21.4 just for printing


def code_category(code):
    return code.replace(".", "")[:3] #first 3 chars = icd-10 category


def load_queries(path=QUERIES_FILE, split=None):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            if(row.get("qid") == None or row["qid"].strip() == ""):
                continue
            cR = {}
            for k, v in row.items():
                if(v != None):
                    cR[k] = v.strip()
                else:
                    cR[k] = ""
            rows.append(cR)
    if(split != None and split != "all"):
        if(len(rows) > 0 and "split" not in rows[0]):
            raise ValueError(f"{path} has no split column")
        sR = []
        for i in range(len(rows)):
            if(rows[i]["split"] == split):
                sR.append(rows[i])
        rows = sR
    return rows


def load_qrels(path=QRELS_FILE):
    qrels = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.split()
            if(len(parts) == 0):
                continue
            if(len(parts) == 4): #trec format qid 0 docid grade
                qid, _, docid, grade = parts
            elif(len(parts) == 3):
                qid, docid, grade = parts
            else:
                raise ValueError(f"bad qrels line {line_no}: {line.strip()!r}")
            qrels.setdefault(qid, {})[docid] = int(grade)
    return qrels


def write_qrels(qrels, path):
    make_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(qrels):
            items = sorted(qrels[qid].items(), key=lambda x: (-x[1], x[0])) #grade high to low then docid
            for docid, grade in items:
                f.write(f"{qid} 0 {docid} {grade}\n")


def read_run(path):
    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.split()
            if(len(parts) == 0):
                continue
            if(len(parts) != 6):
                raise ValueError(f"bad run line {line_no}: {line.strip()!r}")
            qid, _, docid, rank, score, _ = parts
            rows.setdefault(qid, []).append((int(rank), docid, float(score)))
    run = {}
    for qid, hits in rows.items():
        hits.sort(key=lambda x: x[0])
        rL = []
        for i in range(len(hits)):
            rL.append((hits[i][1], hits[i][2]))
        run[qid] = rL
    return run


def write_run(run, path, tag):
    make_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        for qid, hits in run.items():
            prev = None
            for i, (docid, score) in enumerate(hits):
                score = numpy.float32(score)
                if(prev is not None and score >= prev): #trec_eval sorts by float32 score, so ties have to go strictly down
                    score = numpy.nextafter(prev, numpy.float32(-numpy.inf))
                prev = score
                f.write(f"{qid} Q0 {docid} {i+1} {float(score)!r} {tag}\n")
            #print(qid, len(hits)) #debug 11


def run_path(split, method):
    return os.path.join(RUNS_DIR, split, method+".trec")


def hits_to_list(hits):
    hL = []
    for h in hits:
        hL.append((h.docid, float(h.score)))
    return hL


def write_collection(codes, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "docs.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for code, desc in codes.items():
            f.write(json.dumps({"id": code, "contents": desc})+"\n")
    return len(codes)


def build_index(collection_dir, index_dir, threads=1, overwrite=False):
    if(os.path.exists(index_dir) and len(os.listdir(index_dir)) > 0 and not overwrite):
        print(f"index already exists at {index_dir}, skipping")
        return index_dir
    cmd = [
        sys.executable, "-m", "pyserini.index.lucene",
        "--collection", "JsonCollection",
        "--input", collection_dir,
        "--index", index_dir,
        "--generator", "DefaultLuceneDocumentGenerator",
        "--threads", str(threads),
        "--storePositions", "--storeDocvectors", "--storeRaw",
    ] #same command as mp1, docvectors needed for rm3 and tfidf
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return index_dir


def require_index(index_dir):
    if(not os.path.isdir(index_dir) or len(os.listdir(index_dir)) == 0):
        sys.exit(f"no index at {index_dir}, run python src/build_index.py first")


def make_parent(path):
    parent = os.path.dirname(path)
    if(parent):
        os.makedirs(parent, exist_ok=True)


def fmt(value):
    if(isinstance(value, float)):
        return f"{value:.4f}"
    return str(value)


def write_tsv(path, rows, columns):
    make_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(columns)+"\n")
        for row in rows:
            f.write("\t".join(fmt(row.get(c, "")) for c in columns)+"\n")


def markdown_table(rows, columns):
    lines = ["| "+" | ".join(columns)+" |", "|"+"---|"*len(columns)]
    for row in rows:
        lines.append("| "+" | ".join(fmt(row.get(c, "")) for c in columns)+" |")
    return "\n".join(lines)+"\n"


def load_best_params(path=BEST_PARAMS_FILE):
    if(not os.path.exists(path)): #tune.py hasnt been run yet
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
