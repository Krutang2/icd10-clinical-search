import math

import numpy as np
import scipy.sparse as sp
from pyserini.index.lucene import LuceneIndexReader

import common


def build_tfidf(index_dir=common.INDEX_DIR):
    reader = LuceneIndexReader(index_dir)
    n_docs = reader.stats()["documents"]
    docids = []
    for i in range(n_docs):
        docids.append(reader.convert_internal_docid_to_collection_docid(i))

    vectors = []
    df = {}
    for docid in docids: #raw term counts, same analyzer as the searchers
        vec = reader.get_document_vector(docid)
        if(vec == None):
            vec = {}
        vectors.append(vec)
        for term in vec:
            df[term] = df.get(term, 0)+1
    #print("debug 9", n_docs, len(df))

    terms = sorted(df)
    vocab = {}
    for i in range(len(terms)):
        vocab[terms[i]] = i
    idf = np.array([math.log((n_docs+1)/df[t]) for t in terms], dtype=np.float64) #idf from week 2, pyserini has no tfidf sim

    rows, cols, vals = [], [], []
    for i, vec in enumerate(vectors):
        for term, tf in vec.items():
            rows.append(i)
            cols.append(vocab[term])
            vals.append(tf*idf[vocab[term]])
    matrix = sp.csr_matrix((vals, (rows, cols)), shape=(n_docs, len(terms)), dtype=np.float64)

    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0 #empty rows just stay 0
    matrix = sp.diags(1.0/norms) @ matrix
    matrix = sp.csr_matrix(matrix)

    return {"docids": docids, "vocab": vocab, "idf": idf, "matrix": matrix, "reader": reader}


def query_vector(model, query):
    if(query == None or query.strip() == ""):
        return {}
    counts = {}
    for term in model["reader"].analyze(query):
        if(term in model["vocab"]):
            counts[term] = counts.get(term, 0)+1
    weights = {}
    for t, c in counts.items():
        weights[t] = c*model["idf"][model["vocab"][t]]
    norm = math.sqrt(sum(w*w for w in weights.values()))
    if(norm == 0):
        return {}
    qV = {}
    for t, w in weights.items():
        qV[t] = float(w/norm)
    return qV


def tfidf_search(model, query, k=1000):
    qvec = query_vector(model, query)
    if(len(qvec) == 0):
        return []
    cols = [model["vocab"][t] for t in qvec]
    weights = np.array([qvec[t] for t in qvec])
    scores = model["matrix"][:, cols] @ weights #cosine is just the dot product since both are unit length
    hit_rows = np.nonzero(scores > 0)[0]
    hits = []
    for i in hit_rows:
        hits.append((model["docids"][i], round(float(scores[i]), 10))) #round off float noise so real ties tie
    hits.sort(key=lambda x: (-x[1], x[0]))
    return hits[:k]


def tfidf_search_all(model, queries, k=1000):
    run = {}
    for q in queries:
        run[q["qid"]] = tfidf_search(model, q["query"], k)
    return run
