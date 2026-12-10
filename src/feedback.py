import math

import common

DEFAULTS = {"n_shown": 10, "alpha": 1.0, "beta": 0.75, "gamma": 0.15}


def simulate_user(base_hits, rels, n_shown=10):
    accepted = []
    rejected = []
    for docid, score in base_hits[:n_shown]: #user only looks at the top n_shown
        if(rels.get(docid, 0) >= 1): #grade 1 or 2 counts as accept
            accepted.append(docid)
        else:
            rejected.append(docid)
    return accepted, rejected


def doc_vector(reader, docid):
    vec = reader.get_document_vector(docid)
    if(vec == None):
        return {}
    return vec


def l2_normalize(vec):
    norm = math.sqrt(sum(v*v for v in vec.values()))
    if(norm == 0):
        return dict(vec)
    nV = {}
    for t, v in vec.items():
        nV[t] = v/norm
    return nV


def mean_vector(vecs):
    total = {}
    for vec in vecs:
        for t, v in vec.items(): #missing terms just count as 0
            total[t] = total.get(t, 0.0)+v
    if(len(vecs) == 0):
        return total
    return {t: v/len(vecs) for t, v in total.items()}


def rocchio_weights(query, accepted, rejected, reader, alpha=1.0, beta=0.75, gamma=0.15): #rocchio from week 5
    qC = {}
    for t in reader.analyze(query):
        qC[t] = qC.get(t, 0)+1
    qH = l2_normalize(qC)

    aL = []
    for i in range(len(accepted)):
        aL.append(l2_normalize(doc_vector(reader, accepted[i])))
    rL = []
    for i in range(len(rejected)):
        rL.append(l2_normalize(doc_vector(reader, rejected[i])))
    aM = mean_vector(aL)
    rM = mean_vector(rL)

    weights = {}
    for t, v in qH.items():
        weights[t] = weights.get(t, 0.0) + alpha*v
    for t, v in aM.items():
        weights[t] = weights.get(t, 0.0)+beta*v
    for t, v in rM.items():
        weights[t]=weights.get(t, 0.0) - gamma*v

    return {t: w for t, w in weights.items() if w > 0} #negative terms cant go in a should query


def weighted_query(weights, field="contents"):
    from pyserini.pyclass import autoclass
    from pyserini.search.lucene import querybuilder

    JTerm = autoclass("org.apache.lucene.index.Term")
    JTermQuery = autoclass("org.apache.lucene.search.TermQuery")
    should = querybuilder.JBooleanClauseOccur["should"].value
    builder = querybuilder.get_boolean_query_builder()
    for term in sorted(weights): #sorted so the query is built the same way every time
        tq = JTermQuery(JTerm(field, term))
        builder.add(querybuilder.get_boost_query(tq, float(weights[term])), should)
    return builder.build()


def feedback_search(searcher, reader, query, accepted, rejected, k=1000, alpha=1.0, beta=0.75, gamma=0.15):
    weights = rocchio_weights(query, accepted, rejected, reader, alpha, beta, gamma) #searcher already set up by caller, dont touch it
    if(len(weights) == 0):
        return []
    hits = searcher.search(weighted_query(weights), k=k)
    return common.hits_to_list(hits)


def feedback_run(searcher, reader, queries, base_run, qrels, k=1000, n_shown=10,
                 alpha=1.0, beta=0.75, gamma=0.15):
    run = {}
    for i in range(len(queries)):
        qid = queries[i]["qid"]
        bH = base_run.get(qid, [])
        accepted, rejected = simulate_user(bH, qrels.get(qid, {}), n_shown) #judgments come from qrels
        run[qid] = feedback_search(searcher, reader, queries[i]["query"], accepted, rejected, k, alpha, beta, gamma)
        #print(qid, len(accepted), len(rejected)) #debug 11
    return run


def seen_docs(base_run, n_shown=10):
    return {qid: set(d for d, s in hits[:n_shown]) for qid, hits in base_run.items()}


def residual_run(run, seen): #residual collection, drop what the user already saw
    out = {}
    for qid, hits in run.items():
        drop = seen.get(qid, set())
        rH = []
        for d, s in hits:
            if(d not in drop):
                rH.append((d, s))
        out[qid] = rH
    return out


def residual_qrels(qrels, seen):
    out = {}
    for qid, rels in qrels.items():
        drop = seen.get(qid, set())
        left = {d: g for d, g in rels.items() if d not in drop}
        if(any(g == 2 for g in left.values())): #need at least one exact code left
            out[qid] = left
    return out
