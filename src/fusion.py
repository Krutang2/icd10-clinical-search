def rrf(rankings, k=60, depth=1000):
    scores = {}
    for ranking in rankings:
        for r, (docid, _score) in enumerate(ranking[:depth], 1):
            scores[docid] = scores.get(docid, 0.0)+1.0/(k+r) #rrf, only the rank matters
    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return fused[:depth]


def rrf_runs(runs, k=60, depth=1000):
    qids = []
    seen = set()
    for run in runs:
        for qid in run:
            if(qid not in seen): #first seen order
                seen.add(qid)
                qids.append(qid)
    fused = {}
    for i in range(len(qids)):
        rL = []
        for run in runs:
            rL.append(run.get(qids[i], []))
        fused[qids[i]] = rrf(rL, k=k, depth=depth)
    return fused
