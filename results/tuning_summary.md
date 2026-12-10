# Tuning summary (dev split only)

Tuned on 40 dev queries, objective = mean nDCG@10 (ties -> MRR -> first in grid order).

## Best parameters

- bm25: k1=0.9, b=1.0
- ql: mu=5.0
- bm25_rm3: k1=0.9, b=1.0, fb_docs=10, fb_terms=5, original_query_weight=0.7
- ql_rm3: mu=5.0, fb_docs=5, fb_terms=5, original_query_weight=0.7
- bm25_default: k1=0.9, b=0.4 (pyserini default)
- ql_default: mu=1000.0 (pyserini default)
- tfidf_enriched: variant=tabular
- bm25_enriched: variant=full, k1=0.3, b=0.4
- ql_enriched: variant=full, mu=25.0
- bm25_enriched_expand: variant=tabular, k1=0.6, b=1.0
- ql_enriched_expand: variant=tabular, mu=5.0

## Dev scores

| method | nDCG@10 | MRR |
|---|---|---|
| tfidf | 0.1944 | 0.1650 |
| bm25_default | 0.2004 | 0.2092 |
| bm25 | 0.2236 | 0.2155 |
| ql_default | 0.1631 | 0.1544 |
| ql | 0.2082 | 0.2100 |
| bm25_rm3 | 0.2087 | 0.2043 |
| ql_rm3 | 0.2161 | 0.1974 |
| tfidf_enriched | 0.2307 | 0.1641 |
| bm25_enriched | 0.3771 | 0.3913 |
| ql_enriched | 0.3610 | 0.3721 |
| bm25_enriched_expand | 0.5549 | 0.4942 |
| ql_enriched_expand | 0.5284 | 0.4731 |

best Tier 1 = bm25
