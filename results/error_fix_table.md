## Which method fixes which error type (20 failed test queries of bm25)

| Error type | n | tfidf | bm25_default | bm25 | ql_default | ql | bm25_rm3 | ql_rm3 | bm25_expand | ql_expand | dense | hybrid | tfidf_enriched | bm25_enriched | ql_enriched | bm25_enriched_expand | ql_enriched_expand | hybrid_enriched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Abbreviation or lay term | 17 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 2 (7) | 2 (6) | 5 (9) | 2 (6) | 0 (1) | 2 (4) | 2 (5) | 1 (6) | 2 (7) | 4 (8) |
| Near-neighbor confusion | 3 | 0 (0) | 0 (1) | 0 (1) | 0 (1) | 0 (1) | 0 (1) | 0 (1) | 0 (1) | 0 (1) | 2 (3) | 2 (2) | 0 (1) | 1 (1) | 1 (1) | 0 (1) | 0 (1) | 1 (3) |
| Missing detail | 0 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| Bad label | 0 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| All | 20 | 0 (0) | 0 (1) | 0 (1) | 0 (1) | 0 (1) | 0 (1) | 0 (1) | 2 (8) | 2 (7) | 7 (12) | 4 (8) | 0 (2) | 3 (5) | 3 (6) | 1 (7) | 2 (8) | 5 (11) |

Cell = queries where the method ranks an exact code first (in parentheses: an exact code in the top 5).
