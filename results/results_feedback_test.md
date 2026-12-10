## Simulated accept/reject feedback (Rocchio), residual collection (n = 59 queries, baseline: bm25_residual)

| Method | P@5 | MAP | nDCG@10 | MRR | R@20 | Acc@1 | CatAcc@1 |
|---|---|---|---|---|---|---|---|
| bm25_residual (baseline) | 0.0102 | 0.0332 | 0.0284 | 0.0332 | 0.1186 | 0.0169 | 0.1186 |
| bm25_rocchio_fb_residual | 0.0102 | 0.0483 | 0.0409 | 0.0483 | 0.1356 | 0.0339 | 0.0678 |

* paired t-test p < 0.05; † Wilcoxon signed-rank p < 0.05 (two-sided, each method vs the baseline on the same queries). P@5, MAP, MRR, R@20 and Acc@1 count only the exact code (grade 2) as relevant; nDCG@10 uses the graded labels (2 exact, 1 acceptable); CatAcc@1 = top code has the right 3-character category.
