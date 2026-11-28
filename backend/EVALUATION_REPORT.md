# Retrieval evaluation status

**The pooled benchmark has no current metrics.** The original report incorrectly treated an incomplete relevance set as closed-world. Its raw output is preserved in `EVALUATION_RESULTS_LEGACY_INVALIDATED.json` for audit, but is invalid for current comparisons. A separate, fully labeled synthetic smoke set is documented in the [README](../README.md#offline-retrieval-comparison).

The corrected qrels workflow is open-world and uses a pooled candidate set. `data/retrieval_judgment_pool.json` contains 187 top-10 pooled query/job pairs across keyword, dense, weighted, RRF and Cross-Encoder systems. Grades, reviewer IDs and rationales are pending independent annotation. The evaluator exits without computing metrics until all pooled pairs are graded and all tested system top-10 results are covered.

See `README.md` for the annotation steps and evaluation command.
