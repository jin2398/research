"""Limit ranking inference batches inside a dedicated CT process."""

from contextlib import contextmanager


@contextmanager
def batched_evaluation(batch_size: int = 4096):
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    import numpy as np
    from src.evaluation import evaluate_retrieval_ranking

    original_ranker = evaluate_retrieval_ranking.Ranker

    class BatchedRanker(original_ranker):
        def predict(self, sparse, dense):
            count = len(sparse)
            if len(dense) != count:
                raise ValueError("Sparse and dense row counts differ")
            if count <= batch_size:
                return super().predict(sparse, dense)

            first_ctr, first_cvr = super().predict(
                sparse[:batch_size], dense[:batch_size]
            )
            ctr = np.empty(count, dtype=first_ctr.dtype)
            cvr = np.empty(count, dtype=first_cvr.dtype)
            ctr[:batch_size], cvr[:batch_size] = first_ctr, first_cvr
            for start in range(batch_size, count, batch_size):
                end = min(start + batch_size, count)
                batch_ctr, batch_cvr = super().predict(
                    sparse[start:end], dense[start:end]
                )
                ctr[start:end], cvr[start:end] = batch_ctr, batch_cvr
            return ctr, cvr

    evaluate_retrieval_ranking.Ranker = BatchedRanker
    try:
        yield
    finally:
        evaluate_retrieval_ranking.Ranker = original_ranker