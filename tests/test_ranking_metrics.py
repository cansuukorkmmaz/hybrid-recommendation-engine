from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pytest

from hybridrec.evaluation import metrics
from hybridrec.ranking import minmax_rows, mmr_rerank, top_k, top_k_batch


class TestNormalize:
    def test_rows_scaled_independently(self) -> None:
        out = minmax_rows(np.array([[1.0, 3.0, 2.0], [10.0, 10.0, 10.0]]))
        np.testing.assert_allclose(out, [[0.0, 1.0, 0.5], [0.0, 0.0, 0.0]])

    def test_non_finite_values(self) -> None:
        out = minmax_rows(np.array([[-np.inf, 2.0, 4.0], [np.nan, np.nan, np.nan]]))
        np.testing.assert_allclose(out, [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])

    def test_requires_2d(self) -> None:
        with pytest.raises(ValueError):
            minmax_rows(np.array([1.0, 2.0]))


class TestTopK:
    def test_order_and_exclusion(self) -> None:
        scores = np.array([0.1, 0.9, 0.5, 0.7])
        assert top_k(scores, 2).tolist() == [1, 3]
        exclude = np.array([False, True, False, False])
        assert top_k(scores, 2, exclude=exclude).tolist() == [3, 2]
        assert top_k(scores, 10, exclude=np.array([0, 1])).tolist() == [3, 2]

    def test_ties_are_deterministic(self) -> None:
        assert top_k(np.array([1.0, 1.0, 1.0]), 2).tolist() == [0, 1]

    def test_edge_cases(self) -> None:
        assert top_k(np.array([1.0]), 0).size == 0
        assert top_k(np.array([1.0, 2.0]), 5, exclude=np.array([True, True])).size == 0

    def test_batch(self) -> None:
        scores = np.array([[0.1, 0.9, 0.5], [0.8, -np.inf, 0.2]])
        assert top_k_batch(scores, 2).tolist() == [[1, 2], [0, 2]]
        assert top_k_batch(scores, 0).shape == (2, 0)


class TestMMR:
    @staticmethod
    def _similarity(groups: np.ndarray):  # type: ignore[no-untyped-def]
        def sim(indices: np.ndarray) -> np.ndarray:
            g = groups[indices]
            return (g[:, None] == g[None, :]).astype(float)

        return sim

    def test_zero_diversity_keeps_order(self) -> None:
        cands = np.array([4, 2, 7])
        assert mmr_rerank(
            cands, np.array([3.0, 2.0, 1.0]), lambda i: np.eye(len(i)), 2, 0.0
        ).tolist() == [4, 2]

    def test_diversity_promotes_other_groups(self) -> None:
        groups = np.array([0, 0, 0, 1])  # items 0-2 near-duplicates, item 3 different
        cands = np.array([0, 1, 2, 3])
        rel = np.array([1.0, 0.95, 0.9, 0.5])
        assert mmr_rerank(cands, rel, self._similarity(groups), 2, 0.0).tolist() == [0, 1]
        assert mmr_rerank(cands, rel, self._similarity(groups), 2, 0.7).tolist() == [0, 3]

    def test_constant_relevance_and_bounds(self) -> None:
        cands = np.array([0, 1])
        out = mmr_rerank(cands, np.ones(2), lambda i: np.eye(len(i)), 5, 0.5)
        assert sorted(out.tolist()) == [0, 1]
        with pytest.raises(ValueError):
            mmr_rerank(cands, np.ones(2), lambda i: np.eye(len(i)), 1, 1.5)


class TestMetrics:
    recs: ClassVar[list[int]] = [1, 2, 3, 4]
    relevant: ClassVar[set[int]] = {2, 4, 9}

    def test_precision_recall_hit(self) -> None:
        assert metrics.precision_at_k(self.recs, self.relevant, 4) == 0.5
        assert metrics.recall_at_k(self.recs, self.relevant, 4) == pytest.approx(2 / 3)
        assert metrics.hit_rate_at_k(self.recs, self.relevant, 1) == 0.0
        assert metrics.hit_rate_at_k(self.recs, self.relevant, 2) == 1.0

    def test_average_precision(self) -> None:
        # hits at ranks 2 and 4 -> (1/2 + 2/4) / min(3, 4)
        assert metrics.average_precision_at_k(self.recs, self.relevant, 4) == pytest.approx(1 / 3)

    def test_ndcg(self) -> None:
        dcg = 1 / math.log2(3) + 1 / math.log2(5)
        idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
        assert metrics.ndcg_at_k(self.recs, self.relevant, 4) == pytest.approx(dcg / idcg)
        assert metrics.ndcg_at_k([2, 4, 9], self.relevant, 3) == pytest.approx(1.0)

    def test_empty_relevant(self) -> None:
        for fn in (metrics.recall_at_k, metrics.ndcg_at_k, metrics.average_precision_at_k):
            assert fn(self.recs, set(), 3) == 0.0
        assert metrics.average_precision_at_k([5], {1}, 1) == 0.0

    def test_invalid_k(self) -> None:
        with pytest.raises(ValueError):
            metrics.precision_at_k(self.recs, self.relevant, 0)

    def test_coverage_and_diversity(self) -> None:
        assert metrics.catalog_coverage([[1, 2], [2, 3]], 10) == 0.3
        assert metrics.catalog_coverage([], 0) == 0.0
        assert metrics.intra_list_diversity(np.eye(3)) == 1.0
        assert metrics.intra_list_diversity(np.ones((3, 3))) == 0.0
        assert metrics.intra_list_diversity(np.ones((1, 1))) == 0.0
