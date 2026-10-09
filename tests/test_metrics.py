"""Tests for evaluation metrics."""
import pytest
from coderag.eval.metrics import recall_at_k, precision_at_k, reciprocal_rank, ndcg_at_k


def test_perfect_recall():
    retrieved = ["a", "b", "c"]
    relevant = {"a", "b"}
    assert recall_at_k(retrieved, relevant, 3) == 1.0


def test_zero_recall():
    retrieved = ["x", "y"]
    relevant = {"a", "b"}
    assert recall_at_k(retrieved, relevant, 2) == 0.0


def test_mrr_first_hit():
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert reciprocal_rank(["x", "a", "c"], {"a"}) == pytest.approx(0.5)


def test_ndcg_perfect():
    retrieved = ["a", "b"]
    relevant = {"a", "b"}
    score = ndcg_at_k(retrieved, relevant, 2)
    assert score == pytest.approx(1.0)


def test_precision_at_k():
    assert precision_at_k(["a", "x", "b"], {"a", "b"}, 3) == pytest.approx(2/3)