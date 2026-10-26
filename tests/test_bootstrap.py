"""Tests for bootstrap confidence intervals."""
from coderag.eval.bootstrap import bootstrap_ci, paired_bootstrap_pvalue
import random

random.seed(42)


def test_ci_contains_mean():
    vals = [0.7, 0.8, 0.75, 0.82, 0.78]
    lo, hi = bootstrap_ci(vals, n_resamples=500)
    mean = sum(vals) / len(vals)
    assert lo <= mean <= hi


def test_ci_empty():
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_pvalue_identical():
    a = [0.5] * 20
    b = [0.5] * 20
    p = paired_bootstrap_pvalue(a, b, n_resamples=100)
    assert p >= 0.0


def test_pvalue_different():
    a = [0.9] * 20
    b = [0.1] * 20
    p = paired_bootstrap_pvalue(a, b, n_resamples=500)
    assert p < 0.05