"""Bootstrap confidence intervals and paired significance tests."""
from __future__ import annotations
import random
import statistics


def bootstrap_ci(values: list[float], n_resamples: int = 1000, ci: float = 0.95) -> tuple[float, float]:
    """95% bootstrap confidence interval for the mean."""
    if not values:
        return (0.0, 0.0)
    means = []
    for _ in range(n_resamples):
        sample = random.choices(values, k=len(values))
        means.append(statistics.mean(sample))
    means.sort()
    lo = int((1 - ci) / 2 * n_resamples)
    hi = int((1 + ci) / 2 * n_resamples)
    return (means[lo], means[min(hi, len(means) - 1)])


def paired_bootstrap_pvalue(a: list[float], b: list[float], n_resamples: int = 10000) -> float:
    """Paired bootstrap significance test: p-value for H0: mean(a) == mean(b)."""
    if len(a) != len(b) or not a:
        return 1.0
    mean_a = statistics.mean(a)
    mean_b = statistics.mean(b)
    observed = mean_a - mean_b
    if observed == 0.0:
        return 1.0
    grand_mean = (mean_a + mean_b) / 2
    a_null = [x - mean_a + grand_mean for x in a]
    b_null = [y - mean_b + grand_mean for y in b]
    count = 0
    for _ in range(n_resamples):
        idx = random.choices(range(len(a)), k=len(a))
        sa = statistics.mean(a_null[i] for i in idx)
        sb = statistics.mean(b_null[i] for i in idx)
        if abs(sa - sb) >= abs(observed):
            count += 1
    return count / n_resamples