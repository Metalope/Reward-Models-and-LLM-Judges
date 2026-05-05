"""Evaluation metrics for reward mechanism comparison."""

import numpy as np
from typing import List, Tuple


def pairwise_rank_accuracy(
    proxy_scores_1: List[float],
    proxy_scores_2: List[float],
    gold_scores_1: List[float],
    gold_scores_2: List[float],
) -> float:
    """Compute pairwise rank accuracy between proxy and gold evaluators.

    Acc = I[argmax_k s_proxy^(k) == argmax_k s_gold^(k)]

    Args:
        proxy_scores_1: Proxy evaluator scores for response set 1
        proxy_scores_2: Proxy evaluator scores for response set 2
        gold_scores_1: Gold evaluator scores for response set 1
        gold_scores_2: Gold evaluator scores for response set 2

    Returns:
        Fraction of pairs where proxy and gold agree on preference ordering
    """
    assert len(proxy_scores_1) == len(proxy_scores_2) == len(gold_scores_1) == len(gold_scores_2)

    correct = 0
    total = len(proxy_scores_1)

    for ps1, ps2, gs1, gs2 in zip(proxy_scores_1, proxy_scores_2, gold_scores_1, gold_scores_2):
        proxy_pref = 1 if ps1 >= ps2 else 2
        gold_pref = 1 if gs1 >= gs2 else 2
        if proxy_pref == gold_pref:
            correct += 1

    return correct / total if total > 0 else 0.0


def ranking_accuracy(scores_chosen: List[float], scores_rejected: List[float]) -> float:
    """Compute ranking accuracy: fraction where chosen > rejected."""
    assert len(scores_chosen) == len(scores_rejected)
    correct = sum(1 for sc, sr in zip(scores_chosen, scores_rejected) if sc > sr)
    return correct / len(scores_chosen) if scores_chosen else 0.0


def agreement_rate(evaluator_a_prefs: List[int], evaluator_b_prefs: List[int]) -> float:
    """Compute agreement rate between two evaluators' preference decisions."""
    assert len(evaluator_a_prefs) == len(evaluator_b_prefs)
    agree = sum(1 for a, b in zip(evaluator_a_prefs, evaluator_b_prefs) if a == b)
    return agree / len(evaluator_a_prefs) if evaluator_a_prefs else 0.0


def compute_confidence_interval(
    accuracies: List[float], confidence: float = 0.95
) -> Tuple[float, float, float]:
    """Compute mean and confidence interval for a list of accuracy values.

    Returns:
        (mean, lower_bound, upper_bound)
    """
    n = len(accuracies)
    mean = np.mean(accuracies)
    se = np.std(accuracies, ddof=1) / np.sqrt(n) if n > 1 else 0.0

    from scipy import stats
    z = stats.norm.ppf((1 + confidence) / 2)

    return float(mean), float(mean - z * se), float(mean + z * se)


def bootstrap_pairwise_accuracy(
    proxy_scores_1: List[float],
    proxy_scores_2: List[float],
    gold_scores_1: List[float],
    gold_scores_2: List[float],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap confidence interval for pairwise rank accuracy.

    Returns:
        (mean_accuracy, lower_95ci, upper_95ci)
    """
    rng = np.random.RandomState(seed)
    n = len(proxy_scores_1)
    accuracies = []

    for _ in range(n_bootstrap):
        indices = rng.choice(n, size=n, replace=True)
        ps1 = [proxy_scores_1[i] for i in indices]
        ps2 = [proxy_scores_2[i] for i in indices]
        gs1 = [gold_scores_1[i] for i in indices]
        gs2 = [gold_scores_2[i] for i in indices]
        acc = pairwise_rank_accuracy(ps1, ps2, gs1, gs2)
        accuracies.append(acc)

    mean_acc = np.mean(accuracies)
    lower = np.percentile(accuracies, 2.5)
    upper = np.percentile(accuracies, 97.5)

    return float(mean_acc), float(lower), float(upper)
