"""UQ metrics: semantic entropy, naive entropy, stability measures."""

import math
from typing import List
import numpy as np


def compute_semantic_entropy(clusters: List[List[str]], n_total: int) -> float:
    """Discrete semantic entropy: H = -sum p(C_k) log p(C_k)."""
    if n_total == 0:
        return 0.0
    entropy = 0.0
    for cluster in clusters:
        p = len(cluster) / n_total
        if p > 0:
            entropy -= p * math.log(p)
    return entropy


def naive_string_entropy(generations: List[str]) -> float:
    """Shannon entropy over unique strings (no NLI clustering)."""
    n = len(generations)
    if n == 0:
        return 0.0
    counts = {}
    for g in generations:
        counts[g] = counts.get(g, 0) + 1
    entropy = 0.0
    for count in counts.values():
        p = count / n
        if p > 0:
            entropy -= p * math.log(p)
    return entropy


def paraphrase_stability(se_values: List[float]) -> dict:
    """Compute stability metrics across paraphrase SE values."""
    arr = np.array(se_values)
    mean_se = float(np.mean(arr))
    std_se = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    cv = std_se / mean_se if mean_se > 0 else 0.0
    return {
        "mean_se": round(mean_se, 4),
        "std_se": round(std_se, 4),
        "cv": round(cv, 4),
        "range": round(float(np.max(arr) - np.min(arr)), 4),
    }
