"""NLI-based semantic clustering for Semantic Entropy."""

from typing import List
from transformers import pipeline


_nli_pipe = None


def _get_nli_pipe():
    global _nli_pipe
    if _nli_pipe is None:
        _nli_pipe = pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-base",
            device=-1,
        )
    return _nli_pipe


def check_entailment(premise: str, hypothesis: str) -> str:
    """Check NLI relation between premise and hypothesis."""
    pipe = _get_nli_pipe()
    result = pipe(f"{premise} [SEP] {hypothesis}", truncation=True)
    return result[0]["label"].lower()


def are_semantically_equivalent(s_a: str, s_b: str, context: str = "") -> bool:
    """Check bidirectional entailment."""
    if context:
        s_a = f"{context} {s_a}"
        s_b = f"{context} {s_b}"
    fwd = check_entailment(s_a, s_b)
    bwd = check_entailment(s_b, s_a)
    return fwd == "entailment" and bwd == "entailment"


def cluster_by_meaning(generations: List[str], context: str = "") -> List[List[str]]:
    """Greedy clustering by bidirectional entailment."""
    clusters: List[List[str]] = []
    for gen in generations:
        placed = False
        for cluster in clusters:
            if are_semantically_equivalent(gen, cluster[0], context):
                cluster.append(gen)
                placed = True
                break
        if not placed:
            clusters.append([gen])
    return clusters
