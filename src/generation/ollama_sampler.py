"""Ollama-based LLM sampling for UQ experiments."""

import requests
from typing import List, Optional


def generate_samples(
    question: str,
    n: int = 10,
    model: str = "gemma3-diverse",
    endpoint: str = "http://localhost:11434/api/generate",
    temperature: float = 1.5,
    max_tokens: int = 150,
) -> List[str]:
    """Generate n samples from Ollama for a given question."""
    samples = []
    for _ in range(n):
        try:
            resp = requests.post(
                endpoint,
                json={
                    "model": model,
                    "prompt": f"Answer concisely: {question}",
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
                timeout=30,
            )
            if resp.status_code == 200:
                samples.append(resp.json().get("response", "").strip())
        except Exception:
            continue
    return samples


def generate_paraphrases(
    question: str,
    n_paraphrases: int = 5,
    model: str = "gemma3:4b",
    endpoint: str = "http://localhost:11434/api/generate",
) -> List[str]:
    """Generate n paraphrases of the input question using Ollama."""
    prompt = (
        f"Rephrase the following question {n_paraphrases} different ways. "
        f"Each rephrasing must preserve the exact same meaning and expected answer. "
        f"Vary vocabulary, sentence structure, and phrasing. "
        f"Return ONLY the rephrasings, one per line, numbered 1 through {n_paraphrases}.\n\n"
        f"Question: {question}"
    )
    try:
        resp = requests.post(
            endpoint,
            json={"model": model, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.7, "num_predict": 300}},
            timeout=30,
        )
        if resp.status_code == 200:
            text = resp.json().get("response", "")
            lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
            paraphrases = []
            for l in lines:
                cleaned = l.lstrip("0123456789.-) ").strip()
                if cleaned and "?" in cleaned:
                    paraphrases.append(cleaned)
            if len(paraphrases) >= n_paraphrases:
                return paraphrases[:n_paraphrases]
    except Exception:
        pass
    return []
