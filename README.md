# Uncertainty Quantification in Large Language Models

Research code for the **UQ in LLMs** project at the [iRisk Lab](https://asrm.illinois.edu/), University of Illinois Urbana-Champaign, Fall 2026.

### Author

Sheroz Khan, supervised by Prof. Zhiyu (Frank) Quan.

### Abstract

Large language models can generate confident-sounding outputs that are factually wrong. This project investigates uncertainty quantification methods that detect such failures, starting with semantic entropy (Farquhar et al., Nature 2024) and extending to input-side paraphrase sensitivity (Xin et al., NeurIPS 2026) and domain-shift-aware conformal prediction for specialized (actuarial, insurance) text.

### Repository Structure

```
irisk-uq-llm/
├── configs/              # Experiment configs (model, hyperparameters)
├── data/
│   ├── raw/              # Raw question sets, API responses
│   └── processed/        # Cleaned datasets with labels
├── doc/                  # Paper notes, meeting notes
├── notebooks/
│   ├── weekly/           # Weekly notebooks submitted to Prof. Quan
│   └── exploration/      # Scratch analysis and prototyping
├── reports/
│   ├── figures/          # Generated plots and diagrams
│   └── presentations/    # Slide decks
├── scripts/              # Standalone run scripts
├── src/
│   ├── generation/       # LLM sampling (Ollama, API wrappers)
│   ├── clustering/       # NLI-based semantic clustering
│   ├── evaluation/       # Metrics, comparison frameworks
│   └── utils/            # Shared helpers
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

### Setup

```bash
# Clone
git clone https://github.com/ksheroz/irisk-uq-llm.git
cd irisk-uq-llm

# Install dependencies
pip install -r requirements.txt

# Install Ollama (https://ollama.com/download)
ollama pull gemma3:4b
```

### Weekly Progress

| Week | Focus | Key Finding |
|------|-------|-------------|
| 1 | Farquhar et al. (2024): math, implementation, pilot | SE correctly flags uncertain outputs |
| 2 | Hard questions + naive string entropy baseline | NLI clustering adds real value over string matching |
| 3 | Insurance domain shift | NLI fails on numerical equivalence (70% vs 0.7) |
| 4 | Sample efficiency: how many N? | N=7-10 practical minimum |
| 5 | Prompting strategies (CoT, self-verify) | CoT and self-verify reduce SE |
| 6 | PA Score (Xin et al. 2026) conceptual mapping | Input-side complement to output-side SE |
| 7 | Input paraphrase sensitivity experiment | SE stable for confident Qs, variable for ambiguous Qs |

### Key References

- Farquhar, S., Kossen, J., Kuhn, L., and Gal, Y. (2024). Detecting Hallucinations in Large Language Models Using Semantic Entropy. *Nature*, 630, 625-630.
- Kuhn, L., Gal, Y., and Farquhar, S. (2023). Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation. *ICLR 2023*.
- Kossen, J. et al. (2024). Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs. arXiv:2406.15927.
- Lin, Z. et al. (2025). Domain-Shift-Aware Conformal Prediction for Large Language Models. arXiv:2510.05566.
- Xin, Y., Ren, Z., and Barber, D. (2026). Paraphrase-Aggregated Conformal Prediction for LLMs. *NeurIPS 2026*. arXiv:2610.04239.

### License

MIT
