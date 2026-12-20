# Submissions

One entry per model. Each run must be the complete public 0.3 suite (`scores.json` says
`"complete": true`) and untouched: the results file is re-scored on review. See the
"Submitting a model to the leaderboard" section of the top-level `README.md` for the full
requirements.

## Text board

### Zoellent xjyh-jev-1.5

```text
Model: Zoellent xjyh-jev-1.5
Weights: https://huggingface.co/Zoellent/xjyh-jev-1.5
Results: https://huggingface.co/datasets/Zoellent/decision-index-results/tree/main/runs/xjyh-jev-1.5
Kit: decision_index 0.3 public suite (official main 25c6ec7b, Decision Index 0.4.1 / release-v4)
Engine: decision_index.http, model=xjyh-jev-d1-s200, endpoint=/v1/systemone (StartLux-Prism v1.0.1, Q8_0 GGUF sha256 2431cd7482d6c6046120cac27343d579dfcbea2c508f102808fe3c0467f1c2c1)
Hardware: 8 x NVIDIA H100 80GB (one Prism replica per GPU)
Settings: max_tokens=49152 (7 standard replicas) / max_tokens=81920 (1 big-context replica), mem_fraction=0.9 / 0.97, graph_max_tokens=8192, budget=8192, prefix_cache=0, think_mode=never, max_images=0; decision temperatures choice=1.001516, noul=1.008439, score=1.000004 (global 1.001843)
Declared limits: max context 49152 tokens (standard replica), 81920 tokens (big-context replica); max options 26; no image inputs; no truncation of state or options
Training data: train split only; Decision Index 0.3 suite rows excluded from training; no benchmark test split used

Public index: decision_index=57.98, raw_index=68.17, breadth_skill=57.26 (edition 0.3, suite release-v3, complete=true, coverage=1.0)
```

### Zoellent xjyh-jev-1.4

```text
Model: Zoellent xjyh-jev-1.4
Weights: https://huggingface.co/Zoellent/xjyh-jev-1.4
Results: https://huggingface.co/datasets/Zoellent/decision-index-results/tree/main/runs/xjyh-jev-1.4
Kit: decision_index 0.3
Engine: decision_index.http, model=xjyh-jev-1.4, endpoint=/v1/systemone (StartLux-Prism v1.0.1, Q8_0 GGUF sha256 e10abe2496f412729bac48025197827ff51e27b16f3374ff9d23d32657edff8c)
Hardware: 8 x NVIDIA H100 80GB (one Prism replica per GPU)
Settings: max_tokens=49152 (7 standard replicas) / max_tokens=81920 (1 big-context replica), mem_fraction=0.9 / 0.97, graph_max_tokens=8192, budget=8192, prefix_cache=0, think_mode=never, max_images=0; decision temperatures choice=1.001516, noul=1.008439, score=1.000004 (global 1.001843)
Declared limits: max context 49152 tokens (standard replica), 81920 tokens (big-context replica); max options 26; no image inputs; no truncation of state or options
Training data: train split only; Decision Index 0.3 suite rows excluded from training; no benchmark test split used

Public index: decision_index=57.90, raw_index=68.10, breadth_skill=57.18 (edition 0.3, suite release-v3, complete=true, coverage=1.0)
```

The results dataset is public. A deterministic public rescore with Decision Index 0.4.1 /
`release-v4` is also available under
`runs/xjyh-jev-1.5-0.4.1-public-rescore`; the private Full-score component is run by the
maintainers.

Note: weights and results live under the `Zoellent` organization
(`Zoellent/xjyh-jev-1.4` and `Zoellent/xjyh-jev-1.5`, `Zoellent/decision-index-results`).
