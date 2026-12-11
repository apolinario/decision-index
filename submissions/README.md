# Model submissions

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Declared limits |
|---|---|---:|---|---|---|---|
| [Seligo2-31B](https://huggingface.co/OmniJev/Seligo2-31B/tree/101fa8062f3d3ae1e194ab4cf08065bd54f53a84) | 0.3 | 73.58 | [scores.json](https://huggingface.co/datasets/OmniJev/onejev-decision-index-results/blob/bae07c775901f44750772f54f1eec039d3f9df08/runs/seligo2-31b/scores.json) | kit `http` engine against `flide serve` ([Flide](https://github.com/OmniJev/Flide) 0.2.3, PyPI; torch 2.14.1+cu126, transformers 5.24.1), bf16, `--planners 8`; runner and scorer `25c6ec7` | 2x H200, eight requests at a time per server | none; nothing truncated, none unsupported |
