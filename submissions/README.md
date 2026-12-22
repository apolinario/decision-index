# Model submissions

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Declared limits |
|---|---|---:|---|---|---|---|
| [Seligo2-31B](https://huggingface.co/OmniJev/Seligo2-31B/tree/42061e001bd3c8defa5a472f01ac29930aff4b10) | 0.3 | 74.20 | [scores.json](https://huggingface.co/datasets/OmniJev/onejev-decision-index-results/blob/1b0ecb26b5a18c54c82c646461df937489c31f90/runs/seligo2-31b-r2/scores.json) | kit `http` engine against `flide serve` ([Flide](https://github.com/OmniJev/Flide) 0.2.5, PyPI; torch 2.14.1+cu126, transformers 5.24.1), bf16, `--planners 8`; runner and scorer `25c6ec7` | 1x H200, sixteen requests at a time | none; nothing truncated, none unsupported |
