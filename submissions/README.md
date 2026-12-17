# Submissions

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Inference settings | Declared limits |
|---|---|---:|---|---|---|---|---|
| Adjudex-9B v6 ([`newsbang/adjudex-9b-v6`](https://huggingface.co/newsbang/adjudex-9b-v6/tree/713de623dec035316b91fda10aa7d0267c29efed) @ `713de62`) | 0.3 | 70.06 | [`runs/adjudex-9b-v6`](https://huggingface.co/datasets/newsbang/decision-index-results/tree/588305628dae4152afa360ca405640b42d5472f3/runs/adjudex-9b-v6) | kit engine `http` against the model repo's `/v1/systemone` server (`source/`, `python -m autojev.server`, the Perplexity Decider v1.1 server unchanged), model `jev-latest`; kit `25c6ec7`, unmodified runner and scorer | NVIDIA A800 80GB | BF16; one forward pass per question, nothing generated; calibration temperature from `decision_config.json`; default server settings | question branches over 8,192 tokens are rejected (HTTP 422, no truncation): 345 requests, 30 of them scored |
