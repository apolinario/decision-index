# Model submissions

Submit unique_jev for private Text evaluation

Please evaluate `unique_jev` on the private Text tracks. The model uses a Qwen3.8-27B backbone trained with an in-house curated dataset, followed by checkpoint averaging.

| Item | Details |
|---|---|
| Model | https://huggingface.co/AAYu517/unique_jev |
| Public results | https://huggingface.co/datasets/AAYu517/unique_jev-results/blob/main/runs/unique_jev/scores.json |
| Public suite and score | 0.3; **70.83**; `complete: true` |
| Coverage | 140,620 recorded requests; 140,178 scored requests, all successful |
| Public evaluation hardware | 2 nodes × 8 NVIDIA A800 80GB; 8 concurrent requests per node |
| Precision | BF16 backbone; FP32 decision readout |
| Inference settings | `d3` prompt; noncausal full attention; temperature 1; question batch size 8; permutation averaging off |
| Capacity | No fixed text-length cutoff; no truncation or option filtering; resource failures reported as unsupported |

The original prediction ledger and score files are unchanged. The response alias `unique_jev_retrain_selected` refers to the submitted weights. Original per-node environment and weight identities are retained with the run.

The checkpoint runtime is included in the model repository. The Public run used the local `d3` multi-GPU wrapper; its Git commit was not recorded. The provided single-request adapter `unique_jev_engine:UniqueJevEngine` uses the same checkpoint runtime and carries over the local wrapper's 8192 padded-token batching limit and OOM batch-size retry. The model and runtime revision is `cfa1dee76e4e01f30bc3accc6466ddeff321c516`; the results revision is `a51e1fe43ee5d127baa310b372a1ad85db8649bb`.

After installing the official kit and the model's `requirements.txt`, download the model to `model/` and run:

```bash
PYTHONPATH="$PWD/model" python -m decision_index pipeline \
  --edition 0.3 \
  --engine unique_jev_engine:UniqueJevEngine \
  --option model="$PWD/model" \
  --option model_name=unique_jev \
  --option device=cuda:0 \
  --option batch_size=8 \
  --option max_batch_tokens=8192 \
  --option permutation_average=0 \
  --out runs/unique_jev
```

Private scores and the required single-request RTX PRO 6000 latency measurement are pending maintainer evaluation.

