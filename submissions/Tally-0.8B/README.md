# Tally-0.8B

Tally-0.8B ([`chen9z/Tally-0.8B`](https://huggingface.co/chen9z/Tally-0.8B/tree/2cf55fdf01a95ed1b529e9aef917df039502d795) @ `2cf55fd`, Apache-2.0) is a cold-start fine-tune of [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B) @ `2fc0636`. The vision tower and LM head are replaced by a 255-slot linear readout (`nn.Linear(1024, 255, bias=False)`) reading the final prompt token in one forward pass (`0` generated tokens), with `noncausal_full` bidirectional attention in the 6 full-attention layers and causal recurrence in the 18 Gated DeltaNet layers.

## Run

`tally_engine.py` in the model repository provides `tally_engine:TallyEngine` (in-process) and `python tally_engine.py serve` (`POST /v1/systemone`). Installing `flash-linear-attention` and `causal-conv1d` enables `transformers`'s fused CUDA/Triton kernels for the 18 Gated DeltaNet layers.

```bash
pip install -e ".[transformers]" flash-linear-attention causal-conv1d
curl -sSLO https://huggingface.co/chen9z/Tally-0.8B/raw/2cf55fdf01a95ed1b529e9aef917df039502d795/tally_engine.py
PYTHONPATH="." python -m decision_index pipeline \
  --edition 0.3 \
  --suite-dir suite-0.3 \
  --engine tally_engine:TallyEngine \
  --option model=chen9z/Tally-0.8B \
  --option revision=2cf55fdf01a95ed1b529e9aef917df039502d795 \
  --option max_input_tokens=32768 \
  --option token_budget=16384 \
  --out runs/Tally-0.8B
```

## Submitted run & settings

- Results: [`chen9z/Tally-0.8B-decision-index-results`](https://huggingface.co/datasets/chen9z/Tally-0.8B-decision-index-results/tree/846856e6607fa44e4af26c347a558bae80315276/runs/Tally-0.8B) @ `846856e` — public 0.3 index 42.40 (raw 57.41, breadth 39.10), `complete: true`, 140,178 / 140,178 scored requests `ok` (0 unsupported). Rescoring `results.jsonl.gz` with kit `25c6ec7` (`score --edition 0.3`) gives 42.40.
- Hardware: 2 × RTX 3090 (24 GB, 2 shards, 1 GPU per process; kit `model_request_wall_ms` median 47.3 ms, mean 144.3 ms).
- Settings: bf16, PyTorch `sdpa` + `flash-linear-attention`, calibrated `temperature=1.395145` (from `decision_config.json`), original candidate order, `token_budget=16384`.
- Limits: text only, 2–255 options per choice question, 32,768 tokens per encoded question, no truncation (`Unsupported` / HTTP 422 on overflow).
