# Herb-150M (`v1.1.4`)

Herb-150M ([`ericlewis/herb-150m`](https://huggingface.co/ericlewis/herb-150m/tree/6bff1d3c61164c958b8fb79771b16278b7862b41) @ `6bff1d3c`, Apache-2.0) is a 152.9M-parameter bidirectional encoder decision model built on [`dmis-lab/UltraBERT-150M`](https://huggingface.co/dmis-lab/UltraBERT-150M) with a `HybridSetAttentionHead` (`width=384`, 6 heads, FP32) and per-type `LayerScalarMix`. It scores `choice`, `noul`, and `score` questions in a single forward pass (`0` generated tokens).

## Run

```bash
pip install -e ".[transformers]"
PYTHONPATH="submissions/herb-150m" python -m decision_index pipeline \
  --edition 0.3 \
  --engine herb_engine:HerbEngine \
  --option model=ericlewis/herb-150m \
  --option revision=6bff1d3c61164c958b8fb79771b16278b7862b41 \
  --option max_seq_len=32768 \
  --option orders=1 \
  --out runs/herb-150m-v1.1.4
```

## Submitted run & settings

- **Results:** [`ericlewis/herb-150m-decision-index-results`](https://huggingface.co/datasets/ericlewis/herb-150m-decision-index-results/tree/3da5a48633b880fc62b169dac10f771236d1d481/runs/herb-150m-v1.1.4) @ `3da5a48` — public 0.3 index **42.94** (raw 57.20, breadth 38.56), `complete: true`, run totals: `140,603 ok`, `17 unsupported`, `0 errors` across `140,620` total run requests (`140,178` post-exclusion scored-suite requests).
- **Hardware:** 1x NVIDIA GB10 (DGX Spark).
- **Settings:** `bfloat16` backbone, `float32` `HybridSetAttentionHead`, `orders=1`, `max_seq_len=32768`, `on_overflow="error"`, built-in `cal_a`/`cal_b` calibration from `decision_config.json`.
- **Limits:** Text only, `32,768` max input tokens, no truncation (`Unsupported` on overflow).
