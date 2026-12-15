# Herb-R 150M (`v1`)

Herb-R 150M ([`ericlewis/herb-r-150m`](https://huggingface.co/ericlewis/herb-r-150m/tree/d613fadaf50c4d598cf3167a6d1afd9020810023) @ `d613fada`, Apache-2.0) is a 157.55M-parameter bidirectional encoder decision model (`HerbFoundation` / UltraBERT 24L x 768H + `T=2` recurrent candidate-conditioned evidence refinement `HerbRRecurrentHead` + `LayerScalarMix`) that scores `choice`, `noul`, and `score` questions in a single forward pass (`0` generated tokens, CUDA-graph `p50 = 2.45 ms`).

Initialized from Apache-2.0 `vllm-sr/vela3.1-pico-150m` and trained with `vela3.1-pico-380m`, `vela3.1-fast`, `GLiDE-9B` soft targets, and pure-gold CE; final checkpoint averages 3 trajectories (`0.40 * stage18/step_400 + 0.35 * stage17/c2_final + 0.25 * stage16/step_1200`). Zero `testforge` imports required.

## Run

```bash
pip install -r <(curl -sL https://huggingface.co/ericlewis/herb-r-150m/raw/d613fadaf50c4d598cf3167a6d1afd9020810023/requirements.txt)
PYTHONPATH="submissions/herb-r-150m" python -m decision_index pipeline \
  --edition 0.3 \
  --engine herb_r_engine:HerbREngine \
  --option model=ericlewis/herb-r-150m \
  --option revision=d613fadaf50c4d598cf3167a6d1afd9020810023 \
  --option max_seq_len=32768 \
  --option orders=1 \
  --out runs/herb-r-150m-v1
```

## Submitted run & settings

- **Results:** [`ericlewis/herb-150m-decision-index-results`](https://huggingface.co/datasets/ericlewis/herb-150m-decision-index-results/tree/56e6e4eebe61aeeda218bf77c968390c855a345d/runs/herb-r-150m-v1) @ `56e6e4e` — public 0.3 index **49.17** (raw `62.21`, breadth `46.13`), `complete: true`, run totals: `140,603 ok`, `17 unsupported`, `0 errors` across `140,620` total run requests (`140,178` post-exclusion scored-suite requests, `coverage = 1.000`).
- **Calibration (`fixed-3k`, `zero_bias=True`):** `ECE = 0.0482`, `Brier = 0.2093` using bundled `calib.json` (`choice T=0.95`, `noul T=2.8, b=0.0`).
- **Hardware:** 8x NVIDIA RTX 5090 (sharded 1 GPU/process).
- **Settings:** `bfloat16` backbone autocast + `float32` recurrent/readout heads, `orders=1`, `max_seq_len=32768`, `on_overflow="error"`, bundled `calib.json`.
- **Limits:** Text only, `32,768` max input tokens, no truncation (`Unsupported` on overflow).
