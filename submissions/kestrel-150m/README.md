# Kestrel 150M

Kestrel 150M ([`ericlewis/kestrel-150m`](https://huggingface.co/ericlewis/kestrel-150m/tree/8d72f7fc595791d93709f465dfee811b87dd2eda) @ `8d72f7fc`, Apache-2.0) is a 157.85M-parameter bidirectional encoder decision model (UltraBERT 24L x 768H + `T=2` recurrent candidate-conditioned evidence refinement `HerbRRecurrentHead` + `LayerScalarMix` + zero-init gated `StateCosineResidualHead`) that scores `choice`, `noul`, and `score` questions in a single forward pass (`0` generated tokens, `torch.compile` CUDA-Graph `p50 = 2.65 ms`).

Initialized from Apache-2.0 `vllm-sr/vela3.1-pico-150m` and trained with frozen-anchor KL (`0.75`), lower-16-layer freezing, executable 10-grammar counterfactual + whole-case contradiction supervision, and zero-toxic replay (`toxic_after == 0`). Zero `testforge` imports required.

## Run

```bash
pip install -r <(curl -sL https://huggingface.co/ericlewis/kestrel-150m/raw/8d72f7fc595791d93709f465dfee811b87dd2eda/requirements.txt)
PYTHONPATH="submissions/kestrel-150m" python -m decision_index pipeline \
  --edition 0.3 \
  --engine kestrel_engine:KestrelEngine \
  --option model=ericlewis/kestrel-150m \
  --option revision=8d72f7fc595791d93709f465dfee811b87dd2eda \
  --option max_seq_len=32768 \
  --option orders=1 \
  --out runs/kestrel-150m-v1
```

## Submitted run & settings

- **Results:** [`ericlewis/kestrel-decision-index-results`](https://huggingface.co/datasets/ericlewis/kestrel-decision-index-results/tree/d478624f8de6df46e9a876e8d5cef117aeae906b/runs/kestrel-150m-v1) @ `d478624f` — public 0.3 index **49.20** (raw `62.25`, breadth `46.08`), `complete: true`, run totals: `140,603 ok`, `17 unsupported`, `0 errors` across `140,620` total run requests (`140,178` post-exclusion scored-suite requests, `coverage = 1.000`).
- **Calibration (`fixed-1k`, `zero_bias=True`):** `macro_case_acc = 55.49`, `ECE = 0.0285` using bundled `calib.json` (`choice T=1.0`, `noul T=2.8, b=0.0`).
- **Hardware:** 8x NVIDIA RTX 5090 (sharded 1 GPU/process).
- **Settings:** `bfloat16` backbone autocast + `float32` recurrent/readout/state-cosine heads, `orders=1`, `max_seq_len=32768`, `on_overflow="error"`, bundled `calib.json`.
- **Limits:** Text only, `32,768` max input tokens, no truncation (`Unsupported` on overflow).
