# duilesc

Decision Index 0.3 public score: **58.77** (self-run; balanced raw 68.99, breadth skill 57.37). 140,620 requests run, 140,178 scored (`complete: true`), 0 unsupported, 0 errors.

- Model: https://huggingface.co/plantwaterer/duilesc/tree/5d01b505c0b6db703c8f005422f33b2ea93d6e19
- Results: https://huggingface.co/plantwaterer/duilesc/tree/5d01b505c0b6db703c8f005422f33b2ea93d6e19/runs/duilesc-text-0.3
- Training data (CC BY-SA 4.0): https://huggingface.co/datasets/plantwaterer/duilesc-data
- Training and serving recipe (Apache-2.0): https://github.com/plantwaterability/duilesc
- Kit: `apolinario/decision-index` @ `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`.
- Engine: `braid_inkling_engine:Engine`, in-process, from the model repository, no engine options (`--compact`).

## Settings

```bash
uvx --from huggingface_hub hf download plantwaterer/duilesc --revision 5d01b505c0b6db703c8f005422f33b2ea93d6e19 --local-dir duilesc
cd duilesc
bash install.sh
uv run --frozen python -m decision_index run --engine braid_inkling_engine:Engine --compact --out runs/duilesc-text
```

- Single unified Text + Vision model fine-tuned from `thinkingmachines/Inkling-2-Mini` (revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, Apache-2.0; `Inkling2LoopForConditionalGeneration`, 26.39B total / 5.4B active parameters, 24 physical layers executed with `loop_num_passes=3` for 48 effective layers, 128 MoE experts top-8, native 23-layer Vision Tower, zero external OCR).
- Lossless sharded bf16 weights (52.85 GB across 13 shards) with a calibrated 255-way fp32 linear readout (`readout.safetensors`, weight `[255, 2304]`, bias `[255]`, global held-out calibration temperature `T = 1.0450` folded into weight and bias; overall held-out ECE `0.0089` across 11,285 text + vision calibration rows).
- Causal attention with `bidir_codes` prompt layout, exact O(N)-memory tiled relative-position-bias attention, CUDA `grouped_mm` MoE dispatch, and Shared-Prefix KV+Conv `DynamicCache` multi-question branching (`lcp >= 1,024`). Native support for `choice`, `noul`, and `score` up to 255 options; `max_len = 16,384`; no token decoding.
- Hardware: fits on one 96 GB GPU (~52.4 GB runtime VRAM on NVIDIA RTX PRO 6000 Blackwell). Complete 140,620-row run executed in 8 round-robin shards on NVIDIA H200 (1 request at a time per GPU; median 173.7 ms, mean 324.6 ms, p95 631.8 ms); single-GPU sequential latency measured on 1 x NVIDIA RTX PRO 6000 Blackwell 96 GB.
- Latency (1 x NVIDIA RTX PRO 6000 Blackwell, one request at a time, 1,000-row public sample): **median 266.3 ms**, mean 390.1 ms, p90 635.4 ms, p95 738.9 ms, p99 890.9 ms.
- Licence: Apache-2.0 for all weights, engine code, and results (`LICENSE` and `NOTICE` included). All training data sources are permissive or share-alike open datasets (zero NC, zero GPL/AGPL, zero research-only, zero Winoground, zero Hateful Memes; exact details in `plantwaterer/duilesc-data` and the model card).
