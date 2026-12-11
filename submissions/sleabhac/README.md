# sleabhac

Decision Index 0.3 public score: **71.97** (self-run; `raw_index` 78.61). 140,620 requests run, 140,178 scored (`complete: true`), 0 unsupported, 0 errors.

- Model: https://huggingface.co/plantwaterer/sleabhac/tree/16c4ae279e6391d684ef486853f5b1b9e119b634
- Results: https://huggingface.co/plantwaterer/sleabhac/tree/16c4ae279e6391d684ef486853f5b1b9e119b634/runs/sleabhac-text-0.3
- Training and serving code (Apache-2.0): https://github.com/plantwaterability/sleabhac
- Kit: `apolinario/decision-index` @ `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`.
- Engine: `sleabhac_engine:Engine`, in-process, from the model repository, no engine options (`--compact`).

## Settings

```bash
uvx --from huggingface_hub hf download plantwaterer/sleabhac --revision 16c4ae279e6391d684ef486853f5b1b9e119b634 --local-dir sleabhac
cd sleabhac
bash install.sh
uv run --frozen python -m decision_index run --engine sleabhac_engine:Engine --compact --out runs/sleabhac-text
```

- Single unified Text + Vision checkpoint fine-tuned from `Qwen/Qwen3.8-27B` (revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, Apache-2.0; 48 causal Gated DeltaNet + 16 bidirectional full-attention layers, unfrozen ViT + merger). On Text requests, zero OCR code is invoked.
- 2-pass damped mid-layer refinement loop on layers `[24, 44)` (`loop_eta = 0.22474`, zero extra backbone parameters) with a calibrated 255-way FP32 linear readout (`readout.safetensors`, sha256 `6f5f4e2d7eaf4e3a868cbf107cd8714ea84e30c05615119ceea15e85c6a6e007`, held-out calibration temperature `T = 0.97` in `q38_config.json`).
- Context-first shared-prefix `TwoPassLoopCache` (`ctx_first_shared`) for multi-question requests (`M >= 2`) plus entropy-gated reversed-option 2nd pass on uncertain small-batch choice questions (`gate_text_entropy = 0.25`, <= 4 questions, <= 8,192 tokens). Natively supports `choice`, `noul`, and `score` up to 255 options; `max_len = 65,536`; no autoregressive token decoding.
- Hardware: fits on one 96 GB GPU (~57.3 GB VRAM on NVIDIA RTX PRO 6000 Blackwell). Complete 140,620-row scored run executed in 8 round-robin shards on NVIDIA H200 (median 213.4 ms, mean 313.1 ms, p95 945.8 ms); single-GPU sequential latency measured on 1 x NVIDIA RTX PRO 6000 Blackwell 96 GB.
- Latency (1 x NVIDIA RTX PRO 6000 Blackwell, one request at a time, 1,000-row public sample): **median 121.5 ms**, **mean 266.8 ms**, **p80 337.1 ms**, p90 456.4 ms, p95 636.0 ms, p99 1,248.1 ms.
- Licence & lineage: Apache-2.0 for all weights and engine code (`LICENSE` and `NOTICE` included). Zero Decision Index competitor models were merged or used as teachers. Published weights are the uniform FP32 average (`WiSE-FT lambda = 0.0`) of 3 independent full-BF16 FSDP2 runs from stock `Qwen/Qwen3.8-27B` (seeds 101, 202, 303; 3,200 steps each). Full text and vision training source disclosures (including MiMo-V2.6-Pro-RL offline soft targets, Stockfish/Loom exact oracles, permissive public train splits, CLINC150 train+val only with zero test/oos_test, and non-commercial upstream vision datasets in the vision subset) are documented in `NOTICE` and the model card.
