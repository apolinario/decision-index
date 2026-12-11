# sleabhac

Board: **vision** (Decision Index vision 0.3, public suite). The exact same unified Text + Vision model repository and commit SHA (`16c4ae279e6391d684ef486853f5b1b9e119b634`) is submitted simultaneously to the Text board (PR #632).

- Model: [plantwaterer/sleabhac](https://huggingface.co/plantwaterer/sleabhac/tree/16c4ae279e6391d684ef486853f5b1b9e119b634) (pinned revision `16c4ae279e6391d684ef486853f5b1b9e119b634`, Apache-2.0). Fine-tuned from `Qwen/Qwen3.8-27B` (revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, Apache-2.0; 48 causal Gated DeltaNet + 16 bidirectional full-attention layers, unfrozen ViT + merger, 2-pass damped refinement loop on layers `[24, 44)` with `loop_eta = 0.22474`, calibrated 255-way FP32 linear readout `readout.safetensors` sha256 `6f5f4e2d7eaf4e3a868cbf107cd8714ea84e30c05615119ceea15e85c6a6e007`, `T = 0.97`). Uniform FP32 average (`WiSE-FT lambda = 0.0`) of 3 independent full-BF16 FSDP2 runs (seeds 101, 202, 303; 3,200 steps each).
- **Two-component Vision system:** on Vision requests, unmodified official ONNX exports of `PP-OCRv5` mobile (`PaddlePaddle/PP-OCRv5_mobile_det_onnx` @ `e6f4fa85f00e168c862bc462aebca69eef9b3d3d` and `PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx` @ `3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b`, Apache-2.0, bundled under `ocr_models_onnx/`) run concurrently on the same GPU via `onnxruntime-gpu` (`CUDAExecutionProvider`, `ORT_ALGO=HEURISTIC`), and OCR time is included inside every latency measurement below. Zero OCR runs on Text requests.
- Results: [`runs/sleabhac-vision-0.3`](https://huggingface.co/plantwaterer/sleabhac/tree/16c4ae279e6391d684ef486853f5b1b9e119b634/runs/sleabhac-vision-0.3) in the same repository at the same revision (`results.jsonl`, `vision-scores.json`, `environment.json`, `status.json`, `vision_verify.json`, `latency.json`).
- Training and serving code (Apache-2.0): [plantwaterability/sleabhac](https://github.com/plantwaterability/sleabhac)
- Engine and options: `sleabhac_engine:Engine`, no options, `--workers 1 --compact`.
- Kit commit: `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`.
- Hardware: `1 x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)` for the entire 12,210-row scored run and sequential latency (`--workers 1`, bf16 weights + live ONNX-GPU PP-OCRv5, ~55.4 GB VRAM).
- Resolution: native Qwen3.8-27B ViT capped at `max_pixels = 1,638,400` per single image (`DEFAULT_MAX_PIXELS_SINGLE = 1600 * 32 * 32`).
- Declared limits: supports `choice`, `noul`, and `score`, single and multi-image requests, 2 to 255 options, `max_len = 65,536`, single forward pass on Vision with no token decoding (`gate_vis_entropy = 0.0`).
- Licence & lineage: Apache-2.0 for all weights and engine code (`LICENSE` and `NOTICE` included). Zero Decision Index competitor submissions were merged or used as teachers. Vision training data (~396k gold rows, **zero Winoground images** - Winoground is strictly zero-shot) includes our prior `ug1c_nc` manifest (which contains upstream non-commercial/research-only vision datasets alongside permissive sources) plus open multi-image/meme/chart/document splits; full attribution and terms are documented in `NOTICE` and the model card.
- Install: `bash install.sh` from the model repository (`uv sync --frozen`, Python 3.12, CUDA 13.0, plus GPU `selfcheck.py`; requires system `libgl1` and `libglib2.0-0`).

## What this run covers

Complete single-GPU sequential run of all 12,210 rows of the Decision Index Vision 0.3 public suite, all answered (`"complete": true`, `0` errors), verified byte-for-byte (`vision_verify.json`: `"ok": true` across all 11 benchmarks including Winoground).

| Metric | Value |
|---|---:|
| Public vision index (all 11 benchmarks, kit scorer) | **82.23** |
| Rows answered | 12,210 / 12,210 |
| Winoground *(zero-shot)* | 86.75 skill (93.38% acc) |

| Benchmark | Rows | Accuracy (%) | Skill (%) | Weight |
|---|---:|---:|---:|---:|
| CV-Bench | 2,038 | 91.46 | 85.92 | 1.00 |
| BLINK | 961 | 86.37 | 78.90 | 1.00 |
| RealWorldQA | 589 | 84.21 | 74.20 | 1.00 |
| CharXiv | 532 | 89.29 | 85.71 | 1.00 |
| InfographicVQA | 244 | 99.18 | 98.91 | 1.00 |
| Mind2Web | 973 | 96.09 | 94.79 | 1.00 |
| Winoground *(zero-shot)* | 800 | 93.38 | 86.75 | 1.00 |
| KIE (CORD+FUNSD) | 2,465 | 97.93 | 96.59 | 1.00 |
| Moderation (Hateful Memes) | 1,213 | 79.31 | 58.62 | 1.00 |
| R-Bench-M | 665 | 62.41 | 54.88 | 0.50 |
| MMMU-Pro vision | 1,730 | 61.33 | 55.65 | 0.25 |

**Latency (1 x NVIDIA RTX PRO 6000 Blackwell Server Edition 96 GB, full 12,210-row `--workers 1` run, live ONNX-GPU PP-OCRv5 included):** **median 455.8 ms**, **mean 504.0 ms**, **p80 768.4 ms**, p90 934.6 ms, p95 1,080.2 ms, p99 1,324.2 ms (~55.4 GB VRAM).

## Reproducing

```bash
uvx --from huggingface_hub hf download plantwaterer/sleabhac --revision 16c4ae279e6391d684ef486853f5b1b9e119b634 --local-dir sleabhac
cd sleabhac
bash install.sh
uv run --frozen python -m decision_index vision pipeline --dir <work>/vision --engine sleabhac_engine:Engine --workers 1 --compact --out <runs>/sleabhac-vision
```
