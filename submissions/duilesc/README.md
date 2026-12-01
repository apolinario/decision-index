# duilesc

Board: **vision** (Decision Index vision 0.3, public suite). The exact same unified Text + Vision model repository and commit SHA (`5d01b505c0b6db703c8f005422f33b2ea93d6e19`) is submitted simultaneously to the Text board.

- Model: [plantwaterer/duilesc](https://huggingface.co/plantwaterer/duilesc/tree/5d01b505c0b6db703c8f005422f33b2ea93d6e19) (pinned revision `5d01b505c0b6db703c8f005422f33b2ea93d6e19`, Apache-2.0). Fine-tuned from `thinkingmachines/Inkling-2-Mini` (revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, Apache-2.0; 26.39B total / 5.4B active, 24 physical layers x `loop_num_passes=3` = 48 effective layers, 128 MoE experts top-8, native 23-layer Vision Tower). Uniform FP32 self-seed average of 3 independent full-BF16 runs (seeds 501, 502, 503, 3,000 steps each, last 8 ViT layers + merger unfrozen) with a calibrated 255-way fp32 linear readout (`readout.safetensors`, folded `T = 1.0450`).
- **Single model, zero external OCR:** no OCR model or secondary perception model is used. Images are encoded directly by Inkling-2-Mini's native 23-layer Vision Tower.
- Results: [`runs/duilesc-vision-0.3`](https://huggingface.co/plantwaterer/duilesc/tree/5d01b505c0b6db703c8f005422f33b2ea93d6e19/runs/duilesc-vision-0.3) in the same repository at the same revision (`results.jsonl`, `vision-scores.json`, `environment.json`, `status.json`, `vision_verify.json`, `latency.json`).
- Training data (CC BY-SA 4.0): [plantwaterer/duilesc-data](https://huggingface.co/datasets/plantwaterer/duilesc-data)
- Training and serving recipe (Apache-2.0): [plantwaterability/duilesc](https://github.com/plantwaterability/duilesc)
- Engine and options: `braid_inkling_engine:Engine`, no options, `--workers 1 --compact`.
- Kit commit: `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`.
- Hardware: `1 x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB)` for the entire 12,210-row scored run and sequential latency (`--workers 1`, bf16 weights ~52.4 GB VRAM, fp32 readout).
- Resolution: native Inkling-2-Mini processor capped at `max_image_pixels = 1,638,400` (`max_image_tokens = 1,462` across all 12,210 rows).
- Declared limits: supports `choice`, `noul`, and `score`, single and multi-question requests (Shared-Prefix KV+Conv `DynamicCache` branching), 2 to 255 options, `max_len = 16,384`, single forward pass with no token decoding.
- Licence: Apache-2.0 for all weights, engine code, and results (`LICENSE` and `NOTICE` included). All training data sources are permissive or share-alike open datasets (zero NC, zero GPL/AGPL, zero research-only, zero Winoground, zero Hateful Memes; full source and licence manifest in `plantwaterer/duilesc-data`).
- Install: `bash install.sh` from the model repository (`uv sync --frozen`, Python 3.12, CUDA 13.0, plus GPU `selfcheck.py`). Verified clean cold-cache install on NVIDIA RTX PRO 6000 Blackwell Server Edition.

## What this run covers

Complete single-GPU sequential run of all 12,210 rows of the Decision Index Vision 0.3 public suite, all answered (`"complete": true`, `0` errors), executed directly by `braid_inkling_engine:Engine` with zero OCR.

| Metric | Value |
|---|---:|
| Public vision index (all 11 benchmarks, kit scorer) | **71.33** |
| Rows answered | 12,210 / 12,210 |
| Ten benchmarks excluding Winoground | 70.40 |

| Benchmark | Rows | Accuracy (%) | Skill (%) | Weight |
|---|---:|---:|---:|---:|
| CV-Bench | 2,038 | 87.88 | 80.01 | 1.00 |
| BLINK | 961 | 76.38 | 63.43 | 1.00 |
| RealWorldQA | 589 | 76.06 | 60.88 | 1.00 |
| CharXiv | 532 | 83.27 | 77.69 | 1.00 |
| InfographicVQA | 244 | 95.08 | 93.44 | 1.00 |
| Mind2Web | 973 | 91.88 | 89.17 | 1.00 |
| Winoground | 800 | 89.75 | 79.50 | 1.00 |
| KIE (CORD+FUNSD) | 2,465 | 94.89 | 91.58 | 1.00 |
| Moderation (Hateful Memes) | 1,213 | 64.88 | 29.76 | 1.00 |
| R-Bench-M | 665 | 50.08 | 40.08 | 0.50 |
| MMMU-Pro vision | 1,730 | 47.63 | 39.93 | 0.25 |

*(Suite verification note: 11/12 rebuilt vision sets match `images_sha256` byte-for-byte and 12/12 match `n` and `items_sha256`; `full_infovqa` differs only in Pillow 13 vs Pillow 11 JPEG re-encoding, recorded in `runs/duilesc-vision-0.3/vision_verify.json`.)*

**Latency (1 x NVIDIA RTX PRO 6000 Blackwell Server Edition 96 GB, full 12,210-row `--workers 1` run, zero OCR):** median **305.1 ms**, mean **361.4 ms**, p90 499.9 ms, p95 631.1 ms, p99 1,061.3 ms, max 1,402.4 ms (total elapsed 4,413.3 s, ~52.4 GB VRAM).

## Reproducing

```bash
uvx --from huggingface_hub hf download plantwaterer/duilesc --revision 5d01b505c0b6db703c8f005422f33b2ea93d6e19 --local-dir duilesc
cd duilesc
bash install.sh
uv run --frozen python -m decision_index vision pipeline --dir <work>/vision --engine braid_inkling_engine:Engine --workers 1 --compact --out <runs>/duilesc-vision
```
