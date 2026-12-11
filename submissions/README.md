# Submissions

| model | model repo | results | engine / commit | hardware | inference settings |
|---|---|---|---|---|---|
| Verdin-4B v1.3 | https://huggingface.co/victorbennett/Verdin-4B-v1.3 | https://huggingface.co/datasets/victorbennett/verdin-v1.3-results | `verdin` @ `c726c613100d3aa16091e4013ac5e85a98d1dad9`, `verdin.server` (`/v1/systemone`) | 8 × RTX 5090 | bf16; declared capacity max_state 65,536 / max_branch 66,560 / max_packed 131,072 (nothing truncated, coverage 1.0); `KEV_STATE_BIDIR=8192`; `KEV_NONE_MULT=0.2`; `--attn-chunk-mb 1024 --max-batch-tokens 16384 --max-batch 8 --batch-wait-ms 2 --prefix-cache 0`; head temperature T = 0.7756 fitted on the calibration split (probability calibration only — `choice` argmax and the 0.5 `noul` threshold are unchanged); no per-benchmark prompts, no options removed; declared: none |

Run: `runs/Verdin-4B-v1.3` in the results dataset (two-lineage LoRA soup, r = 32 merged) — public 0.3 suite, `complete: true`, 140,178 requests answered,
public index 73.60 / raw 79.63 (`scores.json`).
