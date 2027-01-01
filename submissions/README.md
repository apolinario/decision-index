# Submissions

## Malaiwah — Flare (Hyperflare) SM120 decision cores

Four submission lines for the public 0.3 suite. All four runs are complete
(`scores.json` → `"complete": true`, `counts: {"ok": 140178}`) and were scored with this
kit's `score` on suite edition 0.3. The engine is Hyperflare (Flare), commit `0a22968e`
(NVIDIA/hyperflare-inference#1674), with the signed SM120 decision cores from
local-inference-lab/hyperflare-blackwell-recipes#941.

| Model | Model repo (Hub) | Results | Engine / commit | Hardware | Inference settings |
|---|---|---|---|---|---|
| vLLM-SR d3-mini (4B), Flare `gb202` BF16 | [https://huggingface.co/malaiwah/d3-mini-FLARE](https://huggingface.co/malaiwah/d3-mini-FLARE) (`gb202`) | [`runs/flare-d3-mini-gb202-bf16/scores.json`](https://huggingface.co/datasets/malaiwah/decision-index-results/blob/main/runs/flare-d3-mini-gb202-bf16/scores.json) | Flare `0a22968e` | 1× RTX PRO 6000 Blackwell (SM120, 96 GB) | `/v1/systemone` over HTTP; stateless ENCODE core (deterministic score readout, no sampling); 24 concurrent workers |
| vLLM-SR d3-mini (4B), Flare `gb202-compact` MXFP8 | [https://huggingface.co/malaiwah/d3-mini-FLARE](https://huggingface.co/malaiwah/d3-mini-FLARE) (`gb202-compact`) | [`runs/flare-d3-mini-gb202-compact-mxfp8/scores.json`](https://huggingface.co/datasets/malaiwah/decision-index-results/blob/main/runs/flare-d3-mini-gb202-compact-mxfp8/scores.json) | Flare `0a22968e` | 1× RTX PRO 6000 Blackwell (SM120, 96 GB) | `/v1/systemone` over HTTP; stateless ENCODE core (deterministic score readout, no sampling); 24 concurrent workers |
| NVIDIA-Nemotron-3.5-Decision-8B, Flare `gb202` BF16 | [https://huggingface.co/malaiwah/NVIDIA-Nemotron-3.5-Decision-8B-FLARE](https://huggingface.co/malaiwah/NVIDIA-Nemotron-3.5-Decision-8B-FLARE) (`gb202`) | [`runs/flare-nemotron-3.5-decision-8b-gb202-bf16/scores.json`](https://huggingface.co/datasets/malaiwah/decision-index-results/blob/main/runs/flare-nemotron-3.5-decision-8b-gb202-bf16/scores.json) | Flare `0a22968e` | 1× RTX PRO 6000 Blackwell (SM120, 96 GB) | `/v1/systemone` over HTTP; stateless ENCODE core (deterministic score readout, no sampling); 24 concurrent workers |
| NVIDIA-Nemotron-3.5-Decision-8B, Flare `gb202-compact` NVFP4 | [https://huggingface.co/malaiwah/NVIDIA-Nemotron-3.5-Decision-8B-FLARE](https://huggingface.co/malaiwah/NVIDIA-Nemotron-3.5-Decision-8B-FLARE) (`gb202-compact`) | [`runs/flare-nemotron-3.5-decision-8b-gb202-compact-nvfp4/scores.json`](https://huggingface.co/datasets/malaiwah/decision-index-results/blob/main/runs/flare-nemotron-3.5-decision-8b-gb202-compact-nvfp4/scores.json) | Flare `0a22968e` | 1× RTX PRO 6000 Blackwell (SM120, 96 GB) | `/v1/systemone` over HTTP; stateless ENCODE core (deterministic score readout, no sampling); 24 concurrent workers |

Full artifacts (scores.json, index.json, benchmark-summary.json, environment.json,
status.json, results.jsonl.gz) are in the dataset
[malaiwah/decision-index-results](https://huggingface.co/datasets/malaiwah/decision-index-results),
one directory per run under `runs/`.

**Declared capacity limits.** Core context is 65,536 tokens per request. Option count per
question is bounded by the core's `SCORE_F32` width (up to min(S, 1024) choices; 10 score
levels). Nothing was truncated: every result is `ok`.

**How the runs were served.** `flare run --gpus 0 --no-advertise <signed core>` with the
decision template contract, then the `http` engine of this kit against the local
`/v1/systemone` endpoint.
