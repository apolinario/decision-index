# submissions: add GS1 v1 0.8B / 2B / 4B / 9B (Text Public 0.3)

Hi @apolinario, following #430, we would like to submit the four GS1 v1 checkpoints for Text Public 0.3 validation and request the maintainer-run private evaluation and latency qualification.

| Model and pinned weights | Public 0.3 | Raw index | Scoring output |
|---|---:|---:|---|
| [GS1-0.8B](https://huggingface.co/bigai/GS1-0.8B/tree/b1a29d41b9f39043cfd3444ac830ae5f1dd2a8a6) | 66.16 | 74.64 | [scores.json](https://huggingface.co/datasets/bigai/GS1-Decision-Index-Public-Results/blob/4d1b331e3e35ddb180393061682827250f06f5b0/runs/GS1-0.8B/scores.json) |
| [GS1-2B](https://huggingface.co/bigai/GS1-2B/tree/64c10664493f20379ba1409cc057d30900a243df) | 73.40 | 79.75 | [scores.json](https://huggingface.co/datasets/bigai/GS1-Decision-Index-Public-Results/blob/4d1b331e3e35ddb180393061682827250f06f5b0/runs/GS1-2B/scores.json) |
| [GS1-4B](https://huggingface.co/bigai/GS1-4B/tree/6ce5cbcbfac5615ae18c26f8cf325c4489e9e7f5) | 79.89 | 84.30 | [scores.json](https://huggingface.co/datasets/bigai/GS1-Decision-Index-Public-Results/blob/4d1b331e3e35ddb180393061682827250f06f5b0/runs/GS1-4B/scores.json) |
| [GS1-9B](https://huggingface.co/bigai/GS1-9B/tree/1d665de5b322e26be830ae44dd72c6af5a5d3f58) | 82.19 | 86.06 | [scores.json](https://huggingface.co/datasets/bigai/GS1-Decision-Index-Public-Results/blob/4d1b331e3e35ddb180393061682827250f06f5b0/runs/GS1-9B/scores.json) |

**Coverage.** Each checkpoint was evaluated from scratch on 140,178 successful requests and 312,320 decisions across all 43 displayed benchmarks, of which 37 contribute to the Public index. All four reports have `complete: true`. The runs reused zero historical predictions.

**Engine and reproducibility.** The archived full runs used the native adapter from #430 with a wrapper that loads `compiler.py` from each pinned v1 model snapshot. The published `gs1_release_engine:GS1Engine` combines those components in one file. In a same-device comparison against the original two-file adapter, responses and probabilities matched exactly on 43 public requests per model, covering all 43 benchmarks. The Decision Index kit is pinned to `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`. [Published engine](https://huggingface.co/datasets/bigai/GS1-Decision-Index-Public-Results/blob/4d1b331e3e35ddb180393061682827250f06f5b0/code/gs1_release_engine.py) · [Reproduction and re-scoring instructions](https://huggingface.co/datasets/bigai/GS1-Decision-Index-Public-Results/blob/4d1b331e3e35ddb180393061682827250f06f5b0/README.md)

**Inference settings and hardware.** We used BF16 compute with the original stored parameter dtypes, `reference_batching=false`, caching disabled, and seed 41. Limits were 32,768 context tokens, 131,072 request tokens, 512 questions, 5,120 branches, and 32,768 batch tokens. Each model ran on 16 independent single-device PPU-ZW810E replicas with two CPU threads per replica. The engine processed the full inputs and option sets, used the same prompt construction across benchmarks, and preserved the published weights. The archived timings reflect this parallel evaluation setup.

The complete traces, per-model environments, and parity checks are available at dataset revision [`4d1b331`](https://huggingface.co/datasets/bigai/GS1-Decision-Index-Public-Results/tree/4d1b331e3e35ddb180393061682827250f06f5b0). Thank you for reviewing the submission.
