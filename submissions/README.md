# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Suite | Public index | Hub model | Public results | Engine and kit | Hardware | Inference settings |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| [z3-lite-weekly (2026-w51)](https://huggingface.co/zils-ai/z3-lite-weekly/tree/7808ad3783b5329204b4b1d6c8bc323d8fd503df) | Text public 0.3 | 52.75 | [`zils-ai/z3-lite-weekly`](https://huggingface.co/zils-ai/z3-lite-weekly/tree/7808ad3783b5329204b4b1d6c8bc323d8fd503df) @ `7808ad3` | [`runs/z3-lite-weekly-2026-w51`](https://huggingface.co/datasets/zils-ai/z3-lite-w51-decision-index/tree/1f1a3f6c15cd31aa149302743f566da805a8b54a/runs/z3-lite-weekly-2026-w51) | [DI kit](https://github.com/apolinario/decision-index/commit/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d), `d3_engine:D3Engine` (`verify=none`) | NVIDIA H100 80GB HBM3, BF16 backbone, FP32 readout | `d3-code-readout-v1`, noncausal full attention, last-token readout, temperature 1.0, `batch_size=8`, permutation averaging disabled, max 255 choices, no truncation |
