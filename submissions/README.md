# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Suite | Public index | Hub model | Public results | Engine and kit | Hardware | Inference settings |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| [z3-flash-weekly (2026-w51)](https://huggingface.co/zils-ai/z3-flash-weekly/tree/3d95ee56b6f9b42bbf0d964c89ebd90f4c007eff) | Text public 0.3 | 70.15 | [`zils-ai/z3-flash-weekly`](https://huggingface.co/zils-ai/z3-flash-weekly/tree/3d95ee56b6f9b42bbf0d964c89ebd90f4c007eff) @ `3d95ee5` | [`runs/z3-flash-weekly-2026-w51`](https://huggingface.co/datasets/zils-ai/z3-flash-w51-decision-index/tree/a41816a395f33ffc34f90b18d9db441197d23fff/runs/z3-flash-weekly-2026-w51) | [DI kit](https://github.com/apolinario/decision-index/commit/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d), `d3_engine:D3Engine` (`verify=none`) | NVIDIA H100 80GB HBM3, BF16 backbone, FP32 readout | `d3-code-readout-v1`, noncausal full attention, last-token readout, temperature 1.0, `batch_size=2`, permutation averaging disabled, max 255 choices, no truncation |
