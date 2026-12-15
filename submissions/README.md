# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Suite | Public index | Hub model | Public results | Engine and kit | Hardware | Inference settings |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| [z3-mini-weekly (2026-w51)](https://huggingface.co/zils-ai/z3-mini-weekly/tree/0f96606e8f2ceb2de8ed0fc142f77fa317769ef5) | Text public 0.3 | 65.95 | [`zils-ai/z3-mini-weekly`](https://huggingface.co/zils-ai/z3-mini-weekly/tree/0f96606e8f2ceb2de8ed0fc142f77fa317769ef5) @ `0f96606` | [`runs/z3-mini-weekly-2026-w51`](https://huggingface.co/datasets/zils-ai/z3-mini-w51-decision-index/tree/542b1c7f2265029e9b5a338d4d03aec55ebec0b2/runs/z3-mini-weekly-2026-w51) | [DI kit](https://github.com/apolinario/decision-index/commit/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d), `d3_engine:D3Engine` (`verify=none`) | NVIDIA H100 80GB HBM3, BF16 backbone, FP32 readout | `d3-code-readout-v1`, noncausal full attention, last-token readout, temperature 1.0, `batch_size=4`, permutation averaging disabled, max 255 choices, no truncation |
