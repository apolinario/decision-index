# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Suite | Public index | Hub model | Public results | Engine and kit | Hardware | Inference settings |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| [autolab-jev-27b](https://huggingface.co/tinnel123/autolab-jev-27b/tree/78d6cc1e93040d239cc908ab7c7c69049d682f2d) | Text public 0.3 | 72.84 | [`tinnel123/autolab-jev-27b`](https://huggingface.co/tinnel123/autolab-jev-27b/tree/78d6cc1e93040d239cc908ab7c7c69049d682f2d) @ `78d6cc1` | [`runs/autolab-jev-27b`](https://huggingface.co/datasets/tinnel123/autolab-jev-27b-results/tree/0c7e99c8ee3fe97410fa775c61eb2cd4fc671877/runs/autolab-jev-27b) | [DI kit](https://github.com/apolinario/decision-index/commit/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d), `d3_engine:D3Engine` / HTTP `/v1/systemone` | Ascend 910B (64GB), BF16 backbone, FP32 readout | `d3-code-readout-v1`, noncausal full attention, last-token readout, temperature 1.02, permutation averaging disabled, max 255 choices, no truncation; [details](autolab-jev-27b/README.md) |
