# Model submissions

Public results submitted for maintainer review. Private scores and standardized latency are measured by the maintainers.

| Model | Suite | Public index | Hub model | Public results | Engine and kit | Hardware | Inference settings |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| [tinnel-jev-27b](https://huggingface.co/tinnel123/tinnel-jev-27b/tree/09bd19a8672653cfd90937973c5d70a5987d0479) | Text public 0.3 | 73.79 | [`tinnel123/tinnel-jev-27b`](https://huggingface.co/tinnel123/tinnel-jev-27b/tree/09bd19a8672653cfd90937973c5d70a5987d0479) @ `09bd19a` | [`runs/tinnel-jev-27b`](https://huggingface.co/datasets/tinnel123/tinnel-jev-27b-results/tree/0a959ebdf2c321e1a7e546abd6241ea27b7ab6a2/runs/tinnel-jev-27b) | [DI kit](https://github.com/apolinario/decision-index/commit/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d), `d3_engine:D3Engine` / HTTP `/v1/systemone` | Ascend 910B (64GB), BF16 backbone, FP32 readout | `d3-code-readout-v1`, noncausal full attention, last-token readout, temperature 1.02, permutation averaging disabled, max 255 choices, no truncation; [details](tinnel-jev-27b/README.md) |
