# Decision Index submissions

| Model | Suite | Public index | Hub model | Public results | Engine and kit | Hardware | Inference settings |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| VLX-Decide-1.0-27B | Text public 0.3 | 75.02 | [Model](https://huggingface.co/omlab/VLX-Decide-1.0-27B/tree/5c8fef9daaefd222d59c668db23518ccc39ea4de) | [Results](https://huggingface.co/datasets/omlab/vlx-decide-di-results/tree/main/runs/vlx-decide-v1.0-27b-di-text-0.3-20261130) | [DI kit](https://github.com/apolinario/decision-index/commit/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d), HTTP `/v1/systemone` | 8 × NVIDIA H100 80 GB, one replica per GPU | Batch size 1, last-token pointer pooling, permutation averaging disabled, noncausal full attention, temperature 1.0, FP32 readout, max 255 choices per question, no truncation |
