# Decision Index submissions

| Model | Suite | Public index | Hub model | Public results | Engine and kit | Hardware | Inference settings |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| VLX-Decide-1.0-2B | Text public 0.3 | 64.48 | [Model](https://huggingface.co/omlab/VLX-Decide-1.0-2B/tree/98db4d82dcea8ae880acf99d512d1d838f184e51) | [Results](https://huggingface.co/datasets/omlab/vlx-decide-di-results/tree/main/runs/vlx-decide-v1.0-2b-di-text-0.3-20261130) | [DI kit](https://github.com/apolinario/decision-index/commit/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d), HTTP `/v1/systemone` | 8 × NVIDIA H100 80 GB, one replica per GPU | Batch size 8, last-token pointer pooling, permutation averaging disabled, noncausal full attention, temperature 1.0, FP32 readout, max 255 choices per question, no truncation |
