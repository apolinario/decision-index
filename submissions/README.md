# SingVL S1 27B

Please evaluate SingVL S1 27B on Text and Vision using the unchanged [SingVL S1 4B adapter from #436](https://huggingface.co/inclusionAI/SingVL_S1_4B/tree/dd9fcbe2412068def01666b1d1a443e412f11214/inference) with [27B weights](https://huggingface.co/inclusionAI/SingVL_S1_27B/tree/0987fe2146768fc0532450a447825fb4b087bd3a). The [evaluation release](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/ced7ce0232967486f5fb47061e25158c186dc188) bundles the adapter and the public predictions.

Use `inference.engine:D3Engine` from the evaluation release with its defaults for both panels. Pass the absolute 27B checkpoint path, `device=cuda:0` and the suite's `image_root` for relative references. The engine uses BF16, prefix-bidirectional full attention, causal Gated DeltaNet and no KV cache. It batches questions within each Text request up to 65,536 padded tokens.

The original public Text run used Scheme1 v2 on 16 PPU-ZW810E replicas with PyTorch 2.9.0 and Transformers 5.2.0. [Text](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/7740aaead723f3b4525343ac943863e8a79855b7/runs/text) scored 75.76 on 140,178 requests.

[Vision](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/ced7ce0232967486f5fb47061e25158c186dc188/runs/vision) scored 84.3352 on 12,210 requests using the bundled adapter on eight PPU-ZW810E devices with a 1,638,400-pixel cap per image. [Public Vision latency](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/blob/ced7ce0232967486f5fb47061e25158c186dc188/runs/vision/environment.json) was 534.6 ms median, 653.2 ms mean and 955.5 ms at P80, measured one request at a time per device.

See the [evaluation guide](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/blob/ced7ce0232967486f5fb47061e25158c186dc188/README.md) for the [pinned Decision Index kit](https://github.com/apolinario/decision-index/tree/f5a6e4fd85fed05e77878dfc4966d0568bfb45ec), suite preparation and rescoring.
