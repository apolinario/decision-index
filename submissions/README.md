# SingVL S1 27B · Decision Index 0.3 Vision

Please evaluate [SingVL S1 27B](https://huggingface.co/inclusionAI/SingVL_S1_27B/tree/0987fe2146768fc0532450a447825fb4b087bd3a) on the **Vision** board. The Decision Index 0.3 public Vision score is **84.3352** across 12,210 successful requests.

[Public results](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/ced7ce0232967486f5fb47061e25158c186dc188/runs/vision) · [Scores](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/blob/ced7ce0232967486f5fb47061e25158c186dc188/runs/vision/vision-scores.json) · [Run settings](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/blob/ced7ce0232967486f5fb47061e25158c186dc188/runs/vision/environment.json) · [Inference code](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/ced7ce0232967486f5fb47061e25158c186dc188/inference) · [Decision Index kit](https://github.com/apolinario/decision-index/tree/f5a6e4fd85fed05e77878dfc4966d0568bfb45ec)

The public run used `inference.engine:D3Engine` on eight PPU-ZW810E devices with PyTorch 2.10.0, Transformers 5.13.1 and flash-linear-attention 0.5.2. Each device processed one request at a time. Images retained their aspect ratio with a cap of 1,638,400 pixels per image. The engine accepts up to four images and 10,000 input tokens per request.

For evaluation, use `inference.engine:D3Engine` from the linked release with BF16, bidirectional full attention, causal Gated DeltaNet and KV caching disabled. Pass the suite directory as `image_root` when using relative image paths.
