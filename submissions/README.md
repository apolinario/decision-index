# SingVL S1 27B

- Panels: Decision Index 0.3 public Text and Vision.
- [Model and native inference engine](https://huggingface.co/inclusionAI/SingVL_S1_27B/tree/70b27f6f80e7566a74ecae8a0470854dae9f77f3)
- [Run both panels and rescore predictions](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/2b885a33024c1ad0147400ad9bfa54f532a6aa07)
- [Decision Index kit](https://github.com/apolinario/decision-index/tree/f5a6e4fd85fed05e77878dfc4966d0568bfb45ec)
- Native engine `inference.engine:D3Engine`, BF16, prefix-bidirectional full attention, causal Gated DeltaNet, KV cache disabled. Vision uses `image_max_pixels=2359296`. Public inference used Scheme1 v2 with 16 independent PPU-ZW810E replicas, each serving one request at a time. The observed maximum was 2,359,296 pixels / 2,304 image tokens per image.
- All 12,210 Vision requests completed successfully. The official scorer reports 84.5116.
- All 140,178 Text requests completed successfully. The official scorer reports 75.76. [Text predictions and official score](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/2b885a33024c1ad0147400ad9bfa54f532a6aa07/runs/text).
