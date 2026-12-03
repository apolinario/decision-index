# SingVL S1 27B

- Panels: Decision Index 0.3 public Text and Vision.
- [Model and native inference engine](https://huggingface.co/inclusionAI/SingVL_S1_27B/tree/d8282123fdb9a345767477a676bd1e53faded594)
- [Run both panels and rescore predictions](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/414ca53abd908c0bb05edd79c46fa99bee50148a)
- [Decision Index kit](https://github.com/apolinario/decision-index/tree/f5a6e4fd85fed05e77878dfc4966d0568bfb45ec)
- Native engine `inference.engine:D3Engine`, BF16, prefix-bidirectional full attention, causal Gated DeltaNet, KV cache disabled. Vision uses `image_max_pixels=1638400`. Public inference uses 16 independent PPU-ZW810E replicas, each serving one request at a time.
- All 12,210 Vision requests completed successfully. The official scorer reports 84.2976.
- All 140,178 Text requests completed successfully. The official scorer reports 74.50. [Text predictions and official score](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/83fcda582f3f5fdad4656fc04ed07a098185ae67/runs/text).
