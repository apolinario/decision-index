# SingVL S1 27B · Decision Index 0.3 Text

Please evaluate [SingVL S1 27B](https://huggingface.co/inclusionAI/SingVL_S1_27B/tree/0987fe2146768fc0532450a447825fb4b087bd3a) on the **Text** board. The Decision Index 0.3 public Text score is **75.76** across 140,178 successful requests.

[Public results](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/ced7ce0232967486f5fb47061e25158c186dc188/runs/text) · [Scores](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/blob/ced7ce0232967486f5fb47061e25158c186dc188/runs/text/scores.json) · [Run settings](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/blob/ced7ce0232967486f5fb47061e25158c186dc188/runs/text/environment.json) · [Inference code](https://huggingface.co/datasets/echoxvf/SingVL_S1_27B-DI-results/tree/ced7ce0232967486f5fb47061e25158c186dc188/inference) · [Decision Index kit](https://github.com/apolinario/decision-index/tree/f5a6e4fd85fed05e77878dfc4966d0568bfb45ec)

The public run used Scheme1 v2 on 16 PPU-ZW810E devices with PyTorch 2.9.0 and Transformers 5.2.0. It scored each question independently with a 65,536-token limit, temperature 1 and the original option order.

For evaluation, use `inference.engine:D3Engine` from the linked release with BF16, bidirectional full attention, causal Gated DeltaNet and KV caching disabled. The engine batches independent questions from the same request with a budget of 65,536 padded tokens.
