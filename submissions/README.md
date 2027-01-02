# Submissions

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Inference settings | Declared limits |
|---|---|---:|---|---|---|---|---|
| decision-think-v1.0-4B, 4.70B parameters ([`SeoJHeasdw/decision-think-v1.0-4B`](https://huggingface.co/SeoJHeasdw/decision-think-v1.0-4B/tree/46da85d16c820450443a1fd7b98174100b8cccc7) @ `46da85d`) | 0.3 | 67.64 | [`runs/decision-think-v1.0-4B`](https://huggingface.co/datasets/SeoJHeasdw/decision-index-results/tree/43036175df680d668f25906064583e613ab6e102/runs/decision-think-v1.0-4B) | `fast_engine:FastThinkEngine` from the model repo; kit `25c6ec7`, unmodified runner and scorer | Apple M5 Ultra (full run); one RTX PRO 6000 (latency: mean 568 ms on 1,500 public requests) | BF16; `mode=compiled`; one pass per question, plus a greedy note of at most 600 tokens and a second pass when the gate asks for it | no `score` questions; at most 255 options and 32,768 tokens per question, no truncation: 0 requests affected |
