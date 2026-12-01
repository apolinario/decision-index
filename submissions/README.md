# Model submissions

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Declared limits |
|---|---|---:|---|---|---|---|
| [Picky-1.0-30B](https://huggingface.co/radinrad/Picky-1.0-30B/tree/b4112e5d5bd6c800ce7f97befb03656879d8ae26) | 0.3 | 71.42 | [scores.json](https://huggingface.co/datasets/radinrad/Picky-30B-decision-index-results/blob/437b258a89dc6a9df1542f39073a5f6a46b8f24c/runs/picky-1.0-30b/scores.json) | `picky.engines.letter_readout:LetterReadoutEngine` (model repo `engine/` @ `b4112e5d5bd6c800ce7f97befb03656879d8ae26`), LoRA on meta-models/Muse-Glimmer-30B @ `a4e59da`, `answer_prefix= to=user<\|message\|>`, `reasoning_strength=low`, bf16; kit `25c6ec7` (0.3) | NVIDIA A100 80GB, suite in 9 shards (one GPU per process, one request at a time), merged | `choice`/`noul` only; ≤255 options per choice question; ≤131,072-token prompts; no truncation (0 unsupported) |
