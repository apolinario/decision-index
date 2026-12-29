# Model submissions

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware / how run | Declared limits |
|---|---|---:|---|---|---|---|
| [tiny-decision-1.1b](https://huggingface.co/AdelZakirov/tiny-decision-1.1b/tree/50e358fcb54c7f07122aa27e9bb948349a01f63a) (new) | 0.3 | 64.10 | [scores.json](https://huggingface.co/datasets/AdelZakirov/tiny-decision-1.1b-decision-index/blob/8f9c97b29343831c581a7c17ad149d3e2a928fb9/runs/tiny-decision-1.1b/scores.json) | `index_engine:Small` (in the model repo); kit `25c6ec7` | complete run (kit pipeline), 1× NVIDIA H100 NVL, bf16, one request at a time | text only; prompts over 32,768 tokens and questions with more than 588 options are refused, no truncation; 0 unsupported |
