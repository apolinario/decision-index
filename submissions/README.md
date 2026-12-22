# Model submissions

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Declared limits |
|---|---|---:|---|---|---|---|
| [SysOne-Micro-v1](https://huggingface.co/sulabhkatiyar/SysOne-Micro-v1/tree/1724d44c269a046dc6e4f24ac56aae412da7b8fc) | 0.3 | 42.74 public, 57.40 raw | [runs/sysone-micro-v1-e3](https://huggingface.co/datasets/sulabhkatiyar/SysOne-Micro-v1-decision-index/tree/05644fe0fa4a8bfe9a8b8c16827d8f65f4bb28aa/runs/sysone-micro-v1-e3) ([scores.json](https://huggingface.co/datasets/sulabhkatiyar/SysOne-Micro-v1-decision-index/blob/05644fe0fa4a8bfe9a8b8c16827d8f65f4bb28aa/runs/sysone-micro-v1-e3/scores.json)) | `sysone_micro.engine:SysOneMicroEngine` (standalone `sysone_micro` package 1.2.0, engine defaults, 7,999 tokens); kit `25c6ec7` | CPU or small GPU (see model card) | text only; refuses requests longer than 7,999 tokens (no truncation); 8 unsupported; [exact settings and notes](sysone-micro-v1/README.md) |
