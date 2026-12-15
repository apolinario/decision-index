# Model submissions

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Declared limits |
|---|---|---:|---|---|---|---|
| [SysOne-Micro-v1](https://huggingface.co/sulabhkatiyar/SysOne-Micro-v1/tree/8c0d70752516c0561463bb6e4bca394deeae79c7) | 0.3 | 41.98 public, 56.89 raw | [runs/sysone-micro-v2](https://huggingface.co/datasets/sulabhkatiyar/SysOne-Micro-v1-decision-index/tree/2ecf0dd1281deda7ad0896f67c10030079fdb650/runs/sysone-micro-v2) ([scores.json](https://huggingface.co/datasets/sulabhkatiyar/SysOne-Micro-v1-decision-index/blob/2ecf0dd1281deda7ad0896f67c10030079fdb650/runs/sysone-micro-v2/scores.json)) | `sysone_micro.engine:SysOneMicroEngine` (standalone `sysone_micro` package 2.0.0, engine defaults, 7,999 tokens); kit `25c6ec7` | CPU or small GPU (see model card) | text only; refuses requests longer than 7,999 tokens (no truncation); 8 unsupported; [exact settings and notes](sysone-micro-v1/README.md) |
