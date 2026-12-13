# Model submissions

| Model | Edition | Decision Index | Complete results | Engine / commit | Hardware | Declared limits |
|---|---|---:|---|---|---|---|
| [SysOne-Micro-v1](https://huggingface.co/sulabhkatiyar/SysOne-Micro-v1/tree/c42ec86ee25f2133c685c3bcb01aa57b8e59bba9) | 0.3 | [36.71 public, 52.12 raw](https://huggingface.co/datasets/sulabhkatiyar/SysOne-Micro-v1-decision-index/blob/5bfde33099b6a79caf3ff9127db24454b0e2f62a/runs/sysone-micro-v1/scores.json) | `sysone_micro.engine:SysOneMicroEngine` (standalone `sysone_micro` package, defaults `a2p`, 7,999 tokens); kit `25c6ec7` | 1 x NVIDIA RTX 2070 Max-Q (8 GB laptop GPU), fp32, one request at a time; latency median 24.16 ms (our measurement, not the maintainers') | text only; refuses requests longer than 7,999 tokens (no truncation), 8 unsupported; [exact settings and notes](sysone-micro-v1/README.md) |
