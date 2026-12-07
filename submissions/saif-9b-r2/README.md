# Saif 9B r2

Full fine-tune of Qwen3.5-9B (base revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`), Decision Index 0.3 public run **69.48** (raw 76.81), 140178 scored requests, complete=true, 0 unsupported.

- Model: [GyrTech/saif-9b-r2](https://huggingface.co/GyrTech/saif-9b-r2/tree/5cb7cae4c75cbb70897f46c5447ebeb02b19d9e2)
- Results: [GyrTechnology/decision-index-results](https://huggingface.co/datasets/GyrTechnology/decision-index-results) path `runs/saif-9b-r2`; [provenance](https://huggingface.co/datasets/GyrTechnology/decision-index-results/blob/b10e3013ffcd70f499b89c36cae1a043b0ffeec8/runs/saif-9b-r2/submission-provenance.json)
- Engine: `decision_index_engine:SaifEngine` (`decision_index_engine.py` sha256 `34077bc86b57965d326b229950d34cef4b2e0dc7540af302670fa373962b62ea`), shipped in the model repository; readout serving head, bf16, K=1, bidirectional attention, joint reading, single pass, no prefix caching, no truncation, no generation, one process, batch=1.
- Runtime: torch 2.8.0+cu128, transformers 5.17.0; kit commit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`; command recorded in the provenance file.
- Hardware: 1 x NVIDIA RTX PRO 6000 Blackwell (96 GB); request latency median 51.5 ms, mean 132.0 ms, p80 94.2 ms, p95 240.1 ms (in-process wall time, 140620 ok requests).
- Checkpoint: frozen `cooldown-0004/resume-512`; the engine re-verifies all file hashes against `receipt.json` at load time.
