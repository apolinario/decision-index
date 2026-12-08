# Submissions

Entries for the Decision Index leaderboard. Each row links the model on the Hub,
the results dataset run the maintainers re-score, the engine/source used, and the
hardware and inference settings. Runs must be complete (`scores.json` says
`"complete": true`) and untouched.

| Model | Model repository | Public 0.3 results | Engine / kit commit | Hardware and inference settings |
| --- | --- | --- | --- | --- |
| JEV Pointer Qwen3.6-35B-A3B step300 | [demon473/jev-pointer-qwen3.6-35b-a3b-step300](https://huggingface.co/demon473/jev-pointer-qwen3.6-35b-a3b-step300) | [scores.json](https://huggingface.co/datasets/demon473/decision-index-results/blob/main/runs/jev-pointer-qwen3.6-35b-a3b-step300-public-0.3/scores.json) — public index **38.97**, complete, 124,686 answered / 15,492 unsupported | `jev.archive.decision_index_submission.engine:PointerEngine` (history: 81,366 requests) + `jev.archive.decision_index_submission.xsglang_engine:XsglangPointerEngine` (58,812), same checkpoint; kit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` | Kunlun P800 XPU, native-XPU kernels, BF16; LoRA r8/alpha16, PointerHead 256; marker seed 1234; 16 option markers, 8,192-token context; no truncation or option filtering; over-capacity requests returned as `Unsupported` |
| JEV Pointer Qwen3.8-27B step770 | [demon473/jev-pointer-qwen3.8-27b-step770](https://huggingface.co/demon473/jev-pointer-qwen3.8-27b-step770) | [scores.json](https://huggingface.co/datasets/demon473/decision-index-results/blob/main/runs/jev-pointer-qwen3.8-27b-step770-public-0.3/scores.json) — public index **47.88**, complete, 124,686 answered / 15,492 unsupported | `jev.scripts.evaluation.dense_pointer_engine:DensePointerEngine`; kit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` | Kunlun P800 XPU, native-XPU kernels, BF16; LoRA r8/alpha16, PointerHead 256; marker seed 1234; 16 option markers, 8,192-token context, micro-batch 1; no truncation or option filtering; over-capacity requests returned as `Unsupported` |

## Notes common to both entries

- **Capacity.** Both checkpoints use 16 option-marker embeddings. Each choice
  declares 16 options and an 8,192-token context. Nothing is truncated and no
  candidates are filtered; requests beyond capacity are recorded as the official
  `Unsupported` and count as unanswered (this is the 15,492 unsupported count:
  BANKING77, CLINC150 and other larger candidate sets). Multi-question requests
  are retained.
- **Bases.** step300 base `Qwen/Qwen3.6-35B-A3B` revision
  `345d467b117d1fd5eda9b879a5988de9ae5f47a7` (26/26 weight shards match).
  step770 base `Qwen/Qwen3.8-27B` revision
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (18/18 weight shards match;
  tokenizer/config files byte-identical). Each model repo bundles its exact
  tokenizer, a fixed inference source, per-file SHA-256 manifests and
  `verify_submission_bundle.py`.
- **Reproduction.** Python 3.11+ with an NVIDIA PyTorch build; put the bundle
  root on `PYTHONPATH` and pass `--engine <module:class>` with `--option
  checkpoint=` (bundle) and `--option model_dir=` (exact base), `--option
  max_tokens=8192`. step300 also needs `--option kernel_backend=torch
  --option device=cuda:0`; step770 uses `--option device=0 --option
  micro_batch=1`.
- **Latency.** Timings in the uploaded `scores.json` come from native-XPU Kunlun
  multi-instance runs, not the maintainers' single-process RTX PRO 6000 latency
  measurement. Maintainer CUDA reproduction and the official latency check still
  apply.
- **step300 runtime disclosure.** The step300 public run is a historical mixed
  runtime: `PointerEngine` answered 81,366 requests and `XsglangPointerEngine`
  answered 58,812, on the same checkpoint, adapter and settings. Both engines pass
  the official response validator, every request has exactly one result, and the
  merged file is re-scored unchanged by the official scorer (`engine_counts` are
  recorded in `audit.json`). step770 was produced entirely by `DensePointerEngine`
  (140,178 requests).
- **Verification.** Both uploaded `results.jsonl` files (140,178 requests, 0
  missing, 0 invalid) were re-scored locally with the unmodified official kit
  (`decision-index score --edition 0.3`); the recomputed public index and counts
  match the uploaded `scores.json`.
- Both model repositories are private; access will be granted to the maintainers
  on request.
