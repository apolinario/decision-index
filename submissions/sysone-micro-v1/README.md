# SysOne-Micro-v1

[sulabhkatiyar/SysOne-Micro-v1](https://huggingface.co/sulabhkatiyar/SysOne-Micro-v1/tree/1724d44c269a046dc6e4f24ac56aae412da7b8fc) is a 68.9M-parameter encoder. It scores every answer option of a typed question. It is a single model. It was started from [jhu-clsp/ettin-encoder-68m](https://huggingface.co/jhu-clsp/ettin-encoder-68m) (MIT) and trained on public datasets. The model card lists the public datasets and their licences. The engine is the standalone `sysone_micro` package. The package is pinned. It needs no `transformers` and no server.

The engine version is 1.2.0. The model repository keeps the name SysOne-Micro-v1. The weights are pinned by the full revision above. The results folder is `runs/sysone-micro-v1-e3`.

| | SysOne-Micro-v1 |
|---|---:|
| Decision Index 0.3, public index | 42.74 (raw 57.40) |
| Requests | 140,178 scored: 140,170 `ok`, 8 `unsupported`, 0 errors (`"complete": true`) |
| Parameters | 68,937,219 |
| Weights | `model.safetensors`, sha256 `1c2fa6e444b4bdb76d9b62f40341332ab653100fd07bfcb84f9b605a9df5738d` |
| Context | 7,999 tokens. Longer requests are refused as `Unsupported`. Nothing is truncated. |
| Results | [runs/sysone-micro-v1-e3](https://huggingface.co/datasets/sulabhkatiyar/SysOne-Micro-v1-decision-index/tree/05644fe0fa4a8bfe9a8b8c16827d8f65f4bb28aa/runs/sysone-micro-v1-e3) (compact files, `results.jsonl.gz`, no suite text) |

## What changed from the previous update

- The weights are new. They come from further training of the same model. The config, tokenizer and calibration are the same files as in the previous update.
- The default yes/no offset is now `noul_offset=0.9565219473675112`. It was 0.95. It was fitted on a separate development panel.
- The engine steps are the same as in the previous update: deterministic solvers for code-output questions (CRUXEval), BBH-style puzzles, chess questions and chord questions, a per-request BM25 fusion for retrieval questions, a check of tool arguments and a constant offset for yes/no answers.
- The code solver runs the request code in a sandboxed subprocess as a non-root user.
- The pip dependency `chess==1.10.0` (python-chess, GPL-3.0) is unchanged. It is not vendored.
- The previous update (public index 41.98) stays available at model revision `8c0d70752516c0561463bb6e4bca394deeae79c7` and in the dataset folder `runs/sysone-micro-v2`.
- The first submission stays available at model revision `v1` (tag, commit `c42ec86ee25f2133c685c3bcb01aa57b8e59bba9`) and in the dataset folder `runs/sysone-micro-v1`.

## Per-area results

| Area | Score (skill x 100) |
|---|---:|
| Tools | 62.33 |
| Knowledge | 27.84 |
| Language | 33.48 |
| Retrieval | 55.90 |
| Arts | 43.06 |

The per-benchmark values are in `runs/sysone-micro-v1-e3/scores.json` and `benchmark-summary.json`.

## Reproduce

```sh
hf download sulabhkatiyar/SysOne-Micro-v1 --revision 1724d44c269a046dc6e4f24ac56aae412da7b8fc --local-dir sysone-micro-v1
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.0.2 pydantic==2.13.5 tokenizers==0.22.2 safetensors==0.7.0 huggingface_hub==1.11.0 httpx==0.28.1
pip install chess==1.10.0      # python-chess, GPL-3.0, used only by the chess solver
pip install "decision-index @ git+https://github.com/apolinario/decision-index@25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"
pip install --no-deps ./sysone-micro-v1/package      # the package sources: https://huggingface.co/sulabhkatiyar/SysOne-Micro-v1/tree/1724d44c269a046dc6e4f24ac56aae412da7b8fc/package
python -c "import chess, sysone_micro.engine, sysone_micro.cascade.sandbox, sysone_micro.cascade.chess3_solver, sysone_micro.cascade.chord_solver, sysone_micro.cascade.bbh_struct, sysone_micro.cascade.bbh_lang, decision_index.engines; assert chess.__version__ == '1.10.0'; print('import ok')"
python -m decision_index pipeline --edition 0.3 --engine sysone_micro.engine:SysOneMicroEngine \
  --option model_dir=sysone-micro-v1 --compact --out runs/sysone-micro-v1-e3
```

The engine defaults are the settings of the scored results. No other options are needed beyond `model_dir`. The defaults are the input layout `v22c` (it renders requests like the first layout `a2p`), context 7,999, cascade `crux+bbh+chess3+chord+bbh2`, fusion `route:v1`, argument check `argcheck=v1` and yes/no offset `noul_offset=0.9565219473675112`. `environment.json` records them. The result rows have a `benchmark_origin` string, "Jev-adapted benchmarks". This is the board's own label for those benchmarks.

The model was trained with this input layout. In this layout:

- A two-option polar question is asked as a yes/no question. The answer is mapped back to the two original options.
- The option keys are not shown for other choice questions.
- If a request has no separate text but has one shared instruction, the instruction body is moved into the text field.

Every option receives a probability. `validate` passes on the original questions.

## The run

- Kit: `25c6ec7`, edition 0.3. The runner and scorer are unchanged. The results cover all 140,178 scored requests. They come from a full run of the new weights with the engine's post-steps applied. The yes/no offset was fitted on a separate development panel.
- Suite: We rebuilt the suite from the harness at `25c6ec7`. We used the one-line revert of upstream commit `2d7791c` (SGD history copied per row; see issue #274). With this revert, the SGD rows are byte-identical to the frozen suite. The rebuilt `selected-rows` file has the canonical uncompressed sha256 `b2b56d6fb636837ca469e689087bdbf373dda8de7638aa2da6793e6eda0792d5`. All 140,178 request payload hashes match the frozen ones (`suite-verification.json`).
- Excluded requests: The edition excludes 442 request ids at scoring time. We did not run them. A run is complete without them.
- Calibration: `calibration.json` in the model repo is the file that the scored results used (sha256 `60077242eb5da89cf2efbfa02a469856584ef62411250a626feb47cddbc9124d`). It sets temperatures for the probabilities. The chosen answers do not depend on it.
- Held-out data: Only evaluation items are held out of training. We removed the exact items of the Decision Index suite from the training data. We matched them against a frozen index. The training splits of benchmark datasets are part of the mixture. The model card lists the public datasets that were used.
- Independent rescore: We rescored the compact `results.jsonl.gz` with the kit's `score`. Every number equals `scores.json` (public index 42.74, raw index 57.40).

Licence: MIT. The model repository keeps the upstream MIT notice of the base model (JHU CLSP).
