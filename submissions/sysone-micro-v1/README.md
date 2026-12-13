# SysOne-Micro-v1

[sulabhkatiyar/SysOne-Micro-v1](https://huggingface.co/sulabhkatiyar/SysOne-Micro-v1/tree/c42ec86ee25f2133c685c3bcb01aa57b8e59bba9) is a 68.9M-parameter encoder. It scores every answer option of a typed question. It is a single model. It was started from [jhu-clsp/ettin-encoder-68m](https://huggingface.co/jhu-clsp/ettin-encoder-68m) (MIT) and trained on public datasets and on datasets built using small language models. The model card lists the public datasets and their licences. The engine is the standalone `sysone_micro` package. The package is pinned. It needs no `transformers` and no server.

| | SysOne-Micro-v1 |
|---|---:|
| Decision Index 0.3, public index | 36.71 (raw 52.12) |
| Requests | 140,178 scored: 140,170 `ok`, 8 `unsupported`, 0 errors (`"complete": true`) |
| Parameters | 68,937,219 |
| Weights | `model.safetensors`, sha256 `1add6fe697d0c6051e5658a9c510a9d933dff94fe93c052577add711e5fcbbd1` |
| Context | 7,999 tokens. Longer requests are refused as `Unsupported`. Nothing is truncated. |
| Latency (our measurement, RTX 2070 Max-Q, one process, one request at a time) | median 24.16 ms, mean 219.19 ms, p80 107.70 ms (p95 1160.37 ms) |
| Results | [runs/sysone-micro-v1](https://huggingface.co/datasets/sulabhkatiyar/SysOne-Micro-v1-decision-index/tree/5bfde33099b6a79caf3ff9127db24454b0e2f62a/runs/sysone-micro-v1) (compact files, `results.jsonl.gz`, no suite text) |

We measured the latency ourselves on a laptop GPU. We followed the `latency-v1` protocol (750 stratified rows after 10 untimed warm-up calls) on our copy of the suite. This is not the maintainers' measurement on the RTX PRO 6000. The 750-row sample sha is `b84397692d243b01195e3dd3606631b1b439e9aa7338c7115f9f4108f5e692fb`.

## Per-area results

| Area | Score (skill x 100) |
|---|---:|
| Tools | 58.52 |
| Knowledge | 12.98 |
| Language | 31.74 |
| Retrieval | 53.28 |
| Arts | 37.84 |

The per-benchmark values are in `runs/sysone-micro-v1/scores.json` and `benchmark-summary.json`.

## Reproduce

```sh
hf download sulabhkatiyar/SysOne-Micro-v1 --revision c42ec86ee25f2133c685c3bcb01aa57b8e59bba9 --local-dir sysone-micro-v1
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.0.2 pydantic==2.13.5 tokenizers==0.22.2 safetensors==0.7.0 huggingface_hub==1.11.0 httpx==0.28.1
pip install "decision-index @ git+https://github.com/apolinario/decision-index@25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"
pip install --no-deps ./sysone-micro-v1/package      # the package sources: https://huggingface.co/sulabhkatiyar/SysOne-Micro-v1/tree/c42ec86ee25f2133c685c3bcb01aa57b8e59bba9/package
python -c "import sysone_micro.engine, decision_index.engines; print('import ok')"
python -m decision_index pipeline --edition 0.3 --engine sysone_micro.engine:SysOneMicroEngine \
  --option model_dir=sysone-micro-v1 --compact --out runs/sysone-micro-v1
```

The engine defaults to the input layout `a2p` and context 7,999. No other options are needed. The result rows have a `benchmark_origin` string, "Jev-adapted benchmarks". This is the board's own label for those benchmarks.

The model was trained with this input layout. `environment.json` records it. In this layout:

- A two-option polar question is asked as a yes/no question. The answer is mapped back to the two original options.
- The option keys are not shown for other choice questions.
- If a request has no separate text but has one shared instruction, the instruction body is moved into the text field.

Every option receives a probability. `validate` passes on the original questions.

## The run

- We made one complete run of this package with the kit (`25c6ec7`, edition 0.3). The runner and scorer are unchanged. The run used one NVIDIA RTX 2070 Max-Q (8 GB laptop GPU), fp32. It ran as two concurrent shards in one invocation into a fresh output directory (wall time 15,119 s, about 4.2 h). We ran all 140,178 scored requests with the packaged engine in a single configuration. No rows were edited. No rows were merged from another configuration.
- Suite: We rebuilt the suite for the run from the harness at `25c6ec7`. We used the one-line revert of upstream commit `2d7791c` (SGD history copied per row; see issue #274). With this revert, the SGD rows are byte-identical to the frozen suite. The rebuilt `selected-rows` file has the canonical uncompressed sha256 `b2b56d6fb636837ca469e689087bdbf373dda8de7638aa2da6793e6eda0792d5`. All 140,178 request payload hashes match the frozen ones (`suite-verification.json`).
- Excluded requests: The edition excludes 442 request ids at scoring time. We did not run them. A run is complete without them.
- Calibration: `calibration.json` in the model repo is the file that the scored run used (sha256 `60077242eb5da89cf2efbfa02a469856584ef62411250a626feb47cddbc9124d`). It sets temperatures for the probabilities. The chosen answers do not depend on it.
- Held-out data: Only evaluation items are held out of training. We removed the exact items of the Decision Index suite from the training data. We matched them against a frozen index. The training splits of benchmark datasets are part of the mixture. The model card lists the public datasets that were used.
- Independent rescore: We rescored the compact `results.jsonl.gz` with the kit's `score`. Every number equals `scores.json` (public index 36.71, raw index 52.12).

Licence: MIT. The model repository keeps the upstream MIT notice of the base model (JHU CLSP).
