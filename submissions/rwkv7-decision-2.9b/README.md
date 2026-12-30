# RWKV7-Decision-2.9B

[RWKV-Agent-Lab/RWKV7-Decision-2.9B @ `a16967bf3d92478806c9842e6c7afb3a75dfafdb`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-Decision-2.9B/tree/a16967bf3d92478806c9842e6c7afb3a75dfafdb),
Apache-2.0, open weights. A full fine-tune of
[RWKV/RWKV7-G1l-2.9B-20261031](https://huggingface.co/RWKV/RWKV7-G1l-2.9B-20261031) (RWKV-7, a recurrent model;
2.95B parameters), text only. It returns a probability per option and generates no text: the state is read once, and
every question, in both option orders, continues from a copy of the recurrent state.

Disclosures, in full on the model card: the official train splits of several benchmarks of the index are in the
training data, so those results are not zero-shot; the training rows were de-duplicated against the texts of the
public 0.3 suite, and no suite rows or suite build scripts were used; for part of the training rows the targets are
soft labels distilled from TypeSafe Jev 1.14 via its public API.

## Running it

The engine is `j5ft.di_engine:FtEngine`, in the model repo under `src/`. Install the model's requirements next to the kit
(`25c6ec7`). The revision below is v1.1 of the repo: the weights, the rendering and the readout are those of the submitted
run, and requests are read by a low-latency reader (see Speed). `--option runtime=reference` selects the reader the
submitted run used.

```sh
hf download RWKV-Agent-Lab/RWKV7-Decision-2.9B --revision a16967bf3d92478806c9842e6c7afb3a75dfafdb --local-dir rwkv7d
pip install -r rwkv7d/requirements.txt
PYTHONPATH=rwkv7d/src python -m decision_index pipeline --engine j5ft.di_engine:FtEngine \
  --option model=rwkv7d --option readout=rwkv7d/jev_readout.json --option max_ans_tokens=8000 \
  --compact --out runs/rwkv7-decision-2.9b
```

- `model` is the downloaded folder (weights, the base model's official Transformers code, `ft_manifest.json`);
  `readout` holds the rendering, the default option orders (`given,reverse`: every question is read in both orders
  and the probabilities are averaged) and one calibrated temperature per question type.
- `max_ans_tokens=8000`: the reference reader takes the answer parts 8,000 padded tokens at a time. It bounds memory; it
  does not change what the model reads. The low-latency reader takes at most 8,192 tokens per pass by itself.
- The run used torch 2.14.1+cu130, bfloat16 on CUDA.
- The same answers also come from `rwkv7_decision.py` in the model repo (`Rwkv7Decision.decide(state, questions)`,
  the `state` / `questions` body of a `/v1/systemone` call); on the real weights it was checked against the engine:
  identical probabilities on 167 questions (`validation/runtime_parity.json` in the model repo).

## The submitted run

- [Results](https://huggingface.co/datasets/chaoliangUNSW/decision-index-results/tree/3eb48161d15d96dc604d46fa2bdc51fb94bd2072/runs/rwkv7-decision-2.9b)
  @ `3eb48161`: public 0.3 index **47.04** (raw 59.84, breadth 44.93), `"complete": true`, 140,178 of 140,178 scoreable
  requests `ok`, 0 unsupported. Re-scored locally from the published `results.jsonl.gz` with the kit: the same
  `scores.json`.
- One NVIDIA A100-SXM4-80GB (Google Colab), with the reader of the first revision (now `runtime=reference`). The engine
  and options above with the kit's `decision_index.runner.run`
  in 10 processes, each over the requests with `sha256(group_id) mod 10 == k` (linked cases stay together), up to six
  of them at a time on the one GPU (no MPS), each with `--option trim_gb=12` added (a process gives cached GPU memory
  back above 12 GB; it does not change answers). The ten `results.jsonl` were concatenated, every `run_id` once, and
  scored with the kit. `environment.json` lists every part.
- Two requests were asked twice. While six processes were running, parts 1 and 2 each stopped once with a CUDA
  out-of-memory error. When a part was continued, the kit's runner asked the request whose last line said `error`
  again; in the merged file the earlier `error` line is left out and the later line is that request's result
  (`environment.json`, `superseded_error_lines`). Every line of the merged file is byte for byte the runner's; only
  those two earlier `error` lines are left out.
- The suite was rebuilt on the VM from the pinned sources and verified (all four pins matched), in the same way as
  for our Jev-Style-2B-Decision-v4 submission (#319).

## Limits

- Text only. At most 255 options in one pass; questions with more options are answered in two rounds (groups first,
  then the finalists together).
- 34,304 tokens is the context the base model was trained with (state + question list + one answer part). Nothing is
  truncated and nothing is refused: when the default rendering does not fit, a shorter rendering of the same content
  is used, and a request that is longer even then is still read in full.

## Speed

Revision `a16967bf` (v1.1) reads a request in one pass with our own CUDA kernels; the first revision used the base model's
plain PyTorch code, one pass for the state and one for the answers, and spent most of its time launching small GPU
operations. The kernels are compiled for the card in a second or two when the model is loaded, with the NVRTC library that
PyTorch installs; no CUDA toolkit is needed. If that is not possible, the first reader answers, with a warning.

- 231 public JevBench items, one process, NVIDIA L4: median 342 -> **66 ms**, mean 489 -> 144 ms,
  p80 684 -> 247 ms.
- On 1,532 questions (1,301 of our own held-out rows and the 231 public JevBench items; NVIDIA L4, bfloat16) the two readers give the same top answer 1,524 times (99.48%); the 8 that change were near ties to begin with (first and second option at most 0.022 apart). Accuracy is 72.65% with the v1.0 reader and 72.85% with the new one; a probability moves by 0.0024 in the median and by at most 0.036.
- An independent measurement of the first revision on one RTX PRO 6000 (JevBench v1.8.159, 1,500 requests with one
  question each, in process): median 142 ms, p95 228 ms.
- The per-request times in the published results are those of the first revision with up to six processes sharing the GPU
  (median 730 ms, mean 1,428 ms) and overstate its single-process latency; with the A100 to one process, the last 5,112
  requests of that run took a median of 385 ms.
