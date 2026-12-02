# RWKV7-Decision-2.9B

[RWKV-Agent-Lab/RWKV7-Decision-2.9B @ `ddd19a272cae6231b61104bb4c163134d53c9490`](https://huggingface.co/RWKV-Agent-Lab/RWKV7-Decision-2.9B/tree/ddd19a272cae6231b61104bb4c163134d53c9490),
Apache-2.0, open weights. A full fine-tune of
[RWKV/RWKV7-G1l-2.9B-20261031](https://huggingface.co/RWKV/RWKV7-G1l-2.9B-20261031) (RWKV-7, a recurrent model;
2.95B parameters), text only. It returns a probability per option and generates no text: the state is read once, and
every question, in both option orders, continues from a copy of the recurrent state.

Disclosures, in full on the model card: the official train splits of several benchmarks of the index are in the
training data, so those results are not zero-shot; the training rows were de-duplicated against the texts of the
public 0.3 suite, and no suite rows or suite build scripts were used; for part of the training rows the targets are
soft labels distilled from TypeSafe Jev 1.14 via its public API.

## Running it

The engine is `j5ft.di_engine:FtEngine`, in the model repo under `src/`: the code the model was fine-tuned,
calibrated and evaluated with. Install the model's requirements next to the kit (`25c6ec7`):

```sh
hf download RWKV-Agent-Lab/RWKV7-Decision-2.9B --revision ddd19a272cae6231b61104bb4c163134d53c9490 --local-dir rwkv7d
pip install -r rwkv7d/requirements.txt
PYTHONPATH=rwkv7d/src python -m decision_index pipeline --engine j5ft.di_engine:FtEngine \
  --option model=rwkv7d --option readout=rwkv7d/jev_readout.json --option max_ans_tokens=8000 \
  --compact --out runs/rwkv7-decision-2.9b
```

- `model` is the downloaded folder (weights, the base model's official Transformers code, `ft_manifest.json`);
  `readout` holds the rendering, the default option orders (`given,reverse`: every question is read in both orders
  and the probabilities are averaged) and one calibrated temperature per question type.
- `max_ans_tokens=8000`: the answer parts are read 8,000 padded tokens at a time. It bounds memory; it does not
  change what the model reads.
- The run used torch 2.14.1+cu130, bfloat16 on CUDA.
- The same answers also come from `rwkv7_decision.py` in the model repo (`Rwkv7Decision.decide(state, questions)`,
  the `state` / `questions` body of a `/v1/systemone` call); on the real weights it was checked against the engine:
  identical probabilities on 167 questions (`validation/runtime_parity.json` in the model repo).

## The submitted run

- [Results](https://huggingface.co/datasets/chaoliangUNSW/decision-index-results/tree/3eb48161d15d96dc604d46fa2bdc51fb94bd2072/runs/rwkv7-decision-2.9b)
  @ `3eb48161`: public 0.3 index **47.04** (raw 59.84, breadth 44.93), `"complete": true`, 140,178 of 140,178 scoreable
  requests `ok`, 0 unsupported. Re-scored locally from the published `results.jsonl.gz` with the kit: the same
  `scores.json`.
- One NVIDIA A100-SXM4-80GB (Google Colab). The engine and options above with the kit's `decision_index.runner.run`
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

This model is slower per request than our earlier submissions: every question is read in both option orders, and the
forward pass is the base model's plain PyTorch code. The per-request times in the published results were measured
with up to six processes sharing the GPU (median 730 ms, mean 1,428 ms), so they overstate single-process latency.
The last 5,112 requests of the run had the GPU to one process (15 of the benchmarks, from MMLU-Pro to CRUXEval):
median 385 ms, mean 448 ms, p80 592 ms, p95 739 ms on the A100. The benchmarks with long states or many options were
all answered while the GPU was shared, so we have no single-process figure for the whole suite. The run took 12
hours of wall time on the A100 (56 process-hours of request time while sharing); we estimate that one process alone
would need a little over a day for the whole public suite.
