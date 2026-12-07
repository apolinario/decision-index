# SearchJev-4B

- Model: [`SearchJev/SearchJev-4B-v2`](https://huggingface.co/SearchJev/SearchJev-4B-v2) @ `78413fb8ffdf6430711a5aa98397fff108a106dd`
  (public; full weights fine-tuned from [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B), plus calibration
  files and the `/v1/systemone` server). Licence of the weights and code: CC BY-NC 4.0.
- Edition: 0.3, full public suite. `scores.json` has `"complete": true`: 140,178 of 140,178 scored requests answered.
- Decision Index: **68.73** (raw index 76.16, breadth 67.68)

## Results

- Dataset: [`SearchJev/SearchJev-4B-v2-decision-index`](https://huggingface.co/datasets/SearchJev/SearchJev-4B-v2-decision-index/tree/ae04ff4bcb7b9a906bc6fe41645a7c2354aefe6a/runs/searchjev-4b) @ `ae04ff4`
- Contents of `runs/searchjev-4b/`: `results.jsonl.gz`, `scores.json`, `index.json`, `benchmark-summary.json`,
  `environment.json`, `status.json`, uploaded with the kit's `upload_run`; the results file is unmodified.
- Access is gated (manual approval) because the results file keeps every request's payload, i.e. text of suite sources
  whose terms do not allow republishing (the run was not `--compact`). **The maintainers' Hugging Face accounts
  `apolinario` and `multimodalart` already have read access; no access request is needed.** We can also share it
  another way if you prefer.
- Rescoring with the kit at `25c6ec7` (`score --edition 0.3`) gives 68.73, with all 43 benchmark entries identical.

## How it was run

- Kit: `25c6ec7`, stock `http` engine, no changes to the evaluation code or data; one uninterrupted `pipeline` run.
- Server: the model repo's own `/v1/systemone` server, started from the downloaded repo:

```
pip install -r requirements.txt
python -m searchjev.server --model . --port 8000
python -m decision_index pipeline --engine http --option base_url=http://127.0.0.1:8000 --option model=searchjev-4b --out runs/searchjev-4b
```

- Settings: all server defaults (written to `server_settings.json` in the model repo): prompt layout `plain`;
  bidirectional attention in the full-attention layers (the model is trained and served this way; implemented in
  `searchjev/training/arch.py`, no parameters added); the user turn is written twice when the prompt has at most 3,000
  tokens; per-question-type temperatures from `calibration.json`; no truncation.
- Hardware: NVIDIA H200 (141 GB), bf16, one server, one request at a time. The GPU served only this run. Latency
  recorded by the kit over the whole run: median 86 ms, mean 156 ms, 95th percentile 367 ms. Our own check on 300
  public sample requests: median 52 ms, mean 224 ms, 80th percentile 260 ms.

## Declared limits

The prompt budget is 65,536 tokens per prompt: with bidirectional attention, memory grows with the square of the prompt
length (about 31 GB at 65,000 tokens). A request with a longer prompt gets HTTP 422 with the kit's "maximum context
length" marker. The limit was not reached: no request was refused or truncated (the longest prompt of the public suite
has about 23,000 tokens), and no options were removed.

## Training data (summary; details in the model card)

Distilled from our own [SearchJev-27B](https://huggingface.co/SearchJev/SearchJev-27B): two students (one fully
fine-tuned, one LoRA) were trained from the base model on 2.61 million questions of the teacher's training data, with
the teacher's option probabilities as targets; the released weights are the uniform weight-space average of the
epoch-1 and epoch-2 checkpoints of both students. The data is public data only and is the teacher's: our SearchJev
unified data, about 120 public datasets, the train/dev splits of the public sources of Decision Index benchmarks in
request format (declared; deduplicated against the public suite), 33 public datasets from new domains and
program-generated items with exactly computed answers; about 3% of the rows (from the SearchJev unified data) carry
labels produced or filtered by language models. No outputs of other entrants were used.
