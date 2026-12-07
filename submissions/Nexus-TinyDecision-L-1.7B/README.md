# Nexus TinyDecision L 1.7B

A small System One model built on LFM3-1.7B. It answers typed questions about a state in one forward pass and returns probabilities. This folder has the public Decision Index 0.3 result, the exact settings it was served with and the points a reader should check before trusting the number. The inference package is in the model repository, in `nexus_tinydecision/`.

## Public evaluation

Full public 0.3 suite with the kit at commit `25c6ec7`. All 140,178 scoreable requests were answered and no request was unsupported. The first pass lost 2,300 requests to out-of-memory and dropped-connection errors in the server; a second pass asked those rows again and answered all of them (see "Two passes" below).

| Measure | Value |
|---|---|
| Decision Index | 24.89 |
| Raw index | 42.99 |
| Breadth index | 23.11 |
| Knowledge & Reasoning / Language / Retrieval / Tools / Arts (skill) | 13.51 / 22.63 / 31.84 / 44.36 / 10.67 |
| Latency, median / mean / p95 | 34.0 / 90.8 / 237.9 ms |
| Latency, p80 / p99 / max | 68.3 / 770.1 / 14,163.5 ms |

Latency is the kit's own HTTP measure: one request at a time, one RTX 5090, prompt construction included, over all 140,620 rows. Please measure latency yourselves.

- Results: [nexus-syntegra/nexus-tinydecision-l-1.7b-decision-index @ 6db54e0e](https://huggingface.co/datasets/nexus-syntegra/nexus-tinydecision-l-1.7b-decision-index/tree/6db54e0e9a79bd167fd77b922efb33f822551e9a/runs/nexus-tinydecision-l-1.7b-v2.0). It holds the run directory in compact form, so re-scoring it with the kit gives the same `scores.json`. We re-scored it before uploading and every field matched.
- Suite files: rebuilt locally, and `suite verify --edition 0.3` at `25c6ec7` matches every pinned hash. The SGD rows come from the builder at kit commit `f8552a1`, which predates the SGD fix `2d7791c`, because that build reproduces the published hash.
- The run used the stock `http` engine. The server answered to the model id `nexus-tinydecision-reserved-lfm3-1.7b-0.1.0`, an internal name that the release name replaced afterward.
- The first pass started on 2026-12-05 at 04:34 UTC and the second ended at 08:10 UTC.
- For comparison, the model it was tuned from, read through its own answer letters as the model card describes, scored 4.78 on the same suite.

## Model

- Weights: [nexus-syntegra/Nexus-TinyDecision-L-1.7B-v2.0-SystemOne-Jev](https://huggingface.co/nexus-syntegra/Nexus-TinyDecision-L-1.7B-v2.0-SystemOne-Jev) at commit `4e24212da43aa3b9d9b1e9294d27b6d10fe7eb52`, under the LFM Open License v1.0 (free commercial use for a business under $10 million in annual revenue; the model card has the terms). The weight file is identified by the SHA-256 in the repo's `SHA256SUMS` (`fe65b984...1911746`). The file the run served is the file in the repository, and it was already there at `eac0d6f2`, the revision this pull request named first. The commits since change the card, the checksum list and three files of the runtime package, and no weight.
- GGUF files are in two separate repositories, `...-Jev-GGUF` and `...-Jev-IMatrix-GGUF`. The public run did not use them.
- Base: `LiquidAI/LFM3-1.7B` at revision `1da06bec6a819da10b54c67e5c90972b46d81871`.
- What was trained: one LoRA (rank 256, learning rate 4e-5, 2,745 steps over the first 87,815 text-only items of our mixture v25), merged into the base at strength 1.0, plus 273 reserved-token rows for the answer slot. The merged model is dense BF16 and has the base's layout.

## How it was served

Hardware: one RTX 5090 (32 GB) visible to the server, `transformers` 5.23.0, one request at a time.

The run was served by the training repository's own runtime, which is not published. It started like this:

```bash
env HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m src.tinydecision serve --base lfm3-1.7b --source <release weights folder> \
  --layout read_twice --engine reference --port 8137
```

The reference engine reads the model in process, in bfloat16. vLLM 0.34 reads this architecture with a rotary-embedding convention that this model matches only at fp32, so no vLLM path is used for this model.

`--layout read_twice` writes the state and the question twice before the answer slot. It applies when the shared prefix plus the longest once-read question branch is at most 3,000 tokens; longer requests are read once.

## Running it yourselves

`nexus_tinydecision/` in the model repository is a standalone System One server for this model. It needs `transformers` 5.23.0 and `torch`, reads in process and serves `POST /v1/systemone` and `GET /v1/models`, so the kit's `http` engine works against it unchanged. It is released under the Apache License 2.0.

To read the public suite the way the public run did, install `nexus_tinydecision/requirements.txt` (and a `torch` build for the GPU) and start the server on a folder that holds the model repository:

```bash
env HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m nexus_tinydecision serve --model <folder of the model repository> \
  --release-date 2026-12-05 --layout read_twice --max-prompt-tokens 32768 --port 8137
```

`--layout read_twice` is the default and is written out for clarity. The server does not check the model name in a request, so the kit's `http` engine needs only `--option base_url=http://127.0.0.1:8137`. With the default cap of 8,192 tokens, 1,099 suite requests would be refused with HTTP 422 and counted as unsupported.

The package is a port of the training runtime that served the public run:

- On 800 recorded requests from our own board and public-harness reads (none of them from the Decision Index suite), it produced the same input tokens and the same top answer as the training runtime on 800 of 800, and the largest change in any probability was 0.000000.
- Its default cap on prompt length is 8,192 tokens, and it answers a longer request with HTTP 422. The public run had no cap. The longest read in the suite (prefix plus the longest question, read twice, through the package's own renderer) is 29,913 tokens, and 1,099 of the 140,620 requests are at or above 8,192, so start it with `--max-prompt-tokens 32768`, the model's window, to read the whole suite. The model card has a memory table: one question at 51,757 tokens peaked at 17.5 GiB on one RTX 5090.
- A slice of the suite went through the package: the 60 longest requests by the kit's token count plus a seeded sample from every benchmark, 316 requests and 3,053 questions. The package at the weights' commit `eac0d6f2` answered 302 of them with the same top answer as the public run on 2,695 of 2,695 questions, and the largest change in any probability was 0.000000. It answered the other 14, all ToolRet requests of 25,000 to 50,000 kit tokens, with HTTP 503: it read eight questions at once and ran out of memory, which the runtime behind the public run avoids by halving the batch. The package in the model repository, from commit `6fde1bf3` onward (same weight file), halves the batch in the same way. Read from a clean download of `6fde1bf3` with `--max-prompt-tokens 32768`, all 316 requests were answered, the top answer was the same on 3,053 of 3,053 questions, and the largest probability change was 0.000000. The package files are the same at `4e24212d`, which changes the card and the checksum list only.
- Not measured: a full public-suite run through this package.

## Read before trusting the number

- The model is not zero-shot, and we do not call it that. It trained on MASSIVE intent classification (CC BY 4.0), on Super-NaturalInstructions tasks that include sentiment, emotion and hate-speech classification, and on Cosmos QA, MultiDoGO and HealthVer. No train or test split of BANKING77, CLINC150, SST-5, IMDB or AG News is in the mixture.
- Decision Index overlap: we counted the 87,815 items it trained on with our provenance filter, which names the Decision Index 0.3 datasets and their parents and reads each dataset record's source and each teacher record's state source. None of the items matched. Items written by our own generators name themselves and are not read by that filter. Mixture v25 also passed a separate license audit with no violations. An earlier cell of the same line (arm L) was read on this suite, and what that read showed guided which levers we tried next. So 24.89 is not a clean held-out figure for the recipe, although this cell was read on the suite once per layout.
- The settings were chosen while reading other scores. `read_twice` is the layout the model was trained in (half of its training items are read twice). The same weights scored 23.87 in `state_first`, which writes the state and the question once.
- The server had two memory faults on the first pass, and both were fixed before the second pass. Pass 1 ran the code before the fixes. Pass 2 ran on the fixed code. The fixes do not change an answer that was already given. They do change batch composition for a request that needed smaller batches, so a retried row can differ from what a batch of eight would have given at a near tie: in our determinism suite, batch sizes 4 and 1 disagree on 4 of 1,280 free-mode pairs, all within 0.05 of a tie. A third fault, found after both passes, made the failed requests reset the next one on the same connection (see "Two passes"); fixing it changes no answer.
- The model is not stable under renamed option keys (41 of 300 top answers changed) or reworded instructions (14 of 300), and 288 of 331 one-word edits that should change the answer did. These come from the model card's determinism suite.
- The score is the public suite only. We are not claiming a Full score.

## Two passes

The first pass answered 138,320 of the 140,620 rows. The other 2,300 rows (BANKING77 943, ToolRet 849, API-Bank 508) all failed between 04:40 and 04:45 UTC. 1,788 are HTTP 500 responses, one out-of-memory error each in the server log. The other 512 ended in a dropped connection (`ReadError` or `RemoteProtocolError`). Every one of them directly follows a 500 on the same connection, 0.07 to 1.7 ms later, and none reached the application, which is why the server log has no exception for them. An error that escaped the application made the web server answer with a bare 500 and close the connection without a `Connection: close` header, and the kit's HTTP client reused that connection for its next request, which was reset. A minimal server with one persistent client reproduces it after every unhandled error. We found this after both passes; the runtime now answers every failed read with a JSON error (503 for out-of-memory, 500 otherwise), which leaves the connection usable, and a test that fails without the change pins it. The 512 were a symptom of the memory errors, and no answer changed. Two faults explain the 500s:

- After one out-of-memory error, the server kept the failed request's tensors alive in a reference cycle until the next garbage collection, so the requests behind it in the same burst failed too. It now clears the failed request's frames, collects and empties the CUDA cache before raising.
- The runtime recomputes the whole prefix for each question branch and batched eight branches at once. A request whose batch did not fit now halves the batch, down to one branch. Every API-Bank request needed this: those prompts run 6,000 to 7,000 tokens.

The second pass started a new server on the changed runtime and asked exactly those 2,300 rows again. All were answered. The results dataset keeps the first pass's error rows next to the answers, and the kit's scorer takes the last row for each request. Local file paths inside the error rows' tracebacks were replaced before upload.

## Private evaluation

Please run the private same-skill and new-domain evaluation to produce the Full score, and measure latency on your own hardware.

Training provenance, the data sources and the evaluation record are in the model card.
