# Ainvest-Decision-31b-v3.0

Text-only Decision Index submission. v3.0 supersedes the v2.0 submission previously included in PR #515.

- [Pinned model weights and inference package](https://huggingface.co/Ainvest-World/Ainvest-Decision-31b-v3.0/tree/686ece5b10067fd4df3616a7a1cde502ae3a5c77)
- [Original public 0.3 run](https://huggingface.co/datasets/Ainvest-World/Ainvest-Decision-31b-v3.0-decision-index-results/tree/de62e171b490ad1bd3ea4ab20634ea1b49c5e79c/runs/gemma-5650)
- [Public scores](https://huggingface.co/datasets/Ainvest-World/Ainvest-Decision-31b-v3.0-decision-index-results/blob/de62e171b490ad1bd3ea4ab20634ea1b49c5e79c/runs/gemma-5650/scores.json)
- [Raw results archive](https://huggingface.co/datasets/Ainvest-World/Ainvest-Decision-31b-v3.0-decision-index-results/resolve/de62e171b490ad1bd3ea4ab20634ea1b49c5e79c/runs/gemma-5650/results.jsonl.gz)
- [Publication manifest](https://huggingface.co/datasets/Ainvest-World/Ainvest-Decision-31b-v3.0-decision-index-results/blob/de62e171b490ad1bd3ea4ab20634ea1b49c5e79c/publication.json)

## Model and inference

This BF16 model is based on Gemma 4 31B IT. It uses bidirectional global attention, causal sliding-window attention, and native label-token scoring over all supplied options. Thinking is disabled. Each subquestion is rendered independently and uses read-twice when its complete read-once prompt has at most 3,000 tokens. Longer prompts are read once.

The engine supports text `choice` questions with 2–255 options and `noul` questions. The per-question limit is 262,144 tokens for the complete rendered input, including templates and any repeated text. An over-capacity subquestion makes the entire request unsupported. The adapter retains every supplied option and never truncates inputs.

## Installation

Use Linux with CUDA and Python 3.12. Install a CUDA-compatible PyTorch 2.14.0 build and `huggingface_hub` in the same environment first. FlashAttention may require a matching CUDA toolchain. The lock file pins `accelerate==1.15.0` for checkpoint loading.

```bash
AINVEST_MODEL_DIR="$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Ainvest-World/Ainvest-Decision-31b-v3.0", revision="686ece5b10067fd4df3616a7a1cde502ae3a5c77"))')"
python -m pip install --no-build-isolation -r "$AINVEST_MODEL_DIR/requirements.lock.txt"
python -m pip install --no-deps "$AINVEST_MODEL_DIR"
```

Run the bundled example after installation.

```bash
smoke_dir="$(mktemp -d)"
ainvest-decision --model "$AINVEST_MODEL_DIR" --device cuda:0 \
  --input "$AINVEST_MODEL_DIR/examples/request.jsonl" \
  --output "$smoke_dir/answers.jsonl"
```

## Public 0.3 reproduction

Install the official Decision Index kit in the same environment. Rebuild and import the frozen public 0.3 suite using the [upstream instructions](https://github.com/apolinario/decision-index#quickstart-local), then run the packaged adapter.

```bash
python -m decision_index pipeline --edition 0.3 \
  --engine ainvest_decision.engine:AinvestDecisionEngine \
  --option model="$AINVEST_MODEL_DIR" \
  --option revision=686ece5b10067fd4df3616a7a1cde502ae3a5c77 \
  --option device=cuda:0 --option dtype=bfloat16 \
  --option max_length=262144 \
  --option read_twice=1 --option twice_max_tokens=3000 \
  --option batch_size=16 --option batch_tokens=16384 \
  --option sort_window=128 --out runs/ainvest-decision-31b-v3.0
```

## Submitted public run

The original run used eight NVIDIA H200 replicas, with PyTorch 2.14.0+cu126, Transformers 5.17.0, and packed BF16 inference. It scored **71.97** on Public DI 0.3 and **78.62** raw. All **140,178 requests** and **312,320 question outcomes** completed with zero technical errors. The result file contains amortized packed-batch forward timings. The maintainers measure official request latency on a single RTX PRO 6000. [Scores](https://huggingface.co/datasets/Ainvest-World/Ainvest-Decision-31b-v3.0-decision-index-results/blob/de62e171b490ad1bd3ea4ab20634ea1b49c5e79c/runs/gemma-5650/scores.json) · [Run environment](https://huggingface.co/datasets/Ainvest-World/Ainvest-Decision-31b-v3.0-decision-index-results/blob/de62e171b490ad1bd3ea4ab20634ea1b49c5e79c/runs/gemma-5650/environment.json)
