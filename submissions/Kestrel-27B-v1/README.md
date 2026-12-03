# Kestrel-27B-v1

| Field | Value |
|---|---|
| Track | Text |
| Model | [xiaodu24/Kestrel-27B-v1](https://huggingface.co/xiaodu24/Kestrel-27B-v1/tree/5937fee717a612fdc2771c1c9c14facb1650a6e5) |
| Base model | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Public run | [Archived results](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/tree/2899171541c907dd9f261a7dbdf1da879c799473/runs/kestrel-27b-v1) and [scores.json](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/blob/2899171541c907dd9f261a7dbdf1da879c799473/runs/kestrel-27b-v1/scores.json) |
| Public Decision Index 0.3 | **72.61** balanced skill, **79.37** raw, **72.13** breadth |
| Coverage | 140,178 / 140,178 requests, zero unsupported or runtime errors |
| Reproduction kit | `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` |

## Inference settings

Kestrel uses a learned 255-way option-code readout with non-causal full-attention layers. It runs one extra pass through zero-based layers 24–35 and blends the replay output into the first-pass hidden state with coefficient 0.5. Inference uses BF16 and SDPA with KV caching disabled.

The public run used the distributed `decision-bucketed` harness on seven independent NVIDIA H100 80 GB GPUs. It bucketed questions in windows of 128 and used up to 16 questions per forward pass with a target of 8,192 padded tokens. The published model provides the single-CUDA-device `kestrel_engine:KestrelEngine` reference engine.

Each rendered question may have up to 65,536 tokens and 255 options. The engine raises `Unsupported` for inputs above either limit. [Run environment](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/blob/2899171541c907dd9f261a7dbdf1da879c799473/runs/kestrel-27b-v1/environment.json)

## Installation and sample request

The reference engine was smoke-tested with Python 3.12, an NVIDIA H100 80 GB GPU, PyTorch 2.14.0 and Transformers 5.17.0. Install Git LFS before cloning.

```sh
git clone https://huggingface.co/xiaodu24/Kestrel-27B-v1
cd Kestrel-27B-v1
git checkout 5937fee717a612fdc2771c1c9c14facb1650a6e5
pip install -r requirements.txt
pip install "decision-index @ git+https://github.com/apolinario/decision-index@25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"
PYTHONPATH=./inference python - <<'PY'
import json
from kestrel_engine import KestrelEngine

engine = KestrelEngine(model=".", device="cuda:0")
with open("examples/sample.jsonl", encoding="utf-8") as stream:
    example = json.loads(next(stream))
print(engine(example["state"], example["questions"])[0])
PY
```

## Reproduce the public run

Use the Decision Index kit to rebuild and import the public 0.3 suite. From the directory containing `suite-0.3/`, point the pipeline to the pinned model checkout.

```sh
PYTHONPATH=/path/to/Kestrel-27B-v1/inference python -m decision_index pipeline \
    --engine kestrel_engine:KestrelEngine \
    --model /path/to/Kestrel-27B-v1 \
    --compact \
    --out runs/kestrel-27b-v1
```

The published run contains the archived distributed predictions rescored with the pinned kit. Its provenance records 137,678 requests matching the previous reference by request ID and payload hash, plus 2,500 auxiliary SGD requests matching the suite rebuild with the [SGD history copy fix](https://github.com/apolinario/decision-index/commit/2d7791c56b3eb98e4940efc056fba28032cad54e). All 37 indexed benchmarks are covered. [Run provenance](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/blob/2899171541c907dd9f261a7dbdf1da879c799473/runs/kestrel-27b-v1/provenance.json)

## Local latency

An end-to-end smoke test on a single H100 80 GB used 10 warm short requests. Median was 143.0 ms, mean was 145.8 ms and p80 was 156.4 ms. Official RTX PRO 6000 latency remains for maintainer evaluation.
