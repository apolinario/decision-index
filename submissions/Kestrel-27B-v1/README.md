# Kestrel-27B-v1

| Field | Value |
|---|---|
| Track | Text |
| Model | [xiaodu24/Kestrel-27B-v1](https://huggingface.co/xiaodu24/Kestrel-27B-v1/tree/ed0f6b74abc2408ac914bc4c3f63b9d45aaff41b) |
| Base model | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Public run | [Archived results](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/tree/4e271d594677afab18f24a2f9d3e82b075c1da38/runs/kestrel-27b-v1) and [scores.json](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/blob/4e271d594677afab18f24a2f9d3e82b075c1da38/runs/kestrel-27b-v1/scores.json) |
| Public Decision Index 0.3 | **72.77** balanced skill, **79.37** raw, **72.32** breadth |
| Coverage | 140,178 / 140,178 requests, zero unsupported or runtime errors |
| Reproduction kit | `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` |

## Inference settings

Kestrel uses a learned 255-way option-code readout with non-causal full-attention layers. It runs one extra pass through zero-based layers 24–35 and blends the replay output into the first-pass hidden state with coefficient 0.5. Inference uses BF16 and SDPA with KV caching disabled.

The public run used the distributed `decision-bucketed` harness on seven independent NVIDIA H100 GPUs. It bucketed questions in windows of 128 and used up to 16 questions per forward pass with a target of 8,192 padded tokens. The published model provides the single-CUDA-device `kestrel_engine:KestrelEngine` reference engine.

Each rendered question may have up to 65,536 tokens and 255 options. The engine raises `Unsupported` for inputs above either limit. [Run environment](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/blob/4e271d594677afab18f24a2f9d3e82b075c1da38/runs/kestrel-27b-v1/environment.json)

## Installation and sample request

The model card lists Python 3.12, CUDA 12.6, PyTorch 2.14.0 and Transformers 5.17.0 as its tested setup. Install Git LFS before cloning.

```sh
git clone https://huggingface.co/xiaodu24/Kestrel-27B-v1
cd Kestrel-27B-v1
git checkout ed0f6b74abc2408ac914bc4c3f63b9d45aaff41b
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
    --edition 0.3 \
    --engine kestrel_engine:KestrelEngine \
    --model /path/to/Kestrel-27B-v1 \
    --compact \
    --out runs/kestrel-27b-v1
```

The dataset card links this archive to the model revision above. All 43 public benchmarks are covered, including the 37 that contribute to the index. The run contains 312,320 decision outcomes. Its request IDs and payload hashes match the previous archived run, including the 2,500 auxiliary SGD requests checked against the suite rebuilt with the [SGD history copy fix](https://github.com/apolinario/decision-index/commit/2d7791c56b3eb98e4940efc056fba28032cad54e). [Run provenance](https://huggingface.co/datasets/xiaodu24/Kestrel-27B-v1-decision-index-results/blob/4e271d594677afab18f24a2f9d3e82b075c1da38/runs/kestrel-27b-v1/provenance.json)

The archived timings come from batched inference. The maintainers measure official single-request latency on an RTX PRO 6000.
