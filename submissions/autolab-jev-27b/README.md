# autolab-jev-27b

Submission for the **Text** track, Decision Index **0.4** Full evaluation (public suite **0.3**).

- **Model**: [`tinnel123/autolab-jev-27b`](https://huggingface.co/tinnel123/autolab-jev-27b/tree/78d6cc1e93040d239cc908ab7c7c69049d682f2d) @ `78d6cc1e93040d239cc908ab7c7c69049d682f2d` (public, Apache-2.0; 27B Qwen3.5-27B backbone in BF16 + uncalibrated FP32 255-slot code readout head + self-contained `d3_engine.py` and `/v1/systemone` `d3_server.py`)
- **Code repository**: [`tinnel123666888/autolab-jev-27b`](https://github.com/tinnel123666888/autolab-jev-27b)
- **Results dataset**: [`tinnel123/autolab-jev-27b-results`](https://huggingface.co/datasets/tinnel123/autolab-jev-27b-results/tree/0c7e99c8ee3fe97410fa775c61eb2cd4fc671877/runs/autolab-jev-27b) @ `0c7e99c8ee3fe97410fa775c61eb2cd4fc671877` (public, compact format without source suite prompts)
- **Score files**: [`scores.json`](https://huggingface.co/datasets/tinnel123/autolab-jev-27b-results/blob/0c7e99c8ee3fe97410fa775c61eb2cd4fc671877/runs/autolab-jev-27b/scores.json) · [`results.jsonl.gz`](https://huggingface.co/datasets/tinnel123/autolab-jev-27b-results/blob/0c7e99c8ee3fe97410fa775c61eb2cd4fc671877/runs/autolab-jev-27b/results.jsonl.gz)
- **Decision Index kit commit**: `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`

## Summary

| Metric | Value |
|---|---:|
| **Public 0.3 Decision Index (Balanced Skill)** | **72.84** |
| Balanced Raw | 79.52 |
| Breadth Skill | 72.33 |
| Completed requests | 140,178 / 140,178 (`complete: true`) |
| Errors / Unsupported / Abstained | 0 / 0 / 0 |
| Observed latency (median / mean / P95 ms) | 535.8 / 864.4 / 2895.7 |

### Area Breakdown

| Area | Benchmarks | Skill | Raw |
|---|---:|---:|---:|
| Knowledge & Reasoning (`knowledge`) | 11 | **63.63** | 70.29 |
| Language Understanding (`language`) | 9 | **76.34** | 83.28 |
| Retrieval & Classification (`retrieval`) | 6 | **71.57** | 78.83 |
| Tools & Automation (`tools`) | 5 | **88.92** | 90.31 |
| Arts & Human Taste (`arts`) | 6 | **60.74** | 75.33 |

## Inference Settings & Declared Limits

- **Format**: `d3-code-readout-v1` (single forward pass per question; options mapped to single-token codes; last-token FP32 readout over valid option codes only; `argmax` selection)
- **Attention**: `noncausal_full_attention`
- **Precision**: BF16 backbone, FP32 readout (pure uncalibrated readout head)
- **Temperature**: `1.02`
- **Permutation averaging**: Disabled (`false`)
- **Hardware**: Ascend 910B (64GB) (CUDA fast path via `flash-linear-attention` included automatically when running on NVIDIA GPUs such as RTX PRO 6000)
- **Declared limits**: None — all 140,178 scoreable requests answered, no truncation, no requests refused, no options removed.

## Reproduction

```bash
hf download tinnel123/autolab-jev-27b --revision 78d6cc1e93040d239cc908ab7c7c69049d682f2d --local-dir autolab-jev-27b
pip install -r autolab-jev-27b/requirements.txt

# Option A: In-process Decision Index engine
PYTHONPATH=autolab-jev-27b python -m decision_index run \
    --engine d3_engine:D3Engine \
    --option model=autolab-jev-27b \
    --option device=cuda:0 \
    --option batch_size=8 \
    --out runs/autolab-jev-27b \
    --compact

# Option B: Standard HTTP /v1/systemone server
python autolab-jev-27b/d3_server.py --model autolab-jev-27b --device cuda:0 --port 8000
python -m decision_index run \
    --engine http \
    --option url=http://127.0.0.1:8000/v1/systemone \
    --out runs/autolab-jev-27b \
    --compact
```
