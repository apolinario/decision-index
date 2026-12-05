# tinnel-jev-27b

Submission for the **Text** track, Decision Index public suite **0.3**.

- **Model**: [`tinnel123/tinnel-jev-27b`](https://huggingface.co/tinnel123/tinnel-jev-27b/tree/09bd19a8672653cfd90937973c5d70a5987d0479) @ `09bd19a8672653cfd90937973c5d70a5987d0479` (public, Apache-2.0; 27B Qwen3.5-27B backbone in BF16 + FP32 255-slot code readout head + self-contained `d3_engine.py` and `/v1/systemone` `d3_server.py`)
- **Code repository**: [`tinnel123666888/tinnel-jev-27b`](https://github.com/tinnel123666888/tinnel-jev-27b)
- **Results dataset**: [`tinnel123/tinnel-jev-27b-results`](https://huggingface.co/datasets/tinnel123/tinnel-jev-27b-results/tree/0a959ebdf2c321e1a7e546abd6241ea27b7ab6a2/runs/tinnel-jev-27b) @ `0a959ebdf2c321e1a7e546abd6241ea27b7ab6a2` (public, compact format without source suite prompts)
- **Score files**: [`scores.json`](https://huggingface.co/datasets/tinnel123/tinnel-jev-27b-results/blob/0a959ebdf2c321e1a7e546abd6241ea27b7ab6a2/runs/tinnel-jev-27b/scores.json) · [`results.jsonl.gz`](https://huggingface.co/datasets/tinnel123/tinnel-jev-27b-results/blob/0a959ebdf2c321e1a7e546abd6241ea27b7ab6a2/runs/tinnel-jev-27b/results.jsonl.gz)
- **Decision Index kit commit**: `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`

## Summary

| Metric | Value |
|---|---:|
| **Public 0.3 Decision Index (Balanced Skill)** | **73.79** |
| Balanced Raw | 80.21 |
| Breadth Skill | 73.32 |
| Completed requests | 140,178 / 140,178 (`complete: true`) |
| Errors / Unsupported / Abstained | 0 / 0 / 0 |
| Observed latency (median / mean / P95 ms) | 286.3 / 773.2 / 3383.2 |

### Area Breakdown

| Area | Benchmarks | Skill | Raw |
|---|---:|---:|---:|
| Knowledge & Reasoning (`knowledge`) | 11 | **65.32** | 71.66 |
| Language Understanding (`language`) | 9 | **77.89** | 84.36 |
| Retrieval & Classification (`retrieval`) | 6 | **72.42** | 79.24 |
| Tools & Automation (`tools`) | 5 | **88.71** | 90.12 |
| Arts & Human Taste (`arts`) | 6 | **60.56** | 75.38 |

## Inference Settings & Declared Limits

- **Format**: `d3-code-readout-v1` (single forward pass per question; options mapped to single-token codes; last-token FP32 readout over valid option codes only; `argmax` selection)
- **Attention**: `noncausal_full_attention`
- **Precision**: BF16 backbone, FP32 readout
- **Temperature**: `1.02`
- **Permutation averaging**: Disabled (`false`)
- **Hardware**: Ascend 910B (64GB)
- **Declared limits**: None — all 140,178 scoreable requests answered, no truncation, no requests refused, no options removed.

## Reproduction

```bash
hf download tinnel123/tinnel-jev-27b --revision 09bd19a8672653cfd90937973c5d70a5987d0479 --local-dir tinnel-jev-27b
pip install -r tinnel-jev-27b/requirements.txt

# Option A: In-process Decision Index engine
PYTHONPATH=tinnel-jev-27b python -m decision_index run \
    --engine d3_engine:D3Engine \
    --option model=tinnel-jev-27b \
    --option device=cuda:0 \
    --option batch_size=8 \
    --out runs/tinnel-jev-27b \
    --compact

# Option B: Standard HTTP /v1/systemone server
python tinnel-jev-27b/d3_server.py --model tinnel-jev-27b --device cuda:0 --port 8000
python -m decision_index run \
    --engine http \
    --option url=http://127.0.0.1:8000/v1/systemone \
    --out runs/tinnel-jev-27b \
    --compact
```
