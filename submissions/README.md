# Submissions

| Model | Public 0.3 Index | Model and engine revision | Results | Hardware | Inference settings and capacity |
| --- | ---: | --- | --- | --- | --- |
| FlyAI-Decision-27B | 70.18 (raw 77.47) | [Model](https://huggingface.co/FlyaiLab/FlyAI-Decision-27B/tree/287be547674599c18ee534e98fcca793f8c63cfa) and [engine](https://huggingface.co/FlyaiLab/FlyAI-Decision-27B/tree/287be547674599c18ee534e98fcca793f8c63cfa/inference), revision `287be547674599c18ee534e98fcca793f8c63cfa` | [Public run](https://huggingface.co/datasets/FlyaiLab/FlyAI-Decision-27B-results/tree/6acb0cc01d764a2802d657dacbe16ef019faba3e/runs/FlyAI-Decision-27B-step1527-l20z16-public03) and [scores.json](https://huggingface.co/datasets/FlyaiLab/FlyAI-Decision-27B-results/blob/6acb0cc01d764a2802d657dacbe16ef019faba3e/runs/FlyAI-Decision-27B-step1527-l20z16-public03/scores.json) | 16 independent NVIDIA L20Z workers, one GPU and one request at a time per process | BF16, TP=1, eager synchronous execution, 32,768-token context and batch-token budget, 64 field prompts per batch, GPU memory utilization 0.80, seed 20261023, temperature 0, one output token, up to 255 options per choice, processed logits with FP32 candidate softmax. Prefix caching, chunked prefill, async scheduling and MTP are disabled. 16 full-attention layers are bidirectional and 48 causal Gated DeltaNet layers use upstream vLLM. |

The text run covers all **140,178** scoreable requests and **312,320** fields, with zero runtime errors or unsupported requests. The published results retain the official runner bytes. [Run environment](https://huggingface.co/datasets/FlyaiLab/FlyAI-Decision-27B-results/blob/6acb0cc01d764a2802d657dacbe16ef019faba3e/runs/FlyAI-Decision-27B-step1527-l20z16-public03/environment.json)

Reproduce from the pinned model repository with Decision Index kit revision `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`.

```bash
export CUDA_VISIBLE_DEVICES=0
bash inference/install.sh
bash inference/run_rows.sh "$PWD" /path/to/rows.jsonl /path/to/fresh-output
```

Use `bash inference/run_suite.sh "$PWD" /path/to/suite-0.3 /path/to/fresh-output` to reproduce the complete public suite. The frozen environment uses vLLM 0.31.0, PyTorch 2.13.0 with CUDA 13.0, and Python 3.12.12. The engine rejects over-capacity inputs without truncation. L20Z public request latency was 77.66 ms median, 162.76 ms mean and 144.46 ms p80.
