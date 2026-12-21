# Jevora 27B V1.7

Jevora is a decision model. It reads a request and 2 to 255 ordered options and returns one choice plus a probability for every option, in a single forward pass.

| Property | Value |
|---|---|
| Base model | `Qwen/Qwen3.5-27B` at revision `fc05daec18b0a78c049392ed2e771dde82bdf654` |
| Adaptation | LoRA rank 64, alpha 128, on attention, Gated DeltaNet and MLP projections, plus a decision head |
| Probabilities | Temperature 1, uncalibrated |
| License | Apache-2.0 |

## Public Decision Index result

| Metric | Result |
|---|---:|
| Public score, edition 0.3 | 59.52 |
| Balanced raw | 69.41 |
| Breadth skill | 58.62 |
| Total requests | 140,620 |
| Unsupported requests | 321 |
| Errors | 0 |

| Area | Skill (0 to 100) |
|---|---:|
| Tools & Automation | 77.67 |
| Language Understanding | 63.56 |
| Retrieval & Classification | 61.38 |
| Knowledge & Reasoning | 46.40 |
| Arts & Human Taste | 46.07 |

The run is complete. The original result files are available below and have not been changed.

## Model and results

| Item | Link |
|---|---|
| Model weights | [Hugging Face](https://huggingface.co/kadirbekovvv/jevora-27b-v1/tree/34e7d4c6aad0abc83c1a48908ce74f10b7b79122) |
| Inference code | [GitHub](https://github.com/doxanocap/jevora-27b-v1/tree/23acbff053b9ffefd0aa404d8d8d9f8f18126ecb) |
| Full run results | [Hugging Face dataset](https://huggingface.co/datasets/kadirbekovvv/jevora-decision-index/tree/8b6de05e2a4dadfe158e00fb994ec8bac0af590d/runs/jevora-27b-v1) |
| Scores | [scores.json](https://huggingface.co/datasets/kadirbekovvv/jevora-decision-index/blob/8b6de05e2a4dadfe158e00fb994ec8bac0af590d/runs/jevora-27b-v1/scores.json), `"complete": true` |
| Reproduction engine | `jevora.decision_index:JevoraPackageEngine` |
| Decision Index runner | [Pinned revision](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d) |

## Run settings

| Setting | Value |
|---|---|
| Hardware | NVIDIA H100 PCIe 80 GB |
| Precision | BF16 |
| Temperature | 1 |
| Maximum input | 8192 tokens |
| Maximum options | 255 |
| Truncation | None |

Requests exceeding the supported limits are marked as unsupported. Recorded run latency on the H100, one request at a time: median 89.9 ms, mean 326.6 ms, p80 282.9 ms.

## Reproduction

Requires Linux, one CUDA GPU with enough memory for 51 GiB of BF16 weights plus activations, Python 3.13 and [uv](https://docs.astral.sh/uv/). `SUITE` is the public 0.3 suite directory.

```bash
git clone https://github.com/doxanocap/jevora-27b-v1.git && cd jevora-27b-v1
git checkout 23acbff053b9ffefd0aa404d8d8d9f8f18126ecb
uv sync --locked
uv pip install "decision-index @ git+https://github.com/apolinario/decision-index@25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"

uv run --no-sync hf download kadirbekovvv/jevora-27b-v1 \
  --revision 34e7d4c6aad0abc83c1a48908ce74f10b7b79122 \
  --include "jevora-27b-v1/*" --local-dir ./models

SUITE=/path/to/suite-0.3
PYTHONPATH=src uv run --no-sync python -m decision_index pipeline \
  --edition 0.3 --suite-dir "$SUITE" \
  --engine jevora.decision_index:JevoraPackageEngine \
  --option package=./models/jevora-27b-v1 \
  --option package_manifest_sha256=68e44f1d66273dcdf4e94b4da3b84144fcd977f74b0fd346cbf99eabf563d97f \
  --option device=cuda \
  --compact --out runs/jevora-27b-v1
```

To run other rows, use `run` instead of `pipeline` and pass `--rows <file>` with the same engine options. The engine verifies the package hashes before loading.

The published score was produced with `JevoraResearchCheckpointEngine`. The public code provides `JevoraPackageEngine` for reproduction; the package manifest SHA256 is `68e44f1d66273dcdf4e94b4da3b84144fcd977f74b0fd346cbf99eabf563d97f`.

All 1,844 package tensors were checked for exact equality with the original checkpoint. The research and public loaders were compared on 101 fixed requests with the same PyTorch kernels: identical choices and a maximum probability difference of 0.0. The benchmark run also used the optional CUDA kernels `flash-linear-attention==0.5.2` and `causal-conv1d==1.7.0`, which are not in the public lock file. Transformers uses them when they are installed; with them the maximum probability difference on the same requests was 0.028, with identical choices.
