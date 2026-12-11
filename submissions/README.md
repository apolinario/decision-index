# Model submissions

## Text

| Model | Edition | Decision Index | Complete results | Declared limits |
|---|---|---:|---|---|
| [Piccolo-0.8B-VL](https://huggingface.co/agentscope-ai/Piccolo-0.8B-VL/tree/b8a0f7419c73f4ac639ba603cc7b01817de18719) | 0.3 | 37.69 | [scores.json](https://huggingface.co/datasets/agentscope-ai/Piccolo_decision_index_results/blob/f82ef9fc3412e1a77d9a6437fc2989cf0570fc51/Piccolo-0.8B-VL-1124/scores.json) | 65,536 tokens |
| [Piccolo-2B-VL](https://huggingface.co/agentscope-ai/Piccolo-2B-VL/tree/464360d08d45a7acc557ee116e12e2a24d69d184) | 0.3 | 44.78 | [scores.json](https://huggingface.co/datasets/agentscope-ai/Piccolo_decision_index_results/blob/f82ef9fc3412e1a77d9a6437fc2989cf0570fc51/Piccolo-2B-VL-1124/scores.json) | 65,536 tokens |
| [Piccolo-4B-VL](https://huggingface.co/agentscope-ai/Piccolo-4B-VL/tree/dd7a73223240e04bd4e9afc9b6be6a712bb537e0) | 0.3 | 57.36 | [scores.json](https://huggingface.co/datasets/agentscope-ai/Piccolo_decision_index_results/blob/f82ef9fc3412e1a77d9a6437fc2989cf0570fc51/Piccolo-4B-VL-1124/scores.json) | 65,536 tokens |
| [Piccolo-9B-VL](https://huggingface.co/agentscope-ai/Piccolo-9B-VL/tree/ecb5d18135543cbfe5b62f1793842b21a23c7691) | 0.3 | 61.23 | [scores.json](https://huggingface.co/datasets/agentscope-ai/Piccolo_decision_index_results/blob/f82ef9fc3412e1a77d9a6437fc2989cf0570fc51/Piccolo-9B-VL-1124/scores.json) | 65,536 tokens |
| [Piccolo-27B-VL](https://huggingface.co/agentscope-ai/Piccolo-27B-VL-1124/tree/7e0763e3f1b409bfd8563f83161537cb1ff45f0d) | 0.3 | 70.05 | [scores.json](https://huggingface.co/datasets/agentscope-ai/Piccolo_decision_index_results/blob/f82ef9fc3412e1a77d9a6437fc2989cf0570fc51/Piccolo-27B-VL-1124/scores.json) | 65,536 tokens |

- [Complete results](https://huggingface.co/datasets/agentscope-ai/Piccolo_decision_index_results/tree/f82ef9fc3412e1a77d9a6437fc2989cf0570fc51)
- [`piccolo_text_engine:PiccoloText`](https://github.com/agentscope-ai/Piccolo/blob/6937e07bc6462348929e6c2c3cd78b01ab365420/inference/hf_advanced/piccolo_text_engine.py) with [Decision Index `25c6ec7`](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d)
- 1 × NVIDIA H20 GPU, BF16 weights and GDN projections, PyTorch SDPA
- Up to 255 options per choice question

## Run

```bash
git clone https://github.com/agentscope-ai/Piccolo.git
cd Piccolo
git checkout 6937e07bc6462348929e6c2c3cd78b01ab365420
cd inference/hf_advanced

hf download agentscope-ai/Piccolo-0.8B-VL \
  --revision b8a0f7419c73f4ac639ba603cc7b01817de18719 \
  --local-dir /models/Piccolo-0.8B-VL-1124

hf download agentscope-ai/Piccolo-2B-VL \
  --revision 464360d08d45a7acc557ee116e12e2a24d69d184 \
  --local-dir /models/Piccolo-2B-VL-1124

hf download agentscope-ai/Piccolo-4B-VL \
  --revision dd7a73223240e04bd4e9afc9b6be6a712bb537e0 \
  --local-dir /models/Piccolo-4B-VL-1124

hf download agentscope-ai/Piccolo-9B-VL \
  --revision ecb5d18135543cbfe5b62f1793842b21a23c7691 \
  --local-dir /models/Piccolo-9B-VL-1124

hf download agentscope-ai/Piccolo-27B-VL-1124 \
  --revision 7e0763e3f1b409bfd8563f83161537cb1ff45f0d \
  --local-dir /models/Piccolo-27B-VL-1124
```

The evaluation command below uses Piccolo-4B-VL as an example.

```bash
CUDA_VISIBLE_DEVICES=0 PRECISION=bf16 TEXT_SUITE=/path/to/suite-0.3 \
  bash eval_decision_index_text.sh \
    /models/Piccolo-4B-VL-1124 \
    /path/to/results/Piccolo-4B-VL-1124
```
