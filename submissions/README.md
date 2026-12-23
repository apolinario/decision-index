# Model submissions


## Text

| Model | Edition | Decision Index | Complete results | Declared limits |
|---|---|---:|---|---|
| [lgd-branch-4B](https://huggingface.co/dream-only/lgd-branch-4B/tree/b59efce230f67a3c4b90455c3dc457738fbdd25c) | 0.3 | 66.12 | [scores.json](https://huggingface.co/datasets/dream-only/lgd-branch-4B-decision-index/blob/13958e19637de7366b0ea26ffe779702f90310ad/runs/lgd-branch-4B/scores.json) | 65,536 tokens per question branch; longer requests are rejected with HTTP 422, not truncated |

- Complete results: https://huggingface.co/datasets/dream-only/lgd-branch-4B-decision-index/tree/13958e19637de7366b0ea26ffe779702f90310ad
- Hardware: 1 x NVIDIA H200, bf16


## Run

Install PyTorch 2.10.0 for your CUDA version (the run used `2.10.0+cu129`), then exactly these versions:

```bash
pip install "transformers==5.20.2" "accelerate==1.15.0" "flash-linear-attention==0.4.0" \
  "pydantic==2.12.3" "fastapi==0.135.1" "uvicorn==0.41.0" "numpy==1.26.4"
pip install --no-build-isolation "causal-conv1d==1.7.0"
```

Download the model at the pinned revision and start the server. The serving code is in the model repo (`simple-jev/`). The defaults of `start_server.sh` are not the settings of this run; set them as below (`PROMPT_POLICY=di_v1` is required):

```bash
hf download dream-only/lgd-branch-4B --revision b59efce230f67a3c4b90455c3dc457738fbdd25c --local-dir lgd-branch-4B
cd lgd-branch-4B

ENV_SERVER_PORT=30000 \
MAX_MODEL_LEN=65536 \
MAX_BATCH_SIZE=16 \
MAX_BATCH_TOKENS=65536 \
PROMPT_POLICY=di_v1 \
SERVED_MODEL_NAME=lgd-branch-4B \
bash simple-jev/start_server.sh
```

Run and score the public suite with the kit (commit `25c6ec7`), from a directory that contains `suite-0.3/`:

```bash
python -m decision_index run --engine http \
  --option base_url=http://127.0.0.1:30000 \
  --option model=lgd-branch-4B \
  --compact --out runs/lgd-branch-4B
python -m decision_index score --results runs/lgd-branch-4B/results.jsonl
```
