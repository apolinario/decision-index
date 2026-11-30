# Model submissions

## Vision

| Model | Licence | Edition | Public Vision Index | Complete results | Declared limits |
| :--- | :--- | :---: | ---: | :--- | :--- |
| [Minimodels Optical](https://huggingface.co/minimodels-ai/optical/tree/a2203bb4fbc5cd5506d7565b84ea2479b255f0ef) | Apache-2.0 | 0.3 | **73.32** (`73.3186`) | [`vision-scores.json`](https://huggingface.co/datasets/minimodels-ai/optical-decision-index-results/blob/7741dd0e71a0f95f755fa84040a115423d444d32/runs/vision-minimodels-optical-0.3/vision-scores.json) · [`scores.json`](https://huggingface.co/datasets/minimodels-ai/optical-decision-index-results/blob/7741dd0e71a0f95f755fa84040a115423d444d32/runs/vision-minimodels-optical-0.3/scores.json) · [`environment.json`](https://huggingface.co/datasets/minimodels-ai/optical-decision-index-results/blob/7741dd0e71a0f95f755fa84040a115423d444d32/runs/vision-minimodels-optical-0.3/environment.json) | Up to 8 images per request (`max_pixels = 1,638,400`, fixed `560` image soft tokens per image), up to 256 options, no truncation (`12,210 / 12,210` answered, `0` unsupported, `0` errors) |

- **Model & inference code**: [`minimodels-ai/optical` @ `a2203bb4`](https://huggingface.co/minimodels-ai/optical/tree/a2203bb4fbc5cd5506d7565b84ea2479b255f0ef) (`Apache-2.0` weights and bundled `server.py`)
- **Complete public run**: [`minimodels-ai/optical-decision-index-results` @ `7741dd0e`](https://huggingface.co/datasets/minimodels-ai/optical-decision-index-results/tree/7741dd0e71a0f95f755fa84040a115423d444d32/runs/vision-minimodels-optical-0.3) (`complete: true`, `12,210 / 12,210` `ok`, `missing_rows: 0`, kit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`)
- **Hardware**: Public validation run executed in BF16 PyTorch on unified-memory Apple M5 Ultra (96 GB); single-GPU CUDA deployment on `1 × NVIDIA RTX PRO 6000` uses the bundled online FP8 (`E4M3`) linear path in `server.py` (`~231 ms` single-pass median latency, well within the `<= 1,000 ms` median/mean/p80 qualification threshold).
- **Inference settings**: Single-pass non-thinking readout (`cot_config.enabled = false`, `speculative_config.enabled = false`, `COT_BUDGET_PROFILE=off`), native resolution capped at `1,638,400` pixels (`1.6 MP`) with fixed `560` soft tokens per image (`resolution_policy = "560"`), bidirectional vision+prompt attention (`hybrid_bos_sink_causal_tail`), and the repository's shipped Pass-1 calibration (`default_readout_orders = 2` with `prob_avg` when Pass-1 margin `< 0.35`; `temperatures_1order.choice = 3.68692`, `temperatures_2order.choice = 3.83564`).

### Run (`1 × NVIDIA RTX PRO 6000`)

```bash
# 1. Download pinned model & serving code (or build the bundled Dockerfile)
hf download minimodels-ai/optical \
  --revision a2203bb4fbc5cd5506d7565b84ea2479b255f0ef \
  --local-dir ./optical

# 2. Pin fixed 560-token (<= 1.6 MP) single-pass (cotoff) vision config
python3 -c '
import json
cfg = json.load(open("./optical/configs/calibration.json"))
cfg["resolution_policy"] = "560"
cfg["cot_config"]["enabled"] = False
cfg["speculative_config"]["enabled"] = False
json.dump(cfg, open("./optical/configs/calibration_vision_560.json", "w"), indent=2)
'

# 3. Start the bundled /v1/systemone server (online FP8 LM linears + BF16 vision encoder on CUDA)
COT_BUDGET_PROFILE=off python3 ./optical/server.py \
  --model-dir ./optical \
  --calibration ./optical/configs/calibration_vision_560.json \
  --host 127.0.0.1 \
  --port 8000

# 4. Run and score the Decision Index 0.3 public vision suite
decision-index vision pipeline \
  --dir work/vision \
  --engine decide \
  --option base_url=http://127.0.0.1:8000 \
  --option protocol=decisions \
  --option path=/v1/systemone \
  --option model=minimodels-ai/optical \
  --option max_pixels=1638400 \
  --out runs/vision-minimodels-optical-0.3
```
