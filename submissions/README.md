# Model submissions

## Text

| Model | Edition | Decision Index | Complete results | Declared limits |
|---|---|---:|---|---|
| [Artemis-Decision-9B](https://huggingface.co/turintech/Artemis-Decision-9B/tree/8b99566dcd09570a78b5aa7a80fb93741089d125) | 0.3 | 64.35 | [scores.json](https://huggingface.co/datasets/turintech/Artemis-Decision-9B-decision-index-0.3/blob/65a24755fb702c8de1875bb9d919b891441efbe5/runs/artemis-decision-9b/scores.json) | 32,768 tokens for the state plus the longest question and 65,536 for a whole request; longer requests are refused as `Unsupported`, never truncated. None was refused in this run. `score` questions are not supported (the suite has none). |

- Complete results: https://huggingface.co/datasets/turintech/Artemis-Decision-9B-decision-index-0.3/tree/65a24755fb702c8de1875bb9d919b891441efbe5/runs/artemis-decision-9b
- Engine: `artemis_engine:ArtemisDecisionEngine` from the model repo, on OneJev `81ce62f` with the repo's `serve.patch`; kit `apolinario/decision-index` @ `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`
- Hardware: 4 x NVIDIA H200, bf16, one process and one request at a time on each GPU. The 140,178 scoreable requests were split into four disjoint row files, each run with `decision_index run --compact`, and the four `results.jsonl` files were joined unedited and scored with `decision_index score`. The split script, its manifest and each part's `environment.json` are in `parts/` of the results.
- Settings: no truncation, no option filtering, the runtime's one fixed rendering for every benchmark, no calibration

## Run

```bash
git clone https://huggingface.co/turintech/Artemis-Decision-9B
git -C Artemis-Decision-9B checkout 8b99566dcd09570a78b5aa7a80fb93741089d125
bash Artemis-Decision-9B/setup.sh        # tested in pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel
PYTHONPATH=./Artemis-Decision-9B python -m decision_index pipeline \
  --engine artemis_engine:ArtemisDecisionEngine --option model=./Artemis-Decision-9B \
  --out runs/artemis-decision-9b
```
