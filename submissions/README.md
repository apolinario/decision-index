# Model submissions

| Model | Model repository | Complete public results | Engine / hardware / settings |
|---|---|---|---|
| Zils Chorus 1.0 | [zils-ai/zils-chorus-1](https://huggingface.co/zils-ai/zils-chorus-1/tree/73d51b15c69ff15ecd092ba17c0870f702073ea7) | [Decision Index 0.3 scores.json](https://huggingface.co/datasets/zils-ai/zils-chorus-1-results/blob/94f099eb072b608635309b04dab17ca76f55b5bc/runs/zils-chorus-1/scores.json) | REAX Engine, unmodified, from `decisionmodels/REAX-1.4@5fe7ccea482bc7d63c65296eae1df5763ce04564` (`engine/` in the model repository): in-process `reax14_engine:Reax14Engine`, options `config=chorus-1.json`, `model=/model`; kit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`; public run on 1 x NVIDIA B300 with `chorus-1-b300.json` (attention kernel off), built for 1 x RTX PRO 6000 96GB; three parts, equal weights: utopia-r2-v1 (row-wise FP8), karpo-decision-31B (NVFP4), Jeffan-27B-1211 (FP8); one request at a time, no test-time augmentation; compact results. |
