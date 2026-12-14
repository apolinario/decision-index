# Submissions

| Model | Weights | Results | Engine | Hardware | Settings |
|---|---|---|---|---|---|
| manas-12B-2612 | https://huggingface.co/hitl-systems/manas-12B-2612 | https://huggingface.co/datasets/hitl-systems/decision-index-results/tree/main/runs/manas-12B-2612 (`scores.json`, complete) | kit `http` engine @ 25c6ec7 against `strands-decider serve` @ db0a7bd, `/v1/systemone` | 8 × RTX PRO 6000, one request at a time per GPU | defaults; temperature 1.132 in `decision_config.json`; no capacity limits |
