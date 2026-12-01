# Submissions



| model | model repo | results | engine / code | hardware | settings |
|---|---|---|---|---|---|
| ZTE-AIM/NTele-Decision | [ZTE-AIM/NTele-Decision](https://huggingface.co/ZTE-AIM/NTele-Decision) @ ac941f4 | [runs/ZTE-AIM/NTele-Decision-decision-index-results](https://huggingface.co/datasets/ZTE-AIM/NTele-Decision-decision-index-results/tree/main/runs/NTele-Decision) (public 0.3: 68.36, complete)| kit 0.3 (f8552a1), `http` engines against `ntele-decide serve` from [NTele-decisions](https://github.com/Jiangxg/NTele-decisions) @ 9486b6b (`/v1/systemone`), SGLang >=0.5.20 | 8x H800 80 GB, one server per GPU; | BF16; one forward pass per question, option-letter read-out, nothing generated;262,144-token context; 0 errors, 0 unsupported |
