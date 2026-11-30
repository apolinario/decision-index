# Decision Index Submissions

| Board | Model | Model Repo | Results Dataset | Public Score | Engine & Options | Kit Commit | Hardware | Image Resolution / Limits |
|---|---|---|---|---:|---|---|---|---|
| **vision** | MintByte-VL-9B | [mintbyte/MintByte-VL-9B](https://huggingface.co/mintbyte/MintByte-VL-9B) | [<MintByte-9B-DecisionIndex-Results>](https://huggingface.co/datasets/mintbyte/MintByte-9B-DecisionIndex-Results>) (`vision/vision-scores.json`) | 86.41 | `d3_engine:D3Engine` (`batch_size=8`, `permutation_average=0`, `ocr_enabled=auto` → PP-OCRv5 mobile) | `25c6ec7` | 2×8 NVIDIA A800-SXM4-80GB | Native up to 1,638,400 px (1.6 MP cap, `min_pixels=409,600`); ≤255 options; no truncation; `enable_videos=0` |
| **text** | MintByte-VL-9B | [mintbyte/MintByte-VL-9B](https://huggingface.co/mintbyte/MintByte-VL-9B) | [<MintByte-9B-DecisionIndex-Results>](https://huggingface.co/datasets/mintbyte/MintByte-9B-DecisionIndex-Results>) (`text/scores.json`) | 73.74 | `d3_engine:D3Engine` (`batch_size=8`, `permutation_average=0`, OCR skipped) | `25c6ec7` | 2×8 NVIDIA A800-SXM4-80GB | Text-only (262K native context); ≤255 options; no truncation |


