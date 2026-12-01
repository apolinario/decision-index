# Valrico-400M-v4

**Valrico-400M-v4** ([`eppingt/Valrico-400M-v4`](https://huggingface.co/eppingt/Valrico-400M-v4/tree/0cd72087e0be6d264452644ae570e902bca18d15) @ `0cd72087` — exact commit `0cd72087e0be6d264452644ae570e902bca18d15`, Strict Apache-2.0) is a 400M-parameter ModernBERT-based typed-decision encoder warm-started from `Valrico-400M-v2` (`jhu-clsp/ettin-encoder-400m`). It scores `choice` and `noul` questions in a single forward pass with deterministic structured ops routing (`enable_ops_router=True`) and large-option-set chunking (`auto_chunk_large_options=True`), while strictly enforcing zero truncation (`trim_long_records=False`, raising `Unsupported` above `8,192` tokens).

## Submitted Run Summary (Decision Index 0.3 Public Suite)

- **Results:** [`eppingt/decision-index-results`](https://huggingface.co/datasets/eppingt/decision-index-results/tree/52193ae6a0ece19a0d81e95ae2d64b7803f434c7/runs/valrico-400m-v4) @ `52193ae6` ([`scores.json`](https://huggingface.co/datasets/eppingt/decision-index-results/blob/52193ae6a0ece19a0d81e95ae2d64b7803f434c7/runs/valrico-400m-v4/scores.json))
- **Public 0.3 Index:** **26.94** (`raw_index = 45.07`, `breadth_skill = 23.77`, `complete = true`)
- **Area Skills:** `retrieval = 45.90%`, `tools = 39.43%`, `language = 28.34%`, `knowledge = 9.08%`, `arts = 8.71%`
- **Coverage:** `140,170` / `140,178` scoreable requests `ok`, **`8` unsupported** (`5` ToolRet, `1` ContractNLI, `1` POP909-CL, `1` HLE), **`0` errors** *(raw suite incl. excluded: `140,297` `ok`, `323` `unsupported`)*
- **Latency (`1 × NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB`):** `8.8 ms` median · `16.2 ms` mean · `38.8 ms` p95
- **Declared Limits & Settings:** Text only; `max_tokens=8192`, `trim_long_records=False` (zero truncation; raises `Unsupported` > 8192 tokens), `batch_tokens=32768`, `enable_ops_router=True`, `auto_chunk_large_options=True`, `symmetrize=False`, `bf16`

## Reproduction

```bash
PYTHONPATH="submissions/valrico-400m-v4" python -m decision_index pipeline \
  --edition 0.3 \
  --engine di_engine:ValricoV4Engine \
  --option model=eppingt/Valrico-400M-v4 \
  --option revision=0cd72087e0be6d264452644ae570e902bca18d15 \
  --compact --out runs/valrico-400m-v4
```

## Rescoring the Submitted Predictions

```bash
hf download eppingt/decision-index-results \
  --repo-type dataset \
  --revision 52193ae6a0ece19a0d81e95ae2d64b7803f434c7 \
  --include "runs/valrico-400m-v4/*" --local-dir submission
gzip -dc submission/runs/valrico-400m-v4/results.jsonl.gz > submitted-results.jsonl
python -m decision_index score --edition 0.3 --results submitted-results.jsonl
```
