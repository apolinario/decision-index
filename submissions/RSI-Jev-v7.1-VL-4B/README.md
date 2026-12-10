# RSI-Jev v7.1-VL 4B

[shgao/rsi-jev-v7.1-vl-4b](https://huggingface.co/shgao/rsi-jev-v7.1-vl-4b) is fine-tuned from Qwen3.5-4B (the instruction-tuned model), with decision heads after layers 16, 20 and 32; 4.69B parameters including the vision tower, which this suite does not use. It reads the state, the questions and every option in one forward pass and returns a probability for each option; it generates nothing. This run uses the default effort (unset): one threshold, 0.80 on the calibrated top probability, at layers 16 and 20 for multi-question requests; a single question is answered at layer 32.

| | |
|---|---|
| Decision Index 0.3 public index | 63.04 (raw 72.03) |
| Requests | 140,178 of 140,178 scoreable, all answered, none unsupported, no errors |
| Median request time | 28.7 ms (one request at a time, 1× RTX PRO 6000 Blackwell) |

## Run

```sh
pip install "rsi-jev[fast,vision] @ git+https://github.com/Shanghua-Gao/RSI-Jev@0a02c35b11bd51371466803248e68755e27d7951"
rsi-jev serve v7.1-vl-4b --port 8000          # effort unset, as run; 32,768-token and 5,120-option caps; longer is a 422, never cut

git clone https://github.com/apolinario/decision-index && cd decision-index && git checkout 9eb2dbe   # edition 0.3
python -m decision_index pipeline --engine http --option base_url=http://127.0.0.1:8000 \
    --option model=jev-latest --out runs/RSI-Jev-v7.1-VL-4B
python -m decision_index score --edition 0.3 --results results.jsonl.gz --out rescore   # the published file
```

The checkpoint is self-contained (tokenizer, embeddings, the 32 layers, the vision tower and the three heads); nothing is fetched from the base model. The package's `meta.json` turns on the input format and head normalisation it was trained with (`serve_env`: option echo, prefix-bidirectional attention, aux QK-norm); the server applies it at load, so nothing needs to be set. Leave `effort` out of the request and `RSIJEV_EFFORT` unset to get the default this run used.

## Notes

- **How the run was made.** The 0.2.1 suite (150,759 requests) ran with the kit at `87d4650` in seven parts against the same server and checkpoint, and the 2,638 rebuilt GSM8K requests ran under 0.3, as the 0.3 README describes for a resumed 0.2.1 run; all eight parts on 1× RTX PRO 6000 Blackwell. `results.jsonl.gz` is the runner rows of those runs, concatenated and unedited; the old GSM8K and ForecastBench rows are in it and the 0.3 scorer skips them. `environment.json` lists each part's own record.
- **Checkpoint.** The run was made before the upload. Every file it served is byte-identical to the Hugging Face repo at tag `v7.1-VL` (commit `e9f0c021`); each part checked every file against the release `SHA256SUMS` before starting.
- **Code.** The run used RSI-Jev at `9a29ea0` (the v7.0-VL release code) plus the aux QK-norm head code that v7.1-VL adds. The release merge `0a02c35` serves the same package with bitwise identical outputs: checked on a 4,001-request sample of this suite on one node, and against the same requests of this run on another.
- **Deterministic serving.** The server fixes the configurations of six fla kernels instead of autotuning them at startup (every part logged "tune pin: 6 of 6 kernels"), so a re-run should reproduce these answers.
- **No truncation.** A question longer than 32,768 tokens would get a 422 ("maximum context length") and be recorded as unsupported; none was.
- **Scores.** `score --edition 0.3` on the published `results.jsonl.gz` (kit `9eb2dbe`) gives 63.04, `"complete": true`, 140,178 completed.
