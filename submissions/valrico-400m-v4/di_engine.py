"""Official Decision Index 0.3 / 0.4.x compliant adapter for Valrico-400M-v4.

Enforces zero truncation: any request whose tokenized sequence (even under large-option
chunking) exceeds max_tokens raises decision_index.engines.Unsupported so unanswered
rows are scored as unsupported rather than silently truncated.

Usage with decision_index:
    python -m decision_index pipeline \\
        --engine di_engine:ValricoV4Engine \\
        --option model=eppingt/Valrico-400M-v4 \\
        --compact --out runs/valrico-400m-v4
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from decision_index.engines.base import Engine, Unsupported, text


def _opt(k: Any, v: Any) -> str:
    return str(k) if v is None else str(v)


def _poles(q: dict[str, Any]) -> list[str]:
    c = q.get("criteria")
    if isinstance(c, dict) and "false" in c and "true" in c:
        return [str(c["false"]), str(c["true"])]
    return ["false", "true"]


def _load_local_module(module_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {module_name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class ValricoV4Engine(Engine):
    """Zero-truncation Decision Index adapter wrapping Valrico-400M-v4 and ValricoEngine."""

    name = "valrico_v4"
    latency = "In-process request wall time including tokenization, option scoring, and ops routing; excludes model loading."

    def __init__(
        self,
        model: str = "eppingt/Valrico-400M-v4",
        revision: str | None = None,
        device: str | None = None,
        max_tokens: int = 8192,
        batch_tokens: int = 32768,
        enable_ops_router: bool = True,
        auto_chunk_large_options: bool = True,
        **options: Any,
    ) -> None:
        super().__init__(
            model=model,
            revision=revision,
            max_tokens=int(max_tokens),
            batch_tokens=int(batch_tokens),
            trim_long_records=False,
            enable_ops_router=bool(enable_ops_router),
            auto_chunk_large_options=bool(auto_chunk_large_options),
            symmetrize=False,
            **options,
        )
        import torch

        if os.path.isdir(model):
            src = Path(model).resolve()
        else:
            from huggingface_hub import snapshot_download

            src = Path(snapshot_download(model, revision=revision)).resolve()

        if str(src) not in sys.path:
            sys.path.insert(0, str(src))

        valrico_mod = _load_local_module("valrico", src / "valrico.py")
        engine_mod = _load_local_module("valrico_engine", src / "valrico_engine.py")

        self.m = valrico_mod.Valrico.load(str(src), device=device)
        self.max_tokens = int(max_tokens)
        self.batch_tokens = int(batch_tokens)
        self.m.max_len = self.max_tokens
        self.eng = engine_mod.ValricoEngine(
            self.m,
            symmetrize=False,
            trim_long_records=False,
            enable_ops_router=bool(enable_ops_router),
            auto_chunk_large_options=bool(auto_chunk_large_options),
        )
        self.provenance = {
            "repo": model,
            "revision": revision or "main",
            "loader": "di_engine.py:ValricoV4Engine",
            "max_tokens": self.max_tokens,
            "batch_tokens": self.batch_tokens,
            "trim_long_records": False,
            "enable_ops_router": bool(enable_ops_router),
            "auto_chunk_large_options": bool(auto_chunk_large_options),
            "symmetrize": False,
            "dtype": str(next(self.m.model.parameters()).dtype),
            "device": str(self.m.device),
            "torch": torch.__version__,
        }

    def _validate_length_and_build_item(self, st: str, rec_ids: list[int], q: dict[str, Any]) -> dict[str, Any]:
        qtype = q["type"]
        if qtype not in ("choice", "noul"):
            raise Unsupported(f"Unsupported question type {qtype}")
        if qtype == "choice" and len(q["criteria"]) < 2:
            raise Unsupported("a choice question needs at least two options")

        opts = [_opt(ck, cv) for ck, cv in q["criteria"].items()] if qtype == "choice" else _poles(q)
        q_text = str(q.get("instructions") or "")
        enc = self.m._enc([q_text] + opts)
        q_ids = enc[0]
        opt_ids_list = enc[1:]

        item = {
            "record": st,
            "question": q_text,
            "options": opts,
            "record_type": None,
        }

        chunked = self.eng._should_chunk_options(item, self.m.tok, self.max_tokens)
        if not chunked:
            prefix_len = 2 + len(q_ids) + sum(1 + len(o) for o in opt_ids_list) + 1
            total_len = prefix_len + len(rec_ids) + 1
            room = self.max_tokens - prefix_len - 1
            if room < 16 or total_len > self.max_tokens:
                raise Unsupported(
                    f"question of {total_len} tokens (prefix={prefix_len}) exceeds max_tokens={self.max_tokens}"
                )
        else:
            chunk_cap = max(4, int(self.eng.max_options_per_pass or 16))
            anchor_cost = 1 + len(opt_ids_list[0])
            top_other_costs = sorted((1 + len(o) for o in opt_ids_list[1:]), reverse=True)[: chunk_cap - 1]
            # Worst possible 16-option combination could also occur in finalist pass
            top_all_costs = sorted((1 + len(o) for o in opt_ids_list), reverse=True)[:chunk_cap]
            max_opt_cost = max(anchor_cost + sum(top_other_costs[: chunk_cap - 1]), sum(top_all_costs))
            max_chunk_prefix = 2 + len(q_ids) + max_opt_cost + 1
            worst_len = max_chunk_prefix + len(rec_ids) + 1
            room = self.max_tokens - max_chunk_prefix - 1
            if room < 16 or worst_len > self.max_tokens:
                raise Unsupported(
                    f"chunked question of {worst_len} tokens (worst_prefix={max_chunk_prefix}) "
                    f"exceeds max_tokens={self.max_tokens}"
                )
        return item

    def __call__(self, state: Any, questions: dict[str, Any]) -> tuple[dict[str, Any], None]:
        st = text(state)
        rec_ids = self.m._enc([st])[0] if st else []
        keys = list(questions)
        items = [self._validate_length_and_build_item(st, rec_ids, questions[k]) for k in keys]

        outs = self.eng.decide_many(items, batch_tokens=self.batch_tokens)
        answers: dict[str, Any] = {}
        for k, out in zip(keys, outs):
            q = questions[k]
            probs_list = out["probs"]
            if q["type"] == "choice":
                probs = dict(zip(q["criteria"], probs_list))
                answers[k] = {
                    "type": "choice",
                    "choice": max(probs, key=probs.get),
                    "probabilities": probs,
                }
            else:
                answers[k] = {"type": "noul", "noul": float(probs_list[1])}
        return {"model": self.provenance["repo"], "answers": answers}, None

    def synchronize(self) -> None:
        import torch

        if self.m.device.type == "cuda":
            torch.cuda.synchronize()

    def runtime(self) -> dict[str, Any]:
        return dict(self.provenance)
