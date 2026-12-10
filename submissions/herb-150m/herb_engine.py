"""In-process `apolinario/decision-index` Engine adapter for `ericlewis/herb-150m`.

Enforces Decision Index compliance:
- `max_seq_len=32768` (configurable via option or `HERB_MAX_SEQ_LEN`)
- `on_overflow="error"` (never truncates; maps overflow `ValueError` -> `Unsupported`)
- Spark / `aarch64` Triton guard (avoids broken Triton/Inductor paths on GB10)

Usage with `apolinario/decision-index`:
    PYTHONPATH="submissions/herb-150m" python -m decision_index pipeline \\
      --edition 0.3 --suite-dir suite-0.3 \\
      --engine herb_engine:HerbEngine \\
      --option model=ericlewis/herb-150m \\
      --option revision=6bff1d3c61164c958b8fb79771b16278b7862b41 \\
      --option max_seq_len=32768 --option orders=1 \\
      --out runs/herb-150m-v1.1.4
"""

from __future__ import annotations

import os
import platform
from typing import Any, Mapping

try:
    from decision_index.engines.base import Engine as _BaseEngine
    from decision_index.engines.base import Unsupported
except ImportError:  # pragma: no cover - fallback when decision_index is not installed

    class Unsupported(Exception):
        """Fallback Unsupported exception matching decision_index.engines.base.Unsupported."""

    class _BaseEngine:
        name = "base"
        latency = ""

        def __init__(self, **options: Any) -> None:
            self.options = options
            self.provenance: dict[str, Any] = {}


DEFAULT_MODEL_ID = "ericlewis/herb-150m"
DEFAULT_REVISION = "6bff1d3c61164c958b8fb79771b16278b7862b41"
DEFAULT_MAX_SEQ_LEN = 32768


def apply_spark_triton_guard() -> bool:
    """Disable Triton/Inductor paths and redirect TRITON_CACHE_DIR on aarch64 (DGX Spark GB10).

    Returns True when the guard was activated.
    """
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64") and os.environ.get("HERB_ALLOW_SPARK_TRITON") != "1":
        os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")
        os.environ.setdefault("HERB_COMPILE", "0")
        os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_{os.getuid()}")
        return True
    return False


def normalize_question_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a Decision Index question spec into `HerbForDecisions.ask_many` format."""
    out = dict(spec)
    raw_kind = out.get("kind", out.get("type", "choice"))
    norm_kind = str(raw_kind).strip().lower() if raw_kind is not None else "choice"
    if norm_kind == "verify":
        norm_kind = "noul"
    out["type"] = norm_kind
    if "kind" in out:
        out["kind"] = norm_kind
    if norm_kind == "choice" and "criteria" in out and "options" not in out:
        out["options"] = out["criteria"]
    elif norm_kind == "score" and "criteria" in out and "levels" not in out:
        out["levels"] = out["criteria"]
    if out.get("question") is None and out.get("instructions") is None:
        out["question"] = ""
    return out


def _is_capacity_overflow(exc: ValueError) -> bool:
    msg = str(exc).lower()
    markers = (
        "exceeds max_seq_len",
        "exceed max_seq_len",
        "maximum context length",
        "context window",
        "too many tokens",
        "options per choice",
    )
    return any(m in msg for m in markers)


class HerbEngine(_BaseEngine):
    """In-process Decision Index engine wrapping `HerbForDecisions`."""

    name = "herb"
    latency = "In-process HerbForDecisions.ask_many wall time (tokenization + forward + calibrated readout)."

    def __init__(
        self,
        model: str = DEFAULT_MODEL_ID,
        revision: str | None = DEFAULT_REVISION,
        device: str | None = None,
        dtype: str = "bfloat16",
        max_seq_len: int | None = None,
        orders: int = 1,
        _model_instance: Any | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.spark_triton_guard = apply_spark_triton_guard()
        self.model_id = model
        self.revision = revision
        self.orders = max(1, int(orders))

        env_max_len = (os.environ.get("HERB_MAX_SEQ_LEN") or "").strip()
        resolved_max_len = (
            int(max_seq_len)
            if max_seq_len is not None
            else (int(env_max_len) if env_max_len else DEFAULT_MAX_SEQ_LEN)
        )
        self.max_seq_len = resolved_max_len
        self.on_overflow = "error"

        if _model_instance is not None:
            self.device = device or "cpu"
            self.dtype = str(dtype)
            self.model = _model_instance
        else:
            import torch
            from transformers import AutoModelForMultipleChoice

            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.dtype = str(dtype)
            torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
            load_kwargs: dict[str, Any] = {
                "trust_remote_code": True,
                "dtype": torch_dtype,
                "max_seq_len": self.max_seq_len,
                "on_overflow": self.on_overflow,
            }
            if revision:
                load_kwargs["revision"] = revision
            self.model = (
                AutoModelForMultipleChoice.from_pretrained(model, **load_kwargs)
                .to(self.device)
                .eval()
            )

        self.provenance = {
            "kind": "in_process",
            "repo": self.model_id,
            "revision": self.revision,
            "device": self.device,
            "dtype": self.dtype,
            "max_seq_len": self.max_seq_len,
            "on_overflow": self.on_overflow,
            "orders": self.orders,
            "spark_triton_guard": self.spark_triton_guard,
        }

    def __call__(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, Any], None]:
        qids = list(questions.keys())
        q_list = [normalize_question_spec(questions[qid]) for qid in qids]
        try:
            results = self.model.ask_many(
                state,
                q_list,
                orders=self.orders,
                max_seq_len=self.max_seq_len,
                on_overflow=self.on_overflow,
            )
        except ValueError as exc:
            if _is_capacity_overflow(exc):
                raise Unsupported(str(exc)) from exc
            raise
        answers: dict[str, Any] = {}
        for qid, ans in zip(qids, results):
            out = dict(ans) if isinstance(ans, Mapping) else ans
            if isinstance(out, dict) and out.get("type") == "noul" and "noul" not in out:
                probs = out.get("probabilities")
                if isinstance(probs, Mapping) and "true" in probs:
                    out["noul"] = float(probs["true"])
            answers[str(qid)] = out
        return {"model": self.model_id, "answers": answers}, None
