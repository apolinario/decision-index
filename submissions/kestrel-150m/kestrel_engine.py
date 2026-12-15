"""Standalone `apolinario/decision-index` Engine for `ericlewis/kestrel-150m`.

Zero `testforge` package imports required: dynamically loads `modeling_kestrel.py`
directly from the resolved model bundle directory (local path or HF snapshot).

Enforces Decision Index compliance:
  - `max_seq_len=32768` (`on_overflow="error"`, never truncates)
  - Automatic pure-T `calib.json` calibration (`zero_bias=True`, `b == 0.0`)
  - Spark / `aarch64` Triton guard

Usage with `apolinario/decision-index`:
    PYTHONPATH="submissions/kestrel-150m" python -m decision_index pipeline \
      --edition 0.3 --suite-dir suite-0.3 \
      --engine kestrel_engine:KestrelEngine \
      --option model=ericlewis/kestrel-150m \
      --option revision=e16ba3818eec96f634f32451518ae0c4bcf05980 \
      --option max_seq_len=32768 --option orders=1 \
      --out runs/kestrel-150m-v1
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Mapping

try:
    from decision_index.engines.base import Engine as _BaseEngine
    from decision_index.engines.base import Unsupported
except ImportError:  # pragma: no cover

    class Unsupported(Exception):
        """Fallback Unsupported exception matching decision_index.engines.base.Unsupported."""

    class _BaseEngine:
        name = "base"
        latency = ""

        def __init__(self, **options: Any) -> None:
            self.options = options
            self.provenance: dict[str, Any] = {}


DEFAULT_MODEL_ID = 'ericlewis/kestrel-150m'
DEFAULT_MODEL_NAME = 'kestrel-150m'
DEFAULT_REVISION = 'e16ba3818eec96f634f32451518ae0c4bcf05980'
DEFAULT_MAX_SEQ_LEN = 32768


def apply_spark_triton_guard() -> bool:
    """Disable Triton/Inductor paths on aarch64 (DGX Spark GB10) unless overridden."""
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64") and os.environ.get("KESTREL_ALLOW_SPARK_TRITON") != "1":
        os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")
        os.environ.setdefault("HERB_COMPILE", "0")
        os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_cache_{os.getuid()}")
        return True
    return False


def _load_modeling_module(bundle_dir: Path):
    mod_path = bundle_dir / "modeling_kestrel.py"
    if not mod_path.is_file():
        local_fallback = Path(__file__).resolve().parent / "modeling_kestrel.py"
        if local_fallback.is_file():
            mod_path = local_fallback
        else:
            raise FileNotFoundError(f"Missing standalone modeling_kestrel.py in {bundle_dir}")
    mod_name = "_kestrel_standalone_" + str(abs(hash(str(mod_path.resolve()))))
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _is_overflow_or_unsupported(exc: Exception, mod: Any) -> bool:
    if isinstance(exc, getattr(mod, "UnsupportedQuestionError", ())):
        return True
    msg = str(exc).lower()
    return any(m in msg for m in ("exceeds max_len", "exceeds max_seq_len", "maximum sequence", "unsupported"))


class KestrelEngine(_BaseEngine):
    """Standalone Decision Index engine wrapping `HerbRRecurrentEncoder`."""

    name = 'kestrel-150m'
    latency = "In-process wall time: tokenization, length-bucketed BF16/FP32 forward pass, T=2 recurrence + gated state cosine, zero-bias calibration."

    def __init__(
        self,
        run: str | None = None,
        model: str | None = None,
        revision: str | None = None,
        max_len: int = DEFAULT_MAX_SEQ_LEN,
        token_budget: int = 65536,
        calib: str | None = None,
        device: str | None = None,
        orders: int = 1,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        apply_spark_triton_guard()
        import torch

        bundle_ref = str(run or model or os.environ.get("KESTREL_MODEL") or DEFAULT_MODEL_ID)
        rev = revision or os.environ.get("KESTREL_REVISION") or (DEFAULT_REVISION if bundle_ref == DEFAULT_MODEL_ID else None)
        bundle_path = Path(bundle_ref)
        if not bundle_path.exists():
            from huggingface_hub import snapshot_download

            dl_kwargs = {"revision": rev} if rev and not all(c in "<>" for c in rev[:1]) and len(rev) == 40 else {}
            bundle_path = Path(snapshot_download(bundle_ref, **dl_kwargs))

        self._mod = _load_modeling_module(bundle_path)
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = int(options.get("max_seq_len", os.environ.get("KESTREL_MAX_SEQ_LEN", max_len)))
        self.token_budget = int(token_budget)
        self.orders = int(orders)

        self.model, self.tok, self.bundle_cfg = self._mod.load_herb_bundle_auto(bundle_path, device=self.device_str)

        calib_ref = calib or os.environ.get("HERB_V2_CALIB") or options.get("calib")
        if calib_ref is None and (bundle_path / "calib.json").is_file():
            calib_ref = str(bundle_path / "calib.json")
        self.cal = json.loads(Path(calib_ref).read_text(encoding="utf-8")) if calib_ref else None

        self.provenance = {
            "kind": "in_process",
            "model": DEFAULT_MODEL_NAME,
            "repo": bundle_ref,
            "revision": rev,
            "max_seq_len": self.max_len,
            "on_overflow": "error",
            "orders": self.orders,
            "token_budget": self.token_budget,
            "calib": self.cal,
            "herb_v2_dual": self.bundle_cfg.get("herb_v2_dual", {}),
            "herb_r_recurrent": self.bundle_cfg.get("herb_r_recurrent", {}),
        }

    def __call__(self, state: Any, questions: Mapping[str, Mapping[str, Any]]):
        try:
            ans, n_toks = self.model.predict(
                self.tok,
                state,
                questions,
                max_len=self.max_len,
                token_budget=self.token_budget,
            )
        except Exception as exc:
            if _is_overflow_or_unsupported(exc, self._mod):
                raise Unsupported(str(exc)) from exc
            raise
        if self.cal:
            self._mod.apply_calibration(ans, self.cal)
        return {"model": DEFAULT_MODEL_NAME, "answers": ans, "usage": {"input_tokens": n_toks}}, None

    def runtime(self) -> dict[str, Any]:
        import torch

        return {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}

    def synchronize(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
