from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_REPO = "msvishnu/ettin-setnet-48m"
DEFAULT_REVISION = "8cf189c75408d053505d74ff4c110f10489f880c"


def _load_runtime_module(m_dir: Path) -> Any:
    rt_path = (m_dir / "model_runtime.py") if (m_dir / "model_runtime.py").exists() else (_THIS_DIR / "model_runtime.py")
    spec = importlib.util.spec_from_file_location("ettin_setnet_runtime", str(rt_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ettin_setnet_runtime"] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    from decision_index.engines.base import Engine as _BaseEngine
    from decision_index.engines.base import Unsupported
    from decision_index.engines.base import validate as validate_response
except ImportError:

    class Unsupported(ValueError):  # type: ignore[no-redef]
        pass

    class _BaseEngine:  # type: ignore[no-redef]
        name = "engine"
        provenance: Dict[str, Any] = {}
        latency = "Device-synchronized in-process request wall time including prompt construction; excludes model loading."

        def __init__(self, **options: Any):
            self.options = options

        def warmup(self) -> None:
            q = {
                "warmup": {
                    "type": "choice",
                    "instructions": "Which color is named?",
                    "criteria": {"red": "red", "blue": "blue"},
                }
            }
            for _ in range(2):
                self("The color is red.", q)

        def runtime(self) -> Dict[str, Any]:
            return {}

        def synchronize(self) -> None:
            pass

    def validate_response(questions: Dict[str, Any], response: Dict[str, Any]) -> None:  # type: ignore[misc]
        ans = response["answers"]
        for qk, q in questions.items():
            a = ans[qk]
            if q["type"] == "choice":
                probs = a["probabilities"]
                assert set(probs.keys()) == set(q["criteria"].keys())
                assert abs(sum(probs.values()) - 1.0) < 1e-4
                assert a["choice"] in probs
            elif q["type"] == "noul":
                assert 0.0 <= float(a["noul"]) <= 1.0


def _to_text(x: Any) -> str:
    if x is None or x == "":
        return ""
    if isinstance(x, str):
        return x
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


class DecisionEngine(_BaseEngine):
    name = "ettin-setnet-48m"

    def __init__(
        self,
        model: Optional[str] = None,
        model_dir: Optional[str] = None,
        revision: Optional[str] = None,
        device: Optional[str] = None,
        max_context_tokens: int = 7999,
        max_opt_tokens: int = 256,
        max_options: int = 256,
        strict_no_truncate: bool = True,
        micro_batch_decisions: int = 16,
        pair_token_budget: int = 44000,
        **extra: Any,
    ):
        super().__init__(
            model=model,
            model_dir=model_dir,
            revision=revision,
            device=device,
            max_context_tokens=max_context_tokens,
            max_opt_tokens=max_opt_tokens,
            max_options=max_options,
            strict_no_truncate=strict_no_truncate,
            **extra,
        )
        effective_revision = (
            revision
            if revision is not None
            else (DEFAULT_REVISION if (model is None or model == DEFAULT_MODEL_REPO) else None)
        )
        if model_dir:
            m_dir = Path(model_dir)
        elif model and Path(model).is_dir():
            m_dir = Path(model)
        elif model:
            from huggingface_hub import snapshot_download

            m_dir = Path(snapshot_download(repo_id=model, revision=effective_revision))
        elif (_THIS_DIR / "model.safetensors").exists():
            m_dir = _THIS_DIR
        else:
            from huggingface_hub import snapshot_download

            m_dir = Path(snapshot_download(repo_id=DEFAULT_MODEL_REPO, revision=effective_revision))

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        else:
            self.device = torch.device(device)

        self._rt = _load_runtime_module(m_dir)
        cfg_raw = json.loads((m_dir / "config.json").read_text(encoding="utf-8"))
        cfg_fields = {k: v for k, v in cfg_raw.items() if hasattr(self._rt.ModelConfig, k)}
        self.cfg = self._rt.ModelConfig(**cfg_fields)
        self.cfg.micro_batch_decisions = int(micro_batch_decisions)
        self.cfg.max_pair_tokens_per_batch = int(pair_token_budget)

        self._tok = Tokenizer.from_file(str(m_dir / "tokenizer.json"))
        self.net = self._rt.DecisionNet(self.cfg)
        sd = load_file(str(m_dir / "model.safetensors"))
        self.net.load_state_dict(sd, strict=True)
        self.net.to(self.device).eval()

        self.max_context_tokens = int(max_context_tokens)
        self.max_opt_tokens = int(max_opt_tokens)
        self.max_options = int(max_options)
        self.strict_no_truncate = bool(strict_no_truncate)
        self.temps = self.net.log_temps.detach().cpu().exp().tolist()
        self.noul_bias = float(self.net.noul_true_bias.detach().cpu().item())

        tot_p = sum(p.numel() for p in self.net.parameters())
        self.provenance = {
            "model_repo": model or DEFAULT_MODEL_REPO,
            "revision": effective_revision,
            "served_params": tot_p,
            "context_limit_tokens": self.max_context_tokens,
            "max_options": self.max_options,
            "strict_no_truncate": self.strict_no_truncate,
        }

    def _encode(self, text: str) -> List[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def runtime(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"torch": torch.__version__, "device": str(self.device)}
        if self.device.type == "cuda":
            info.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(self.device))
        return info

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    def _prepare(
        self, state: Any, questions: Dict[str, Any]
    ) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, List[str], int, bool]], int]:
        if not questions:
            return [], [], 0
        state_ids = self._encode(f"\nState: {_to_text(state)}")
        decs: List[Dict[str, Any]] = []
        metas: List[Tuple[str, str, List[str], int, bool]] = []
        tok_sum = len(state_ids)

        for qk, q in questions.items():
            qt = str(q.get("type", "")).lower()
            if qt not in {"choice", "noul"}:
                raise Unsupported(f"Unsupported question type: {qt!r}")
            instr_ids = self._encode(f"Instruction: {_to_text(q.get('instructions', ''))}")
            tok_sum += len(instr_ids)

            if qt == "choice":
                crit = q.get("criteria")
                if not isinstance(crit, dict) or len(crit) < 2:
                    raise Unsupported(f"Invalid criteria for choice question {qk!r}")
                if len(crit) > self.max_options:
                    raise Unsupported(f"Option count {len(crit)} exceeds max_options={self.max_options}")
                opt_keys = [str(k) for k in crit.keys()]
                opt_toks = []
                for ok in opt_keys:
                    raw_d = crit[ok]
                    desc = "" if raw_d is None else _to_text(raw_d)
                    otxt = f"Answer ({ok}): {desc}" if (desc and desc != ok) else f"Answer: {ok}"
                    oids = self._encode(otxt)
                    tok_sum += len(oids)
                    if not self.strict_no_truncate and len(oids) > (self.max_opt_tokens - 2):
                        oids = oids[: self.max_opt_tokens - 2]
                    opt_toks.append([self.cfg.cls_token_id] + oids + [self.cfg.sep_token_id])
                yes_idx, use_bias, tp_id = -1, False, 0
            else:
                crit = q.get("criteria")
                if isinstance(crit, dict) and len(crit) == 2:
                    opt_keys = [str(k) for k in crit.keys()]
                    yes_idx = next((i for i, kk in enumerate(opt_keys) if kk.lower() in {"true", "yes", "1"}), 1)
                    opt_toks = []
                    authored_lens = []
                    for ok in opt_keys:
                        desc = "" if crit[ok] is None else _to_text(crit[ok])
                        authored_lens.append(len(desc))
                        otxt = f"Answer ({ok}): {desc}" if (desc and desc != ok) else f"Answer: {ok}"
                        oids = self._encode(otxt)
                        if not self.strict_no_truncate and len(oids) > (self.max_opt_tokens - 2):
                            oids = oids[: self.max_opt_tokens - 2]
                        opt_toks.append([self.cfg.cls_token_id] + oids + [self.cfg.sep_token_id])
                    use_bias = min(authored_lens) < 25
                else:
                    opt_keys = ["false", "true"]
                    yes_idx, use_bias = 1, True
                    opt_toks = [
                        [self.cfg.cls_token_id] + self._encode("Answer: false") + [self.cfg.sep_token_id],
                        [self.cfg.cls_token_id] + self._encode("Answer: true") + [self.cfg.sep_token_id],
                    ]
                tp_id = 1

            max_o = max(len(x) for x in opt_toks)
            pref_ids = [self.cfg.cls_token_id] + instr_ids + state_ids + [self.cfg.sep_token_id]
            eff_total = max_o + len(pref_ids) - 1
            if self.strict_no_truncate and eff_total > self.max_context_tokens:
                raise Unsupported(f"Prompt length {eff_total} exceeds max_context_tokens={self.max_context_tokens}")

            K = len(opt_toks)
            decs.append({"task_type": tp_id, "pref_ids": pref_ids, "opt_toks": opt_toks, "vals": [float(i) for i in range(K)]})
            metas.append((str(qk), qt, opt_keys, yes_idx, use_bias))
        return decs, metas, tok_sum

    @torch.no_grad()
    def __call__(self, state: Any, questions: Dict[str, Any]) -> Tuple[Dict[str, Any], None]:
        decs, metas, tok_sum = self._prepare(state, questions)
        energies = self._rt.predict_energies(self.net, decs, self.cfg, self.device)
        answers: Dict[str, Any] = {}
        for e_vec, (qk, qt, ok_list, yi, use_b) in zip(energies, metas):
            tp = 0 if qt == "choice" else 1
            logits = (-e_vec.double()) / max(0.05, float(self.temps[tp]))
            if qt == "noul" and yi >= 0 and use_b:
                logits[yi] = logits[yi] + self.noul_bias
            probs = torch.softmax(logits, dim=-1).tolist()
            ps = sum(probs)
            probs = [max(0.0, min(1.0, p / ps)) for p in probs]
            if qt == "choice":
                answers[qk] = {"type": "choice", "choice": ok_list[int(np.argmax(probs))], "probabilities": dict(zip(ok_list, probs))}
            else:
                answers[qk] = {"type": "noul", "noul": float(probs[yi if 0 <= yi < len(probs) else -1])}
        resp = {"model": self.name, "answers": answers, "usage": {"input_tokens": tok_sum}}
        validate_response(questions, resp)
        return resp, None


if __name__ == "__main__":
    eng = DecisionEngine()
    eng.warmup()
    st = "Receiving Party shall keep Confidential Information secret for 5 years, except information in the public domain."
    qs = {
        "q_choice": {
            "type": "choice",
            "instructions": "How long does the confidentiality obligation last?",
            "criteria": {"1y": "1 year", "5y": "5 years", "forever": "Indefinitely"},
        },
        "q_noul": {
            "type": "noul",
            "instructions": "Is publicly available information exempt from confidentiality?",
        },
    }
    out, _ = eng(st, qs)
    print(json.dumps({"provenance": eng.provenance, "sample_output": out, "status": "OK"}, indent=2))
