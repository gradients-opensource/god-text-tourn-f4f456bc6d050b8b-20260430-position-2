import ast
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests


ALLOWED_ACTIONS = {"use_default", "suggest_lr", "finish"}
DEFAULT_ALLOWED_TASKS = {"InstructTextTask", "DpoTask", "GrpoTask", "ChatTask"}
ALLOWED_SCHEDULER_TYPES = {
    "cosine_with_min_lr",
    "cosine",
    "linear",
    "constant_with_warmup",
    "cosine_with_restarts",
}


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        if isinstance(value, str):
            match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", value)
            if match:
                try:
                    return float(match.group(0))
                except ValueError:
                    return default
        return default


def _parse_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _truncate(text: str, max_chars: int = 1000) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _sanitize_reason(value: Any, max_chars: int = 220) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s+", " ", text)
    if not text:
        return "LLM decision"
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _parse_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError):
            pass
    return {}


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    if not text:
        return None

    def _extract_scalar(pattern: str, candidate: str, cast=None):
        match = re.search(pattern, candidate, re.IGNORECASE | re.DOTALL)
        if not match:
            return None
        value = match.group(1).strip()
        if cast is None:
            return value
        try:
            return cast(value)
        except (TypeError, ValueError):
            return None

    def _salvage_partial_json(candidate: str) -> Optional[Dict[str, Any]]:
        if "action" not in candidate:
            return None

        action = _extract_scalar(r'"action"\s*:\s*"([^"]+)', candidate)
        if not action:
            return None

        salvaged: Dict[str, Any] = {"action": action}
        int_like_keys = {
            "next_checking_step",
            "next_warmup_steps",
            "next_total_runs",
            "next_scheduler_num_cycles",
            "next_max_steps",
            "next_periodic_save_steps",
            "next_save_before_remaining_time",
        }
        next_lr = _extract_scalar(r'"next_lr"\s*:\s*([-+0-9.eE]+)', candidate, float)
        next_lr_scheduler_type = _extract_scalar(r'"next_lr_scheduler_type"\s*:\s*"([^"]+)', candidate)
        next_min_lr_rate = _extract_scalar(r'"next_min_lr_rate"\s*:\s*([-+0-9.eE]+)', candidate, float)
        next_scheduler_num_cycles = _extract_scalar(
            r'"next_scheduler_num_cycles"\s*:\s*([-+]?\d+)', candidate, int
        )
        next_scheduler_power = _extract_scalar(
            r'"next_scheduler_power"\s*:\s*([-+0-9.eE]+)', candidate, float
        )
        next_weight_decay = _extract_scalar(
            r'"next_weight_decay"\s*:\s*([-+0-9.eE]+)',
            candidate,
            float,
        )
        next_max_grad_norm = _extract_scalar(
            r'"next_max_grad_norm"\s*:\s*([-+0-9.eE]+)',
            candidate,
            float,
        )
        next_gradient_accumulation_steps = _extract_scalar(
            r'"next_gradient_accumulation_steps"\s*:\s*([-+]?\d+)', candidate, int
        )
        next_checking_step = _extract_scalar(r'"next_checking_step"\s*:\s*([-+]?\d+)', candidate, int)
        next_warmup_steps = _extract_scalar(r'"next_warmup_steps"\s*:\s*([-+]?\d+)', candidate, int)
        next_total_runs = _extract_scalar(r'"next_total_runs"\s*:\s*([-+]?\d+)', candidate, int)
        next_max_steps = _extract_scalar(r'"next_max_steps"\s*:\s*([-+]?\d+)', candidate, int)
        next_periodic_save_steps = _extract_scalar(r'"next_periodic_save_steps"\s*:\s*([-+]?\d+)', candidate, int)
        next_save_before_remaining_time = _extract_scalar(
            r'"next_save_before_remaining_time"\s*:\s*([-+]?\d+)',
            candidate,
            int,
        )
        next_early_stop_threshold = _extract_scalar(
            r'"next_early_stop_threshold"\s*:\s*([-+0-9.eE]+)',
            candidate,
            float,
        )
        confidence = _extract_scalar(r'"confidence"\s*:\s*([-+0-9.eE]+)', candidate, float)
        reason = _extract_scalar(r'"reason"\s*:\s*"([^"]*)', candidate)

        if next_lr is not None:
            salvaged["next_lr"] = next_lr
        if next_lr_scheduler_type is not None:
            salvaged["next_lr_scheduler_type"] = next_lr_scheduler_type
        if next_min_lr_rate is not None:
            salvaged["next_min_lr_rate"] = next_min_lr_rate
        if next_scheduler_num_cycles is not None:
            salvaged["next_scheduler_num_cycles"] = next_scheduler_num_cycles
        if next_scheduler_power is not None:
            salvaged["next_scheduler_power"] = next_scheduler_power
        if next_weight_decay is not None:
            salvaged["next_weight_decay"] = next_weight_decay
        if next_max_grad_norm is not None:
            salvaged["next_max_grad_norm"] = next_max_grad_norm
        if next_gradient_accumulation_steps is not None:
            salvaged["next_gradient_accumulation_steps"] = next_gradient_accumulation_steps
        if next_checking_step is not None:
            salvaged["next_checking_step"] = next_checking_step
        if next_warmup_steps is not None:
            salvaged["next_warmup_steps"] = next_warmup_steps
        if next_total_runs is not None:
            salvaged["next_total_runs"] = next_total_runs
        if next_max_steps is not None:
            salvaged["next_max_steps"] = next_max_steps
        if next_periodic_save_steps is not None:
            salvaged["next_periodic_save_steps"] = next_periodic_save_steps
        if next_save_before_remaining_time is not None:
            salvaged["next_save_before_remaining_time"] = next_save_before_remaining_time
        if next_early_stop_threshold is not None:
            salvaged["next_early_stop_threshold"] = next_early_stop_threshold
        if confidence is not None:
            salvaged["confidence"] = confidence
        if reason is not None:
            salvaged["reason"] = reason.strip()

        # Future-proof fallback:
        # capture any next_* field that appears in truncated JSON so adding
        # new decision keys does not require updating this parser each time.
        for match in re.finditer(
            r'"(?P<key>next_[a-zA-Z0-9_]+)"\s*:\s*(?P<value>[-+0-9.eE]+)',
            candidate,
            re.IGNORECASE,
        ):
            key = match.group("key")
            if key in salvaged:
                continue
            raw_value = match.group("value")
            try:
                parsed_num = float(raw_value)
            except ValueError:
                continue
            if key in int_like_keys:
                salvaged[key] = int(parsed_num)
            else:
                salvaged[key] = parsed_num

        for match in re.finditer(
            r'"(?P<key>next_[a-zA-Z0-9_]+)"\s*:\s*"(?P<value>[^"]*)',
            candidate,
            re.IGNORECASE,
        ):
            key = match.group("key")
            if key in salvaged:
                continue
            salvaged[key] = match.group("value").strip()

        return salvaged

    def _strip_code_fence(candidate: str) -> str:
        candidate = candidate.strip()
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
            candidate = re.sub(r"\s*```$", "", candidate)
        return candidate.strip()

    def _normalize_candidate(candidate: str) -> str:
        candidate = _strip_code_fence(candidate)
        candidate = candidate.replace("\u201c", '"').replace("\u201d", '"')
        candidate = candidate.replace("\u2018", "'").replace("\u2019", "'")
        candidate = re.sub(r",(\s*[}\]])", r"\1", candidate)
        return candidate.strip()

    def _parse_candidate(candidate: str) -> Optional[Dict[str, Any]]:
        candidate = _normalize_candidate(candidate)
        if not candidate:
            return None
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        try:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError):
            pass

        return None

    parsed = _parse_candidate(text)
    if parsed is not None:
        return parsed

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        parsed = _parse_candidate(match.group(0))
        if parsed is not None:
            return parsed

    return _salvage_partial_json(text)


def _extract_message_content(payload: Dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""

    message = choices[0].get("message") or {}
    content = message.get("content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        fragments = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                fragments.append(item.get("text", ""))
        return "".join(fragments)

    return str(content)


@dataclass
class DecisionResult:
    action: str = "use_default"
    next_lr: Optional[float] = None
    next_lr_scheduler_type: Optional[str] = None
    next_min_lr_rate: Optional[float] = None
    next_scheduler_num_cycles: Optional[int] = None
    next_scheduler_power: Optional[float] = None
    next_weight_decay: Optional[float] = None
    next_max_grad_norm: Optional[float] = None
    next_gradient_accumulation_steps: Optional[int] = None
    next_checking_step: Optional[int] = None
    next_warmup_steps: Optional[int] = None
    next_total_runs: Optional[int] = None
    next_max_steps: Optional[int] = None
    next_periodic_save_steps: Optional[int] = None
    next_save_before_remaining_time: Optional[int] = None
    next_early_stop_threshold: Optional[float] = None
    confidence: Optional[float] = None
    reason: str = ""
    source: str = "disabled"
    raw_action: Optional[str] = None
    raw_next_lr: Optional[float] = None
    raw_next_lr_scheduler_type: Optional[str] = None
    raw_next_min_lr_rate: Optional[float] = None
    raw_next_scheduler_num_cycles: Optional[int] = None
    raw_next_scheduler_power: Optional[float] = None
    raw_next_weight_decay: Optional[float] = None
    raw_next_max_grad_norm: Optional[float] = None
    raw_next_gradient_accumulation_steps: Optional[int] = None
    raw_next_checking_step: Optional[int] = None
    raw_next_warmup_steps: Optional[int] = None
    raw_next_total_runs: Optional[int] = None
    raw_next_max_steps: Optional[int] = None
    raw_next_periodic_save_steps: Optional[int] = None
    raw_next_save_before_remaining_time: Optional[int] = None
    raw_next_early_stop_threshold: Optional[float] = None
    raw_response: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "next_lr": self.next_lr,
            "next_lr_scheduler_type": self.next_lr_scheduler_type,
            "next_min_lr_rate": self.next_min_lr_rate,
            "next_scheduler_num_cycles": self.next_scheduler_num_cycles,
            "next_scheduler_power": self.next_scheduler_power,
            "next_weight_decay": self.next_weight_decay,
            "next_max_grad_norm": self.next_max_grad_norm,
            "next_gradient_accumulation_steps": self.next_gradient_accumulation_steps,
            "next_checking_step": self.next_checking_step,
            "next_warmup_steps": self.next_warmup_steps,
            "next_total_runs": self.next_total_runs,
            "next_max_steps": self.next_max_steps,
            "next_periodic_save_steps": self.next_periodic_save_steps,
            "next_save_before_remaining_time": self.next_save_before_remaining_time,
            "next_early_stop_threshold": self.next_early_stop_threshold,
            "confidence": self.confidence,
            "reason": self.reason,
            "source": self.source,
            "raw_action": self.raw_action,
            "raw_next_lr": self.raw_next_lr,
            "raw_next_lr_scheduler_type": self.raw_next_lr_scheduler_type,
            "raw_next_min_lr_rate": self.raw_next_min_lr_rate,
            "raw_next_scheduler_num_cycles": self.raw_next_scheduler_num_cycles,
            "raw_next_scheduler_power": self.raw_next_scheduler_power,
            "raw_next_weight_decay": self.raw_next_weight_decay,
            "raw_next_max_grad_norm": self.raw_next_max_grad_norm,
            "raw_next_gradient_accumulation_steps": self.raw_next_gradient_accumulation_steps,
            "raw_next_checking_step": self.raw_next_checking_step,
            "raw_next_warmup_steps": self.raw_next_warmup_steps,
            "raw_next_total_runs": self.raw_next_total_runs,
            "raw_next_max_steps": self.raw_next_max_steps,
            "raw_next_periodic_save_steps": self.raw_next_periodic_save_steps,
            "raw_next_save_before_remaining_time": self.raw_next_save_before_remaining_time,
            "raw_next_early_stop_threshold": self.raw_next_early_stop_threshold,
            "raw_response": self.raw_response,
            "error": self.error,
        }


class TrainingDecisionEngine:
    def __init__(
        self,
        enabled: bool,
        mode: str,
        endpoint: str = "",
        model: str = "",
        api_key: str = "",
        timeout_seconds: int = 15,
        min_confidence: float = 0.35,
        min_runs_for_finish: int = 2,
        min_lr_multiplier: float = 0.45,
        max_lr_multiplier: float = 1.55,
        max_response_tokens: int = 220,
        max_context_runs: int = 4,
        task_types: Optional[set[str]] = None,
        disabled_reason: str = "",
        decider_mode: str = "legacy",
    ):
        self.enabled = enabled
        self.mode = mode
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.min_confidence = min_confidence
        self.min_runs_for_finish = min_runs_for_finish
        self.min_lr_multiplier = min_lr_multiplier
        self.max_lr_multiplier = max_lr_multiplier
        self.max_response_tokens = max(64, max_response_tokens)
        self.max_context_runs = max(1, max_context_runs)
        self.task_types = task_types or set(DEFAULT_ALLOWED_TASKS)
        self.disabled_reason = disabled_reason
        # Phase 3 (lean): "lean" = LR-only lean decider (default, new path),
        # "legacy" = full 15-field decider with guardrails (rollback-only).
        # Backward compat: legacy "llambo" value normalizes to "lean".
        _normalized_dm = "lean" if decider_mode == "llambo" else decider_mode
        self.decider_mode = (
            _normalized_dm if _normalized_dm in {"legacy", "lean"} else "lean"
        )

    @classmethod
    def from_env(cls, task_type: str) -> "TrainingDecisionEngine":
        enabled = _parse_bool(os.getenv("TRAINING_LLM_DECIDER_ENABLED"), False)
        mode = os.getenv("TRAINING_LLM_DECIDER_MODE", "live").strip().lower() or "live"
        # Read decider_mode unconditionally — required for the disabled-engine
        # path (Strategy A + GP standalone) so orchestrator routes to
        # suggest_next_lr instead of decide_next_action.
        decider_mode = (os.getenv("TRAINING_DECIDER_MODE") or "lean").strip().lower() or "lean"
        allowed_tasks_raw = os.getenv("TRAINING_LLM_DECIDER_TASK_TYPES", "")
        allowed_tasks = {
            item.strip() for item in allowed_tasks_raw.split(",") if item.strip()
        } or set(DEFAULT_ALLOWED_TASKS)

        if task_type not in allowed_tasks:
            return cls(
                enabled=False,
                mode=mode,
                task_types=allowed_tasks,
                disabled_reason=f"task_type {task_type} not enabled for LLM decisions",
                decider_mode=decider_mode,
            )

        if not enabled:
            return cls(
                enabled=False,
                mode=mode,
                task_types=allowed_tasks,
                disabled_reason="TRAINING_LLM_DECIDER_ENABLED is false",
                decider_mode=decider_mode,
            )

        base_url = (os.getenv("TRAINING_LLM_DECIDER_BASE_URL") or "").strip()
        model = (os.getenv("TRAINING_LLM_DECIDER_MODEL") or "").strip()

        if not base_url or not model:
            return cls(
                enabled=False,
                mode=mode,
                task_types=allowed_tasks,
                disabled_reason="missing TRAINING_LLM_DECIDER_BASE_URL or TRAINING_LLM_DECIDER_MODEL",
                decider_mode=decider_mode,
            )

        endpoint = cls._normalize_endpoint(base_url)
        # Default to "lean" (LR-only) mode. Set TRAINING_DECIDER_MODE=legacy
        # as rollback escape hatch if the new path misbehaves in production.
        return cls(
            enabled=True,
            mode=mode if mode in {"live", "shadow"} else "live",
            endpoint=endpoint,
            model=model,
            api_key=(os.getenv("TRAINING_LLM_DECIDER_API_KEY") or "").strip(),
            timeout_seconds=_parse_int(os.getenv("TRAINING_LLM_DECIDER_TIMEOUT_SECONDS"), 15),
            min_confidence=_parse_float(os.getenv("TRAINING_LLM_DECIDER_MIN_CONFIDENCE"), 0.35) or 0.35,
            min_runs_for_finish=_parse_int(os.getenv("TRAINING_LLM_DECIDER_MIN_RUNS_FOR_FINISH"), 2),
            min_lr_multiplier=_parse_float(os.getenv("TRAINING_LLM_DECIDER_MIN_LR_MULTIPLIER"), 0.45) or 0.45,
            max_lr_multiplier=_parse_float(os.getenv("TRAINING_LLM_DECIDER_MAX_LR_MULTIPLIER"), 1.55) or 1.55,
            max_response_tokens=_parse_int(os.getenv("TRAINING_LLM_DECIDER_MAX_TOKENS"), 220),
            max_context_runs=_parse_int(os.getenv("TRAINING_LLM_DECIDER_MAX_CONTEXT_RUNS"), 20),
            task_types=allowed_tasks,
            decider_mode=decider_mode,
        )

    @staticmethod
    def _normalize_endpoint(base_url: str) -> str:
        clean = base_url.rstrip("/")
        if clean.endswith("/chat/completions"):
            return clean
        if clean.endswith("/v1"):
            return f"{clean}/chat/completions"
        return f"{clean}/v1/chat/completions"

    def describe(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "decider_mode": self.decider_mode,
            "endpoint": self.endpoint if self.enabled else "",
            "model": self.model if self.enabled else "",
            "timeout_seconds": self.timeout_seconds,
            "min_confidence": self.min_confidence,
            "min_runs_for_finish": self.min_runs_for_finish,
            "min_lr_multiplier": self.min_lr_multiplier,
            "max_lr_multiplier": self.max_lr_multiplier,
            "max_response_tokens": self.max_response_tokens,
            "max_context_runs": self.max_context_runs,
            "task_types": sorted(self.task_types),
            "disabled_reason": self.disabled_reason,
        }

    def status_message(self) -> str:
        if not self.enabled:
            return f"disabled ({self.disabled_reason})"
        return (
            f"enabled mode={self.mode} decider_mode={self.decider_mode} "
            f"model={self.model} endpoint={self.endpoint}"
        )

    def get_allowed_lr_range(
        self,
        *,
        base_lr: Any,
        log_range: float,
    ) -> tuple[float, float] | None:
        parsed_base_lr = _parse_float(base_lr)
        if parsed_base_lr is None or parsed_base_lr <= 0:
            return None

        log_lower = parsed_base_lr * (10 ** (-log_range))
        log_upper = parsed_base_lr * (10 ** log_range)
        allowed_lower = max(log_lower, parsed_base_lr * self.min_lr_multiplier)
        allowed_upper = min(log_upper, parsed_base_lr * self.max_lr_multiplier)

        if (
            not math.isfinite(allowed_lower)
            or not math.isfinite(allowed_upper)
            or allowed_lower <= 0
            or allowed_lower >= allowed_upper
        ):
            return None

        return allowed_lower, allowed_upper

    @staticmethod
    def clamp_learning_rate(value: float, allowed_lower: float, allowed_upper: float) -> float:
        return max(allowed_lower, min(allowed_upper, value))

    @staticmethod
    def clamp_integer(value: int, allowed_lower: int, allowed_upper: int) -> int:
        return max(allowed_lower, min(allowed_upper, value))

    def get_allowed_policy_ranges(
        self,
        *,
        train_request: Dict[str, Any],
        state: Dict[str, Any],
        total_planned_runs: int,
        observations_count: int,
    ) -> Dict[str, Any]:
        advanced_policy_enabled = observations_count >= 2
        current_checking_step = max(10, _parse_int(train_request.get("checking_step"), 25))
        checking_lower = max(10, int(current_checking_step * 0.5))
        checking_upper = max(checking_lower + 1, min(120, int(current_checking_step * 2)))

        current_warmup = _parse_int(train_request.get("warmup_steps"), 0)
        warmup_upper = max(current_warmup, max(0, min(20, current_checking_step // 2)))
        total_runs_lower = observations_count + 1
        total_runs_upper = max(total_runs_lower, total_planned_runs)
        check_details = state.get("check_details", {})
        total_steps_all_epochs = _parse_int(check_details.get("total_steps_all_epochs"), -1)
        if total_steps_all_epochs <= 0:
            total_steps_all_epochs = max(
                current_checking_step,
                _parse_int(train_request.get("max_steps"), current_checking_step),
            )

        current_max_steps = _parse_int(train_request.get("max_steps"), -1)
        if current_max_steps == -1:
            current_max_steps = total_steps_all_epochs
        max_steps_lower = max(current_checking_step, 10)
        max_steps_upper = max(max_steps_lower, total_steps_all_epochs)

        current_periodic_save_steps = _parse_int(train_request.get("periodic_save_steps"), 500)
        periodic_lower = max(10, min(current_checking_step, total_steps_all_epochs))
        periodic_upper = max(periodic_lower, min(max_steps_upper, max(current_periodic_save_steps * 2, current_checking_step)))

        current_save_before_remaining_time = _parse_int(train_request.get("save_before_remaining_time"), 3)
        scheduler_kwargs = _parse_dict(train_request.get("lr_scheduler_kwargs"))
        early_stop_threshold = _parse_float(
            train_request.get(
                "early_stop_threshold",
                check_details.get("early_stop_threshold"),
            ),
            1.15,
        ) or 1.15
        current_min_lr_rate = _parse_float(train_request.get("min_lr_rate"), 0.1) or 0.1
        min_lr_rate_lower = max(0.01, round(current_min_lr_rate * 0.5, 4))
        min_lr_rate_upper = min(0.4, round(current_min_lr_rate * 1.8, 4))
        if min_lr_rate_upper <= min_lr_rate_lower:
            min_lr_rate_upper = min(0.4, round(min_lr_rate_lower + 0.05, 4))
        current_weight_decay = _parse_float(train_request.get("weight_decay"), 0.01)
        if current_weight_decay is None or current_weight_decay < 0:
            current_weight_decay = 0.01
        weight_decay_lower = max(0.0, round(current_weight_decay * 0.6, 6))
        weight_decay_upper = min(0.2, round(max(current_weight_decay * 1.6, current_weight_decay + 0.005), 6))
        if weight_decay_upper <= weight_decay_lower:
            weight_decay_upper = min(0.2, round(weight_decay_lower + 0.005, 6))
        current_max_grad_norm = _parse_float(train_request.get("max_grad_norm"), 1.0)
        if current_max_grad_norm is None or current_max_grad_norm <= 0:
            current_max_grad_norm = 1.0
        max_grad_norm_lower = max(0.1, round(current_max_grad_norm * 0.6, 3))
        max_grad_norm_upper = min(5.0, round(max(current_max_grad_norm * 1.5, current_max_grad_norm + 0.2), 3))
        if max_grad_norm_upper <= max_grad_norm_lower:
            max_grad_norm_upper = min(5.0, round(max_grad_norm_lower + 0.2, 3))
        current_scheduler_num_cycles = _parse_int(
            train_request.get("scheduler_num_cycles", scheduler_kwargs.get("num_cycles")), 1
        )
        current_scheduler_num_cycles = max(1, min(8, current_scheduler_num_cycles))

        ranges: Dict[str, Any] = {
            "checking_step": {"min": checking_lower, "max": checking_upper},
            "warmup_steps": {"min": 0, "max": warmup_upper},
            "total_runs": {"min": total_runs_lower, "max": total_runs_upper},
            "lr_scheduler_type": {"allowed": sorted(ALLOWED_SCHEDULER_TYPES)},
            "min_lr_rate": {"min": min_lr_rate_lower, "max": min_lr_rate_upper},
            "scheduler_num_cycles": {
                "min": max(1, current_scheduler_num_cycles - 1),
                "max": min(8, current_scheduler_num_cycles + 2),
            },
            "weight_decay": {"min": weight_decay_lower, "max": weight_decay_upper},
            "max_grad_norm": {"min": max_grad_norm_lower, "max": max_grad_norm_upper},
            "gradient_accumulation_steps": {"min": 1, "max": 8},
        }
        if advanced_policy_enabled:
            ranges.update(
                {
                    "max_steps": {"min": max_steps_lower, "max": max_steps_upper},
                    "periodic_save_steps": {"min": periodic_lower, "max": periodic_upper},
                    "save_before_remaining_time": {
                        "min": 2,
                        "max": max(4, min(20, max(current_save_before_remaining_time * 2, 12))),
                    },
                    "early_stop_threshold": {
                        "min": max(1.02, round(early_stop_threshold - 0.10, 2)),
                        "max": min(1.35, round(early_stop_threshold + 0.10, 2)),
                    },
                }
            )
        return ranges

    def decide_next_action(
        self,
        *,
        task_type: str,
        model_name: str,
        train_request: Dict[str, Any],
        state: Dict[str, Any],
        observations: list[tuple[float, float]],
        total_planned_runs: int,
        default_next_lr: float,
        log_range: float,
    ) -> DecisionResult:
        if not self.enabled:
            # Strategy A standalone GP path: same logic as suggest_next_lr's
            # disabled branch — try GP-EI when TRAINING_BO_STANDALONE=1.
            if _parse_bool(os.getenv("TRAINING_BO_STANDALONE"), default=False):
                from bo_augmentation import derive_bounds
                _base_lr_for_gp = _parse_float(state.get("base_lr"), default_next_lr)
                gp_lower, gp_upper = derive_bounds(
                    base_lr=_base_lr_for_gp,
                    observations=observations,
                )
                gp_result = self._try_gp_fallback(
                    observations=observations,
                    allowed_lower=gp_lower,
                    allowed_upper=gp_upper,
                    default_next_lr=default_next_lr,
                    llm_failure_reason="LLM disabled, BO standalone",
                )
                if gp_result is not None:
                    gp_result.source = "gp_standalone"
                    return gp_result
            return DecisionResult(
                action="use_default",
                source="disabled",
                reason=self.disabled_reason or "engine disabled",
            )

        base_lr = _parse_float(state.get("base_lr"), default_next_lr)
        if base_lr is None or base_lr <= 0:
            return DecisionResult(
                action="use_default",
                source="fallback",
                reason="missing or invalid base_lr",
            )

        allowed_range = self.get_allowed_lr_range(base_lr=base_lr, log_range=log_range)
        if allowed_range is None:
            return DecisionResult(
                action="use_default",
                source="fallback",
                reason="invalid LR guardrails",
            )
        allowed_lower, allowed_upper = allowed_range
        default_next_lr = self.clamp_learning_rate(default_next_lr, allowed_lower, allowed_upper)

        context = self._build_context(
            task_type=task_type,
            model_name=model_name,
            train_request=train_request,
            state=state,
            observations=observations,
            total_planned_runs=total_planned_runs,
            default_next_lr=default_next_lr,
            allowed_lower=allowed_lower,
            allowed_upper=allowed_upper,
        )
        allowed_policy_ranges = context.get("allowed_policy_ranges", {})

        try:
            response_text = self._query_llm(context)
        except Exception as exc:
            return DecisionResult(
                action="use_default",
                source="error",
                reason="LLM request failed; falling back to Bayesian",
                error=str(exc),
            )

        stripped_response = (response_text or "").rstrip()
        print(f"[LLM Raw] {stripped_response[:500]}", flush=True)
        likely_truncated = bool(stripped_response) and (
            stripped_response.count("{") > stripped_response.count("}")
            or stripped_response.endswith((",", ":", '"', "{"))
            or not stripped_response.endswith("}")
        )
        if likely_truncated:
            print("[LLM Raw] response appears truncated", flush=True)
        parsed = _extract_json_object(response_text)
        if likely_truncated:
            try:
                retry_response_text = self._query_llm(context, compact_retry=True)
                retry_parsed = _extract_json_object(retry_response_text)
                if retry_parsed is not None:
                    response_text = retry_response_text
                    parsed = retry_parsed
            except Exception:
                pass

        if parsed is None:
            return DecisionResult(
                action="use_default",
                source="fallback",
                reason="LLM response was not valid JSON",
                raw_response=_truncate(response_text),
            )

        raw_action = str(parsed.get("action", "use_default")).strip().lower()
        raw_next_lr = _parse_float(parsed.get("next_lr"))
        raw_next_lr_scheduler_type = parsed.get("next_lr_scheduler_type")
        if isinstance(raw_next_lr_scheduler_type, str):
            raw_next_lr_scheduler_type = raw_next_lr_scheduler_type.strip().lower()
            if not raw_next_lr_scheduler_type:
                raw_next_lr_scheduler_type = None
        else:
            raw_next_lr_scheduler_type = None
        raw_next_min_lr_rate = _parse_float(parsed.get("next_min_lr_rate"))
        raw_next_scheduler_num_cycles = _parse_int(parsed.get("next_scheduler_num_cycles"), -1)
        if raw_next_scheduler_num_cycles < 0:
            raw_next_scheduler_num_cycles = None
        raw_next_scheduler_power = _parse_float(parsed.get("next_scheduler_power"))
        raw_next_weight_decay = _parse_float(parsed.get("next_weight_decay"))
        raw_next_max_grad_norm = _parse_float(parsed.get("next_max_grad_norm"))
        raw_next_gradient_accumulation_steps = _parse_int(parsed.get("next_gradient_accumulation_steps"), -1)
        if raw_next_gradient_accumulation_steps < 0:
            raw_next_gradient_accumulation_steps = None
        raw_next_checking_step = _parse_int(parsed.get("next_checking_step"), -1)
        if raw_next_checking_step < 0:
            raw_next_checking_step = None
        raw_next_warmup_steps = _parse_int(parsed.get("next_warmup_steps"), -1)
        if raw_next_warmup_steps < 0:
            raw_next_warmup_steps = None
        raw_next_total_runs = _parse_int(parsed.get("next_total_runs"), -1)
        if raw_next_total_runs < 0:
            raw_next_total_runs = None
        raw_next_max_steps = _parse_int(parsed.get("next_max_steps"), -1)
        if raw_next_max_steps < 0:
            raw_next_max_steps = None
        raw_next_periodic_save_steps = _parse_int(parsed.get("next_periodic_save_steps"), -1)
        if raw_next_periodic_save_steps < 0:
            raw_next_periodic_save_steps = None
        raw_next_save_before_remaining_time = _parse_int(parsed.get("next_save_before_remaining_time"), -1)
        if raw_next_save_before_remaining_time < 0:
            raw_next_save_before_remaining_time = None
        raw_next_early_stop_threshold = _parse_float(parsed.get("next_early_stop_threshold"))
        confidence = _parse_float(parsed.get("confidence"))
        reason = _sanitize_reason(parsed.get("reason", ""))

        if raw_action not in ALLOWED_ACTIONS:
            return DecisionResult(
                action="use_default",
                source="fallback",
                reason=f"unsupported LLM action: {raw_action}",
                raw_action=raw_action,
                raw_next_lr=raw_next_lr,
                raw_next_lr_scheduler_type=raw_next_lr_scheduler_type,
                raw_next_min_lr_rate=raw_next_min_lr_rate,
                raw_next_scheduler_num_cycles=raw_next_scheduler_num_cycles,
                raw_next_scheduler_power=raw_next_scheduler_power,
                raw_next_weight_decay=raw_next_weight_decay,
                raw_next_max_grad_norm=raw_next_max_grad_norm,
                raw_next_gradient_accumulation_steps=raw_next_gradient_accumulation_steps,
                raw_next_checking_step=raw_next_checking_step,
                raw_next_warmup_steps=raw_next_warmup_steps,
                raw_next_total_runs=raw_next_total_runs,
                raw_response=_truncate(response_text),
            )

        if raw_action != "use_default" and confidence is not None and confidence < self.min_confidence:
            return DecisionResult(
                action="use_default",
                source="fallback",
                reason=f"LLM confidence {confidence:.2f} below threshold {self.min_confidence:.2f}",
                confidence=confidence,
                raw_action=raw_action,
                raw_next_lr=raw_next_lr,
                raw_next_lr_scheduler_type=raw_next_lr_scheduler_type,
                raw_next_min_lr_rate=raw_next_min_lr_rate,
                raw_next_scheduler_num_cycles=raw_next_scheduler_num_cycles,
                raw_next_scheduler_power=raw_next_scheduler_power,
                raw_next_weight_decay=raw_next_weight_decay,
                raw_next_max_grad_norm=raw_next_max_grad_norm,
                raw_next_gradient_accumulation_steps=raw_next_gradient_accumulation_steps,
                raw_next_checking_step=raw_next_checking_step,
                raw_next_warmup_steps=raw_next_warmup_steps,
                raw_next_total_runs=raw_next_total_runs,
                raw_response=_truncate(response_text),
            )

        if raw_action == "finish" and len(observations) < self.min_runs_for_finish:
            return DecisionResult(
                action="use_default",
                source="fallback",
                reason=f"finish requested before minimum observations ({len(observations)} < {self.min_runs_for_finish})",
                confidence=confidence,
                raw_action=raw_action,
                raw_next_lr=raw_next_lr,
                raw_next_lr_scheduler_type=raw_next_lr_scheduler_type,
                raw_next_min_lr_rate=raw_next_min_lr_rate,
                raw_next_scheduler_num_cycles=raw_next_scheduler_num_cycles,
                raw_next_scheduler_power=raw_next_scheduler_power,
                raw_next_weight_decay=raw_next_weight_decay,
                raw_next_max_grad_norm=raw_next_max_grad_norm,
                raw_next_gradient_accumulation_steps=raw_next_gradient_accumulation_steps,
                raw_next_checking_step=raw_next_checking_step,
                raw_next_warmup_steps=raw_next_warmup_steps,
                raw_next_total_runs=raw_next_total_runs,
                raw_response=_truncate(response_text),
            )

        if raw_action == "suggest_lr":
            if raw_next_lr is None or not math.isfinite(raw_next_lr) or raw_next_lr <= 0:
                return DecisionResult(
                    action="use_default",
                    source="fallback",
                    reason="LLM suggested invalid next_lr",
                    confidence=confidence,
                    raw_action=raw_action,
                    raw_next_lr=raw_next_lr,
                    raw_next_lr_scheduler_type=raw_next_lr_scheduler_type,
                    raw_next_min_lr_rate=raw_next_min_lr_rate,
                    raw_next_scheduler_num_cycles=raw_next_scheduler_num_cycles,
                    raw_next_scheduler_power=raw_next_scheduler_power,
                    raw_next_weight_decay=raw_next_weight_decay,
                    raw_next_max_grad_norm=raw_next_max_grad_norm,
                    raw_next_checking_step=raw_next_checking_step,
                    raw_next_warmup_steps=raw_next_warmup_steps,
                    raw_next_total_runs=raw_next_total_runs,
                    raw_response=_truncate(response_text),
                )
            if raw_next_lr < allowed_lower or raw_next_lr > allowed_upper:
                return DecisionResult(
                    action="use_default",
                    source="fallback",
                    reason=f"LLM next_lr {raw_next_lr:.4e} outside allowed range [{allowed_lower:.4e}, {allowed_upper:.4e}]",
                    confidence=confidence,
                    raw_action=raw_action,
                    raw_next_lr=raw_next_lr,
                    raw_next_lr_scheduler_type=raw_next_lr_scheduler_type,
                    raw_next_min_lr_rate=raw_next_min_lr_rate,
                    raw_next_scheduler_num_cycles=raw_next_scheduler_num_cycles,
                    raw_next_scheduler_power=raw_next_scheduler_power,
                    raw_next_weight_decay=raw_next_weight_decay,
                    raw_next_max_grad_norm=raw_next_max_grad_norm,
                    raw_next_checking_step=raw_next_checking_step,
                    raw_next_warmup_steps=raw_next_warmup_steps,
                    raw_next_total_runs=raw_next_total_runs,
                    raw_response=_truncate(response_text),
                )

        next_lr_scheduler_type = raw_next_lr_scheduler_type
        next_min_lr_rate = raw_next_min_lr_rate
        next_scheduler_num_cycles = raw_next_scheduler_num_cycles
        next_scheduler_power = raw_next_scheduler_power
        next_weight_decay = raw_next_weight_decay
        next_max_grad_norm = raw_next_max_grad_norm
        next_gradient_accumulation_steps = raw_next_gradient_accumulation_steps
        next_checking_step = raw_next_checking_step
        next_warmup_steps = raw_next_warmup_steps
        next_total_runs = raw_next_total_runs
        next_max_steps = raw_next_max_steps
        next_periodic_save_steps = raw_next_periodic_save_steps
        next_save_before_remaining_time = raw_next_save_before_remaining_time
        next_early_stop_threshold = raw_next_early_stop_threshold
        clamp_notes = []

        if next_lr_scheduler_type is not None:
            scheduler_bounds = allowed_policy_ranges.get("lr_scheduler_type")
            allowed_values = (
                scheduler_bounds.get("allowed")
                if isinstance(scheduler_bounds, dict)
                else None
            )
            if not allowed_values:
                next_lr_scheduler_type = None
            else:
                allowed_normalized = {str(item).strip().lower() for item in allowed_values}
                if next_lr_scheduler_type not in allowed_normalized:
                    clamp_notes.append(
                        f"next_lr_scheduler_type {next_lr_scheduler_type} -> ignored"
                    )
                    next_lr_scheduler_type = None

        current_scheduler = str(
            train_request.get("lr_scheduler_type", "cosine_with_min_lr")
        ).strip().lower()
        scheduler_changed = (
            next_lr_scheduler_type is not None
            and next_lr_scheduler_type != current_scheduler
        )
        if next_min_lr_rate is not None:
            if len(observations) < 2 and not scheduler_changed:
                clamp_notes.append(
                    "next_min_lr_rate ignored during early exploration (<2 runs)"
                )
                next_min_lr_rate = None
            elif len(observations) < 2 and scheduler_changed and next_lr_scheduler_type != "cosine_with_min_lr":
                clamp_notes.append(
                    "next_min_lr_rate ignored (scheduler changed away from cosine_with_min_lr)"
                )
                next_min_lr_rate = None
            else:
                bounds = allowed_policy_ranges.get("min_lr_rate")
                if not bounds:
                    next_min_lr_rate = None
                else:
                    if not math.isfinite(next_min_lr_rate) or next_min_lr_rate <= 0:
                        clamp_notes.append(f"next_min_lr_rate {next_min_lr_rate} -> ignored")
                        next_min_lr_rate = None
                    else:
                        original_value = next_min_lr_rate
                        next_min_lr_rate = max(
                            float(bounds["min"]),
                            min(float(bounds["max"]), float(next_min_lr_rate)),
                        )
                        if next_min_lr_rate != original_value:
                            clamp_notes.append(
                                f"next_min_lr_rate {original_value:.4f} -> {next_min_lr_rate:.4f}"
                            )

        if next_scheduler_num_cycles is not None:
            bounds = allowed_policy_ranges.get("scheduler_num_cycles")
            if not bounds:
                next_scheduler_num_cycles = None
            else:
                original_value = next_scheduler_num_cycles
                next_scheduler_num_cycles = self.clamp_integer(
                    next_scheduler_num_cycles, int(bounds["min"]), int(bounds["max"])
                )
                if next_scheduler_num_cycles != original_value:
                    clamp_notes.append(
                        "next_scheduler_num_cycles "
                        f"{original_value} -> {next_scheduler_num_cycles}"
                    )

        if next_scheduler_power is not None:
            bounds = allowed_policy_ranges.get("scheduler_power")
            if not bounds:
                next_scheduler_power = None
            else:
                if not math.isfinite(next_scheduler_power) or next_scheduler_power <= 0:
                    clamp_notes.append(
                        f"next_scheduler_power {next_scheduler_power} -> ignored"
                    )
                    next_scheduler_power = None
                else:
                    original_value = next_scheduler_power
                    next_scheduler_power = max(
                        float(bounds["min"]),
                        min(float(bounds["max"]), float(next_scheduler_power)),
                    )
                    if next_scheduler_power != original_value:
                        clamp_notes.append(
                            f"next_scheduler_power {original_value:.3f} -> {next_scheduler_power:.3f}"
                        )

        effective_scheduler = next_lr_scheduler_type or current_scheduler
        if effective_scheduler != "cosine_with_min_lr" and next_min_lr_rate is not None:
            clamp_notes.append(
                f"next_min_lr_rate ignored for scheduler={effective_scheduler or 'unset'}"
            )
            next_min_lr_rate = None
        if effective_scheduler != "cosine_with_restarts" and next_scheduler_num_cycles is not None:
            clamp_notes.append(
                "next_scheduler_num_cycles ignored for scheduler="
                f"{effective_scheduler or 'unset'}"
            )
            next_scheduler_num_cycles = None

        if next_weight_decay is not None:
            bounds = allowed_policy_ranges.get("weight_decay")
            if not bounds:
                next_weight_decay = None
            else:
                if not math.isfinite(next_weight_decay) or next_weight_decay < 0:
                    clamp_notes.append(f"next_weight_decay {next_weight_decay} -> ignored")
                    next_weight_decay = None
                else:
                    original_value = next_weight_decay
                    next_weight_decay = max(
                        float(bounds["min"]),
                        min(float(bounds["max"]), float(next_weight_decay)),
                    )
                    if next_weight_decay != original_value:
                        clamp_notes.append(
                            f"next_weight_decay {original_value:.6f} -> {next_weight_decay:.6f}"
                        )

        if next_max_grad_norm is not None:
            bounds = allowed_policy_ranges.get("max_grad_norm")
            if not bounds:
                next_max_grad_norm = None
            else:
                if not math.isfinite(next_max_grad_norm) or next_max_grad_norm <= 0:
                    clamp_notes.append(
                        f"next_max_grad_norm {next_max_grad_norm} -> ignored"
                    )
                    next_max_grad_norm = None
                else:
                    original_value = next_max_grad_norm
                    next_max_grad_norm = max(
                        float(bounds["min"]),
                        min(float(bounds["max"]), float(next_max_grad_norm)),
                    )
                    if next_max_grad_norm != original_value:
                        clamp_notes.append(
                            "next_max_grad_norm "
                            f"{original_value:.3f} -> {next_max_grad_norm:.3f}"
                        )

        if next_gradient_accumulation_steps is not None:
            bounds = allowed_policy_ranges.get("gradient_accumulation_steps")
            if not bounds:
                next_gradient_accumulation_steps = None
            else:
                if next_gradient_accumulation_steps < 1:
                    clamp_notes.append(
                        f"next_gradient_accumulation_steps {next_gradient_accumulation_steps} -> ignored"
                    )
                    next_gradient_accumulation_steps = None
                else:
                    original_value = next_gradient_accumulation_steps
                    next_gradient_accumulation_steps = self.clamp_integer(
                        next_gradient_accumulation_steps, int(bounds["min"]), int(bounds["max"])
                    )
                    if next_gradient_accumulation_steps != original_value:
                        clamp_notes.append(
                            f"next_gradient_accumulation_steps {original_value} -> {next_gradient_accumulation_steps}"
                        )

        if next_checking_step is not None:
            bounds = allowed_policy_ranges.get("checking_step")
            if not bounds:
                next_checking_step = None
            else:
                original_value = next_checking_step
                next_checking_step = self.clamp_integer(
                    next_checking_step, int(bounds["min"]), int(bounds["max"])
                )
                if next_checking_step != original_value:
                    clamp_notes.append(
                        f"next_checking_step {original_value} -> {next_checking_step}"
                    )

        if next_warmup_steps is not None:
            bounds = allowed_policy_ranges.get("warmup_steps")
            if not bounds:
                next_warmup_steps = None
            else:
                original_value = next_warmup_steps
                next_warmup_steps = self.clamp_integer(
                    next_warmup_steps, int(bounds["min"]), int(bounds["max"])
                )
                if next_warmup_steps != original_value:
                    clamp_notes.append(
                        f"next_warmup_steps {original_value} -> {next_warmup_steps}"
                    )

        if next_total_runs is not None:
            bounds = allowed_policy_ranges.get("total_runs")
            if not bounds:
                next_total_runs = None
            else:
                original_value = next_total_runs
                next_total_runs = self.clamp_integer(
                    next_total_runs, int(bounds["min"]), int(bounds["max"])
                )
                if next_total_runs != original_value:
                    clamp_notes.append(
                        f"next_total_runs {original_value} -> {next_total_runs}"
                    )

        if next_max_steps is not None:
            bounds = allowed_policy_ranges.get("max_steps")
            if not bounds:
                next_max_steps = None
            else:
                original_value = next_max_steps
                next_max_steps = self.clamp_integer(
                    next_max_steps, int(bounds["min"]), int(bounds["max"])
                )
                if next_max_steps != original_value:
                    clamp_notes.append(
                        f"next_max_steps {original_value} -> {next_max_steps}"
                    )

        if next_periodic_save_steps is not None:
            bounds = allowed_policy_ranges.get("periodic_save_steps")
            if not bounds:
                next_periodic_save_steps = None
            else:
                original_value = next_periodic_save_steps
                next_periodic_save_steps = self.clamp_integer(
                    next_periodic_save_steps, int(bounds["min"]), int(bounds["max"])
                )
                if next_periodic_save_steps != original_value:
                    clamp_notes.append(
                        f"next_periodic_save_steps {original_value} -> {next_periodic_save_steps}"
                    )

        if next_save_before_remaining_time is not None:
            bounds = allowed_policy_ranges.get("save_before_remaining_time")
            if not bounds:
                next_save_before_remaining_time = None
            else:
                original_value = next_save_before_remaining_time
                next_save_before_remaining_time = self.clamp_integer(
                    next_save_before_remaining_time,
                    int(bounds["min"]),
                    int(bounds["max"]),
                )
                if next_save_before_remaining_time != original_value:
                    clamp_notes.append(
                        "next_save_before_remaining_time "
                        f"{original_value} -> {next_save_before_remaining_time}"
                    )

        if next_early_stop_threshold is not None:
            bounds = allowed_policy_ranges.get("early_stop_threshold")
            if not bounds:
                next_early_stop_threshold = None
            else:
                original_value = next_early_stop_threshold
                next_early_stop_threshold = max(
                    float(bounds["min"]),
                    min(float(bounds["max"]), float(next_early_stop_threshold)),
                )
                if next_early_stop_threshold != original_value:
                    clamp_notes.append(
                        "next_early_stop_threshold "
                        f"{original_value:.2f} -> {next_early_stop_threshold:.2f}"
                    )

        result = DecisionResult(
            action=raw_action,
            next_lr=raw_next_lr,
            next_lr_scheduler_type=next_lr_scheduler_type,
            next_min_lr_rate=next_min_lr_rate,
            next_scheduler_num_cycles=next_scheduler_num_cycles,
            next_scheduler_power=next_scheduler_power,
            next_weight_decay=next_weight_decay,
            next_max_grad_norm=next_max_grad_norm,
            next_gradient_accumulation_steps=next_gradient_accumulation_steps,
            next_checking_step=next_checking_step,
            next_warmup_steps=next_warmup_steps,
            next_total_runs=next_total_runs,
            next_max_steps=next_max_steps,
            next_periodic_save_steps=next_periodic_save_steps,
            next_save_before_remaining_time=next_save_before_remaining_time,
            next_early_stop_threshold=next_early_stop_threshold,
            confidence=confidence,
            reason=f"{reason} [clamped: {'; '.join(clamp_notes)}]" if clamp_notes else reason,
            source="llm",
            raw_action=raw_action,
            raw_next_lr=raw_next_lr,
            raw_next_lr_scheduler_type=raw_next_lr_scheduler_type,
            raw_next_min_lr_rate=raw_next_min_lr_rate,
            raw_next_scheduler_num_cycles=raw_next_scheduler_num_cycles,
            raw_next_scheduler_power=raw_next_scheduler_power,
            raw_next_weight_decay=raw_next_weight_decay,
            raw_next_max_grad_norm=raw_next_max_grad_norm,
            raw_next_checking_step=raw_next_checking_step,
            raw_next_warmup_steps=raw_next_warmup_steps,
            raw_next_total_runs=raw_next_total_runs,
            raw_next_max_steps=raw_next_max_steps,
            raw_next_periodic_save_steps=raw_next_periodic_save_steps,
            raw_next_save_before_remaining_time=raw_next_save_before_remaining_time,
            raw_next_early_stop_threshold=raw_next_early_stop_threshold,
            raw_response=_truncate(response_text),
        )

        if self.mode == "shadow" and result.action != "use_default":
            return DecisionResult(
                action="use_default",
                source="llm-shadow",
                reason=f"shadow proposal={result.action}; {reason}",
                confidence=confidence,
                raw_action=raw_action,
                raw_next_lr=raw_next_lr,
                raw_next_lr_scheduler_type=raw_next_lr_scheduler_type,
                raw_next_min_lr_rate=raw_next_min_lr_rate,
                raw_next_scheduler_num_cycles=raw_next_scheduler_num_cycles,
                raw_next_scheduler_power=raw_next_scheduler_power,
                raw_next_weight_decay=raw_next_weight_decay,
                raw_next_max_grad_norm=raw_next_max_grad_norm,
                raw_next_gradient_accumulation_steps=raw_next_gradient_accumulation_steps,
                raw_next_checking_step=raw_next_checking_step,
                raw_next_warmup_steps=raw_next_warmup_steps,
                raw_next_total_runs=raw_next_total_runs,
                raw_next_max_steps=raw_next_max_steps,
                raw_next_periodic_save_steps=raw_next_periodic_save_steps,
                raw_next_save_before_remaining_time=raw_next_save_before_remaining_time,
                raw_next_early_stop_threshold=raw_next_early_stop_threshold,
                raw_response=_truncate(response_text),
            )

        return result

    # ------------------------------------------------------------------ #
    # Phase 3 (lean): LR-only decider
    # Phase 4 (GP Augmentation): tier-2 fallback via bo_augmentation module
    # ------------------------------------------------------------------ #
    @staticmethod
    def _try_gp_fallback(
        *,
        observations: list[tuple[float, float]],
        allowed_lower: float,
        allowed_upper: float,
        default_next_lr: float,
        raw_response: Optional[str] = None,
        llm_failure_reason: str = "LLM failed",
    ) -> Optional["DecisionResult"]:
        """Attempt GP-based Bayesian optimization fallback when LLM fails.

        Returns DecisionResult if GP produces a valid suggestion that differs
        meaningfully from default_next_lr. Returns None if GP unavailable,
        insufficient observations, or suggestion too close to default (let
        caller fall back to tier 3 / use_default).
        """
        try:
            from bo_augmentation import fit_gp_suggest
        except ImportError as exc:
            print(f"[bo] import failed: {exc}", flush=True)
            return None

        gp_lr = fit_gp_suggest(
            observations=observations,
            allowed_lower=allowed_lower,
            allowed_upper=allowed_upper,
        )
        if gp_lr is None:
            return None

        # If GP suggests essentially the same as default, skip (let tier 3 handle)
        if abs(gp_lr - default_next_lr) / max(default_next_lr, 1e-12) < 0.05:
            print(
                f"[bo] GP suggestion {gp_lr:.4e} within 5% of default "
                f"{default_next_lr:.4e} — skipping to tier 3",
                flush=True,
            )
            return None

        return DecisionResult(
            action="suggest_lr",
            next_lr=gp_lr,
            source="gp_bo",
            reason=f"GP EI fallback from {len(observations)} obs ({llm_failure_reason})",
            raw_response=_truncate(raw_response) if raw_response else None,
        )

    def suggest_next_lr(
        self,
        *,
        task_type: str,
        model_name: str,
        train_request: Dict[str, Any],
        state: Dict[str, Any],
        observations: list[tuple[float, float]],
        default_next_lr: float,
        log_range: float,
    ) -> DecisionResult:
        """LR-only decider — UNRESTRICTED TRUST MODE (Phase 3 + aggressive simplification).

        Lean LR-only style with ALL safety/clamp/pacing checks removed.
        Philosophy: 100% trust the LLM within correctness bounds only.

        Stripped vs previous version:
        - No allowed_lr_range computation (no 0.45x-1.55x trust region)
        - No LR clamping to allowed range
        - No 5% diff threshold (no downgrade to use_default)
        - No finish min_runs validation (LLM decides freely)
        - No mention of "allowed range" or "default_next_lr" in prompt
        - Minimal prompt: task + observations + "pick LR or finish"

        Retained (Python correctness, NOT safety):
        - Reject NaN / inf / zero / negative LR (would crash training)
        - GP fallback on LLM failure with bounds derived from base_lr
          (see bo_augmentation.derive_bounds — keeps GP from oscillating
          across 6+ orders of magnitude with few observations)
        """
        # GP search bounds anchored on base_lr (Tier 1) when available, else
        # on observation range. Falls back to wide [1e-7, 1e-1] only if both
        # missing. Logic lives in bo_augmentation.derive_bounds.
        from bo_augmentation import derive_bounds
        _base_lr_for_gp = _parse_float(state.get("base_lr"), default_next_lr)
        _GP_ABS_LOWER, _GP_ABS_UPPER = derive_bounds(
            base_lr=_base_lr_for_gp,
            observations=observations,
        )

        if not self.enabled:
            # Strategy A standalone GP path: when LLM disabled but BO standalone
            # is enabled, attempt GP-EI directly (skip LLM call). Only fires
            # when TRAINING_BO_STANDALONE=1 — otherwise preserve original
            # disabled behavior (use_default → pre-generated ladder).
            if _parse_bool(os.getenv("TRAINING_BO_STANDALONE"), default=False):
                gp_result = self._try_gp_fallback(
                    observations=observations,
                    allowed_lower=_GP_ABS_LOWER,
                    allowed_upper=_GP_ABS_UPPER,
                    default_next_lr=default_next_lr,
                    llm_failure_reason="LLM disabled, BO standalone",
                )
                if gp_result is not None:
                    gp_result.source = "gp_standalone"
                    return gp_result
            return DecisionResult(
                action="use_default",
                source="disabled",
                reason=self.disabled_reason or "engine disabled",
            )

        # Build compact context: past (lr, loss) observations
        recent_obs = observations[-self.max_context_runs:]
        obs_lines = []
        for idx, (lr, loss) in enumerate(recent_obs, 1):
            obs_lines.append(f"  {idx}. lr={lr:.4e}, eval_loss={loss:.6f}")
        obs_block = "\n".join(obs_lines) if obs_lines else "  (no observations yet)"

        best_lr = None
        best_loss = None
        if observations:
            sorted_obs = sorted(observations, key=lambda x: x[1])
            best_lr, best_loss = sorted_obs[0]

        # Fix #3: explicit "already tested LRs" list so LLM cannot propose duplicates.
        # Uses ALL observations (not truncated) since we want global dedup awareness.
        tested_lrs = sorted({lr for lr, _ in observations})
        tested_lrs_str = ", ".join(f"{lr:.4e}" for lr in tested_lrs) if tested_lrs else "(none)"

        # Minimal system prompt — no range/safety mentions
        system_prompt = (
            "You are a learning rate optimizer. Given past (lr, eval_loss) pairs, "
            "suggest the next LR to try, or decide to finish exploration. "
            "Return strict JSON only: {\"next_lr\": <float|null>, \"finish\": <bool>, \"reason\": \"<under 15 words>\"}. "
            "Rules: do NOT propose an LR that already appears in the tested list "
            "(must differ by at least 5%). If finish=true, set next_lr=null."
        )

        # Minimal user prompt — no range/default/min_runs mentions
        user_prompt = (
            f"Task: {task_type} on {model_name}\n"
            f"Completed runs: {len(observations)}\n"
            f"\n"
            f"Past observations (lr, eval_loss):\n"
            f"{obs_block}\n"
            + (f"\nBest so far: lr={best_lr:.4e}, loss={best_loss:.6f}\n" if best_lr else "")
            + f"\nAlready tested LRs (DO NOT repeat): {tested_lrs_str}\n"
            + "\nDecide the next LR. Return JSON only."
        )

        payload = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 120,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            response = requests.post(
                self.endpoint, headers=headers, json=payload, timeout=self.timeout_seconds
            )
            response.raise_for_status()
            body = response.json()
        except Exception as exc:
            # Phase 4 GP fallback with wide absolute bounds
            gp_result = self._try_gp_fallback(
                observations=observations,
                allowed_lower=_GP_ABS_LOWER,
                allowed_upper=_GP_ABS_UPPER,
                default_next_lr=default_next_lr,
                llm_failure_reason="LLM request failed",
            )
            if gp_result is not None:
                return gp_result
            return DecisionResult(
                action="use_default",
                source="error",
                reason="LLM request failed",
                error=str(exc),
            )

        response_text = _extract_message_content(body)
        parsed = _extract_json_object(response_text)
        if parsed is None:
            gp_result = self._try_gp_fallback(
                observations=observations,
                allowed_lower=_GP_ABS_LOWER,
                allowed_upper=_GP_ABS_UPPER,
                default_next_lr=default_next_lr,
                raw_response=response_text,
                llm_failure_reason="LLM JSON parse failed",
            )
            if gp_result is not None:
                return gp_result
            return DecisionResult(
                action="use_default",
                source="fallback",
                reason="LLM response was not valid JSON",
                raw_response=_truncate(response_text),
            )

        raw_next_lr = _parse_float(parsed.get("next_lr"))
        raw_finish = parsed.get("finish", False)
        if isinstance(raw_finish, str):
            raw_finish = raw_finish.strip().lower() in {"true", "1", "yes"}
        raw_finish = bool(raw_finish)
        reason = _sanitize_reason(parsed.get("reason", ""))

        # Trust LLM finish decision unconditionally (no min_runs check)
        if raw_finish:
            return DecisionResult(
                action="finish",
                source="llm",
                reason=reason or "LLM requested finish",
                raw_action="finish",
                raw_next_lr=raw_next_lr,
                raw_response=_truncate(response_text),
            )

        # Correctness check only: reject NaN / inf / zero / negative
        # (these would crash training — not a safety limit, just Python sanity)
        if raw_next_lr is None or not math.isfinite(raw_next_lr) or raw_next_lr <= 0:
            gp_result = self._try_gp_fallback(
                observations=observations,
                allowed_lower=_GP_ABS_LOWER,
                allowed_upper=_GP_ABS_UPPER,
                default_next_lr=default_next_lr,
                raw_response=response_text,
                llm_failure_reason="LLM proposed invalid next_lr",
            )
            if gp_result is not None:
                gp_result.raw_action = "suggest_lr"
                gp_result.raw_next_lr = raw_next_lr
                return gp_result
            return DecisionResult(
                action="use_default",
                source="fallback",
                reason="LLM suggested invalid next_lr",
                raw_action="suggest_lr",
                raw_next_lr=raw_next_lr,
                raw_response=_truncate(response_text),
            )

        # Fix #4: detect duplicate LR proposal → trigger GP fallback.
        # LLM sometimes re-suggests already-tested LRs despite explicit "DO NOT repeat" in prompt.
        # GP's Expected Improvement naturally avoids duplicates since uncertainty near
        # observed points is low.
        is_duplicate = any(
            abs(raw_next_lr - tested_lr) / max(tested_lr, 1e-12) < 0.05
            for tested_lr in tested_lrs
        )
        if is_duplicate:
            print(
                f"[LLM Decision] duplicate LR {raw_next_lr:.4e} detected "
                f"(within 5% of tested) → trying GP fallback",
                flush=True,
            )
            gp_result = self._try_gp_fallback(
                observations=observations,
                allowed_lower=_GP_ABS_LOWER,
                allowed_upper=_GP_ABS_UPPER,
                default_next_lr=default_next_lr,
                raw_response=response_text,
                llm_failure_reason="LLM proposed duplicate LR",
            )
            if gp_result is not None:
                gp_result.raw_action = "suggest_lr"
                gp_result.raw_next_lr = raw_next_lr
                return gp_result
            # If GP also fails, fall through and accept LLM's duplicate
            # (orchestrator-level duplicate detection will interpolate further)

        # Accept LLM suggestion AS-IS — no clamp, no 5% threshold, no downgrade
        result = DecisionResult(
            action="suggest_lr",
            next_lr=raw_next_lr,
            reason=reason or "LLM LR suggestion",
            source="llm",
            raw_action="suggest_lr",
            raw_next_lr=raw_next_lr,
            raw_response=_truncate(response_text),
        )

        # Shadow mode: log decision but use default
        if self.mode == "shadow":
            return DecisionResult(
                action="use_default",
                source="llm-shadow",
                reason=f"shadow proposal=suggest_lr {raw_next_lr:.4e}; {reason}",
                raw_action="suggest_lr",
                raw_next_lr=raw_next_lr,
                raw_response=_truncate(response_text),
            )

        return result

    def _build_context(
        self,
        *,
        task_type: str,
        model_name: str,
        train_request: Dict[str, Any],
        state: Dict[str, Any],
        observations: list[tuple[float, float]],
        total_planned_runs: int,
        default_next_lr: float,
        allowed_lower: float,
        allowed_upper: float,
    ) -> Dict[str, Any]:
        runs = []
        for idx, run in enumerate(state.get("runs", [])):
            run_params = run.get("run_params") or {}
            # Compute trajectory summary for token efficiency
            raw_trajectory = run.get("loss_trajectory", [])
            trajectory_summary = None
            if raw_trajectory and len(raw_trajectory) >= 2:
                traj_losses = [t["loss"] for t in raw_trajectory]
                first_loss = traj_losses[0]
                last_loss = traj_losses[-1]
                min_loss = min(traj_losses)
                # convergence_rate: negative = converging, positive = diverging
                convergence_rate = round((last_loss - first_loss) / len(traj_losses), 6)
                # stability: std dev of last 3 losses (lower = more stable)
                recent_3 = traj_losses[-min(3, len(traj_losses)):]
                mean_recent = sum(recent_3) / len(recent_3)
                stability = round((sum((l - mean_recent)**2 for l in recent_3) / len(recent_3))**0.5, 6)
                # Check for oscillation: count direction changes
                direction_changes = 0
                for i in range(2, len(traj_losses)):
                    if (traj_losses[i] - traj_losses[i-1]) * (traj_losses[i-1] - traj_losses[i-2]) < 0:
                        direction_changes += 1
                oscillation = direction_changes / max(1, len(traj_losses) - 2)
                trajectory_summary = {
                    "first_loss": round(first_loss, 4),
                    "last_loss": round(last_loss, 4),
                    "min_loss": round(min_loss, 4),
                    "convergence_rate": convergence_rate,
                    "stability": stability,
                    "oscillation_ratio": round(oscillation, 3),
                    "num_points": len(traj_losses),
                }
            # Eval trajectory summary
            raw_eval_trajectory = run.get("eval_trajectory", [])
            eval_loss = _parse_float(run.get("eval_loss"))
            train_loss = _parse_float(run.get("current_loss"))
            train_eval_gap = None
            if eval_loss is not None and train_loss is not None:
                train_eval_gap = round(eval_loss - train_loss, 4)

            entry: Dict[str, Any] = {
                "run_index": idx,
                "lr": _parse_float(run.get("lr")),
                "train_loss": train_loss,
                "eval_loss": eval_loss,
                "train_eval_gap": train_eval_gap,
                "stopped_at_step": run.get("stopped_at_step"),
                "trajectory_summary": trajectory_summary,
                "eval_trajectory": raw_eval_trajectory if raw_eval_trajectory else None,
            }
            if run_params:
                if run_params.get("lr_scheduler_type") is not None:
                    entry["lr_scheduler_type"] = run_params["lr_scheduler_type"]
                if run_params.get("weight_decay") is not None:
                    entry["weight_decay"] = _parse_float(run_params["weight_decay"])
                if run_params.get("max_grad_norm") is not None:
                    entry["max_grad_norm"] = _parse_float(run_params["max_grad_norm"])
                if run_params.get("warmup_steps") is not None:
                    entry["warmup_steps"] = run_params["warmup_steps"]
                if run_params.get("min_lr_rate") is not None:
                    entry["min_lr_rate"] = _parse_float(run_params["min_lr_rate"])
            runs.append(entry)

        recent_runs = runs[-self.max_context_runs :]

        # --- B: Parameter knowledge guide (signal→action heuristics, token-efficient) ---
        # Ranges here match allowed_policy_ranges so LLM doesn't suggest out-of-bound values.
        parameter_guide = {
            "lr": (
                "Primary param. Higher LR=faster convergence but risk instability. "
                "Lower LR=stable but slow/underfit. "
                "Signal: best_lr_position tells direction to explore. "
                "If oscillation_ratio>0.4, current LR may be too high."
            ),
            "weight_decay": (
                "Regularization against overfitting. "
                "Signal: train_eval_gap>0.02 → try 0.001-0.003. gap>0.05 → try 0.003-0.005. "
                "gap<=0 (healthy) → keep at 0. "
                "Do NOT increase if eval_loss <= train_loss."
            ),
            "max_grad_norm": (
                "Gradient clipping. "
                "Signal: oscillation_ratio>0.4 or loss spikes → decrease to 0.7-0.8. "
                "Very smooth but slow convergence → increase to 1.2-1.5. "
                "Default 1.0 is usually fine."
            ),
            "warmup_steps": (
                "Gradual LR ramp-up. "
                "Signal: first_loss in trajectory much higher than expected, or high early oscillation → increase. "
                "Short runs (<50 steps) → decrease. Target 1-5% of total steps."
            ),
            "lr_scheduler_type": (
                "cosine_with_min_lr: default, good for multi-epoch with floor. "
                "cosine: single-epoch, drops to 0. "
                "linear: steady decay, fast drop. "
                "cosine_with_restarts: escape plateau (set num_cycles>1). "
                "constant_with_warmup: flat after warmup, for very short runs."
            ),
            "min_lr_rate": (
                "Floor ratio for cosine_with_min_lr only. "
                "Signal: eval degrades in late eval_trajectory steps → increase (higher floor). "
                "Eval keeps improving at end → decrease for deeper convergence."
            ),
            "scheduler_num_cycles": (
                "For cosine_with_restarts only. "
                "Plateau across 3+ runs with different LRs → try 2 cycles. "
                "1=equivalent to cosine."
            ),
            "gradient_accumulation_steps": (
                "Effective batch size = per_device_batch × accum_steps × gpu_count. "
                "Signal: high oscillation_ratio + low stability → increase to smooth gradients. "
                "Very slow convergence with stable trajectory → decrease for more frequent updates. "
                "Powers of 2 preferred (1,2,4,8). Range 1-8."
            ),
        }

        # --- C: Run diagnostics computed from full run history ---
        run_diagnostics: Dict[str, Any] = {}
        if runs:
            losses = [r["train_loss"] for r in runs if r.get("train_loss") is not None]
            if len(losses) >= 2:
                best_loss = min(losses)
                worst_loss = max(losses)
                run_diagnostics["best_run_delta"] = round(worst_loss - best_loss, 4)
                # recent_vs_best: how recent runs compare to best found so far
                recent_n = min(3, len(losses))
                recent_losses = losses[-recent_n:]
                recent_above_best = sum(1 for l in recent_losses if l > best_loss + 0.005)
                if recent_above_best == 0:
                    run_diagnostics["recent_vs_best"] = "on_par_or_better"
                elif recent_above_best == recent_n:
                    run_diagnostics["recent_vs_best"] = "all_worse_than_best"
                else:
                    run_diagnostics["recent_vs_best"] = "mixed"

            if len(losses) >= 1:
                best_loss = min(losses)
                without_improvement = 0
                for l in reversed(losses):
                    if l > best_loss + 0.005:
                        without_improvement += 1
                    else:
                        break
                run_diagnostics["runs_without_improvement"] = without_improvement
                # Where does the best LR sit in the explored LR range?
                lrs_with_loss = [
                    (r["lr"], r["eval_loss"] if r.get("eval_loss") is not None else r["train_loss"])
                    for r in runs
                    if r.get("lr") is not None and (r.get("eval_loss") is not None or r.get("train_loss") is not None)
                ]
                if len(lrs_with_loss) >= 2:
                    best_lr_val = min(lrs_with_loss, key=lambda x: x[1])[0]
                    min_lr_val = min(x[0] for x in lrs_with_loss)
                    max_lr_val = max(x[0] for x in lrs_with_loss)
                    lr_span = max_lr_val - min_lr_val
                    if lr_span > 0:
                        position = (best_lr_val - min_lr_val) / lr_span
                        if position < 0.33:
                            run_diagnostics["best_lr_position"] = "lower_bound_try_lower_lr"
                        elif position > 0.67:
                            run_diagnostics["best_lr_position"] = "upper_bound_try_higher_lr"
                        else:
                            run_diagnostics["best_lr_position"] = "middle"

            if len(losses) >= 3:
                loss_range = max(losses) - min(losses)
                run_diagnostics["lr_sensitivity"] = "high" if loss_range > 0.05 else "low"

            # Overfitting detection from train-eval gap
            gaps = [r["train_eval_gap"] for r in runs if r.get("train_eval_gap") is not None]
            if gaps:
                avg_gap = sum(gaps) / len(gaps)
                if avg_gap > 0.05:
                    run_diagnostics["overfitting_signal"] = "strong"
                elif avg_gap > 0.02:
                    run_diagnostics["overfitting_signal"] = "moderate"
                else:
                    run_diagnostics["overfitting_signal"] = "low"
                run_diagnostics["avg_train_eval_gap"] = round(avg_gap, 4)

            # Which tunable non-LR params have NEVER been varied across runs
            tunable_params = [
                "weight_decay", "max_grad_norm", "lr_scheduler_type",
                "warmup_steps", "min_lr_rate",
            ]
            never_varied = []
            for param in tunable_params:
                unique_vals = {r[param] for r in runs if r.get(param) is not None}
                if len(unique_vals) <= 1:
                    never_varied.append(param)
            if never_varied:
                run_diagnostics["params_never_varied"] = never_varied

        check_details = state.get("check_details", {})
        # Compute fresh remaining time from end_time rather than relying on stale check_details
        _end_time_str = train_request.get("end_time")
        _fresh_remaining_seconds = None
        if _end_time_str:
            try:
                from datetime import datetime, timezone as _tz
                _end_dt = datetime.strptime(_end_time_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=_tz.utc)
                _fresh_remaining_seconds = max(0.0, (_end_dt - datetime.now(_tz.utc)).total_seconds())
            except Exception:
                _fresh_remaining_seconds = check_details.get("total_remaining_time")
        else:
            _fresh_remaining_seconds = check_details.get("total_remaining_time")
        scheduler_kwargs = _parse_dict(train_request.get("lr_scheduler_kwargs"))
        current_scheduler_num_cycles = _parse_int(
            train_request.get("scheduler_num_cycles", scheduler_kwargs.get("num_cycles")), 1
        )
        best_run = min(
            runs,
            key=lambda item: item["eval_loss"] if item["eval_loss"] is not None else (item["train_loss"] if item["train_loss"] is not None else float("inf")),
            default=None,
        )
        allowed_policy_ranges = self.get_allowed_policy_ranges(
            train_request=train_request,
            state=state,
            total_planned_runs=total_planned_runs,
            observations_count=len(observations),
        )
        advanced_policy_enabled = any(
            key in allowed_policy_ranges
            for key in ("max_steps", "periodic_save_steps", "save_before_remaining_time", "early_stop_threshold")
        )

        context = {
            "task_type": task_type,
            "model_name": model_name,
            "hours_to_complete": train_request.get("hours_to_complete"),
            "checking_step": train_request.get("checking_step"),
            "current_warmup_steps": _parse_int(train_request.get("warmup_steps"), 0),
            "current_lr_scheduler_type": str(
                train_request.get("lr_scheduler_type", "cosine_with_min_lr")
            ).strip().lower(),
            "current_min_lr_rate": _parse_float(train_request.get("min_lr_rate"), 0.1),
            "current_scheduler_num_cycles": max(1, current_scheduler_num_cycles),
            "current_weight_decay": _parse_float(train_request.get("weight_decay"), 0.01),
            "current_max_grad_norm": _parse_float(train_request.get("max_grad_norm"), 1.0),
            "current_gradient_accumulation_steps": _parse_int(train_request.get("gradient_accumulation_steps"), 4),
            "current_mode": state.get("mode"),
            "completed_runs": len(observations),
            "total_planned_runs": total_planned_runs,
            "saved_steps": state.get("saved_steps", 0),
            "base_lr": _parse_float(state.get("base_lr")),
            "default_next_lr": default_next_lr,
            "allowed_lr_range": {
                "min": allowed_lower,
                "max": allowed_upper,
            },
            "best_run_so_far": best_run,
            "recent_runs": recent_runs,
            "run_count": len(runs),
            "allowed_policy_ranges": allowed_policy_ranges,
            "parameter_guide": parameter_guide,
            "run_diagnostics": run_diagnostics if run_diagnostics else None,
            "time_budget": {
                "total_remaining_time_seconds": _fresh_remaining_seconds,
                "estimated_remaining_training_time_seconds": check_details.get("total_remaining_training_time"),
                "time_for_one_step_seconds": check_details.get("time_for_one_step"),
            },
        }
        if advanced_policy_enabled:
            context.update(
                {
                    "current_max_steps": _parse_int(train_request.get("max_steps"), -1),
                    "current_periodic_save_steps": _parse_int(train_request.get("periodic_save_steps"), -1),
                    "current_save_before_remaining_time": _parse_int(train_request.get("save_before_remaining_time"), 3),
                    "current_early_stop_threshold": _parse_float(
                        train_request.get(
                            "early_stop_threshold",
                            check_details.get("early_stop_threshold"),
                        ),
                        1.15,
                    ),
                }
            )
        intra_run_suggestions = state.get("intra_run_suggestions")
        if intra_run_suggestions:
            context["intra_run_suggestions"] = intra_run_suggestions
        return context

    def _query_llm(self, context: Dict[str, Any], *, compact_retry: bool = False) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        advanced_policy_enabled = "current_max_steps" in context
        if advanced_policy_enabled:
            output_keys = (
                "action, next_lr, next_lr_scheduler_type, next_min_lr_rate, "
                "next_scheduler_num_cycles, next_weight_decay, next_max_grad_norm, "
                "next_gradient_accumulation_steps, next_checking_step, "
                "next_warmup_steps, next_total_runs, "
                "next_max_steps, next_periodic_save_steps, next_save_before_remaining_time, "
                "next_early_stop_threshold, confidence, reason"
            )
        else:
            output_keys = (
                "action, next_lr, next_lr_scheduler_type, next_min_lr_rate, "
                "next_scheduler_num_cycles, next_weight_decay, next_max_grad_norm, "
                "next_gradient_accumulation_steps, "
                "next_checking_step, next_warmup_steps, next_total_runs, confidence, reason"
            )

        compact_hint = ""
        if compact_retry:
            compact_hint = "Return a single-line compact JSON object with only the required keys. "

        intra_run_hint = ""
        if context.get("intra_run_suggestions"):
            intra_run_hint = (
                "intra_run_suggestions are high-weight hints from direct training curve observation. "
                "Prioritize them unless run history strongly contradicts. "
            )

        user_task = (
            "Previous answer was invalid or truncated. Return compact JSON only.\n"
            if compact_retry else ""
        ) + "Analyze the training state and decide the next hyperparameter configuration.\n"

        system_prompt = (
            # --- Role & output format ---
            "You are a training hyperparameter advisor for supervised fine-tuning. "
            f"Return JSON only with keys: {output_keys}. "
            "Use null for fields you do not want to change. "
            "confidence: float 0.0-1.0. reason: under 15 words. "
            f"{compact_hint}"

            # --- Decision framework ---
            "DECISION PROCESS: "
            "1) Read recent_runs: compare eval_loss (primary) and train_loss across runs. "
            "2) Read trajectory_summary per run: convergence_rate<0=good, ~0=plateau. "
            "oscillation_ratio>0.4=unstable. stability>0.05=volatile. "
            "3) Read train_eval_gap: >0.05=strong overfit, 0.02-0.05=moderate, <0.02=healthy. "
            "4) Read run_diagnostics: best_lr_position tells you where to explore next, "
            "runs_without_improvement tells you if current strategy is stalling. "
            "5) Read parameter_guide for signal→action mapping. "
            "6) Decide which parameters to change based on the signals above. "

            # --- Actions ---
            "ACTIONS — choose one: "
            "use_default: accept the pre-generated default_next_lr. "
            "suggest_lr: provide your own next_lr (must differ >5% from default_next_lr). "
            "finish: stop exploration, proceed to final run from best checkpoint. "
            "With ANY action, you may ALSO change other parameters (weight_decay, warmup_steps, "
            "max_grad_norm, gradient_accumulation_steps, lr_scheduler_type, min_lr_rate, scheduler_num_cycles, etc). "
            "Changing parameters is not tied to the action — always consider what needs adjusting. "

            # --- Reasoning guidance ---
            "PARAMETER REASONING: "
            "LR: if best_lr_position='upper_bound_try_higher_lr', suggest LR closer to allowed_lr_range.max. "
            "If 'lower_bound_try_lower_lr', suggest LR closer to allowed_lr_range.min. "
            "If 'middle', default LR is likely fine. "
            "weight_decay: increase if train_eval_gap>0.02 (overfitting). Keep 0 if gap<=0 (healthy). "
            "max_grad_norm: decrease if oscillation_ratio>0.4 or loss spikes. Increase if convergence too slow. "
            "warmup_steps: increase if first_loss in trajectory is erratic or high oscillation early. "
            "lr_scheduler_type: switch to cosine_with_restarts if plateau across multiple runs. "
            "min_lr_rate: only for cosine_with_min_lr. Increase if eval degrades in late steps. "
            "gradient_accumulation_steps: increase if high oscillation (smooths gradients via larger effective batch). "
            "Decrease if convergence too slow and trajectory is stable (more frequent updates). Use powers of 2. "
            "You may change MULTIPLE parameters in one decision when signals warrant it. "

            # --- Pacing ---
            "PACING (STRICT): "
            "completed_runs<=2: ONLY change LR (via action) and at most 1 other param. "
            "Do NOT change lr_scheduler_type when completed_runs<=2. "
            "Do NOT change more than 2 total params when completed_runs<=2. "
            "completed_runs 3-4 with runs_without_improvement>=2: change LR direction and up to 2 other params. "
            "completed_runs>=5 with clear best: consider finish if marginal gains unlikely. "
            "NEVER change lr_scheduler_type unless there is plateau across 3+ runs. "

            # --- Constraints ---
            "CONSTRAINTS: all values must be inside allowed_policy_ranges. "
            "next_min_lr_rate: only for cosine_with_min_lr, do not change when completed_runs<2. "
            "next_scheduler_num_cycles: only for cosine_with_restarts. "
            "When changing lr_scheduler_type, set all irrelevant kwargs to null. "
            f"{intra_run_hint}"
            "finish requires completed_runs >= min_runs_for_finish."
        )
        user_prompt = user_task + "Context JSON:\n" + json.dumps(context, ensure_ascii=False)

        max_tokens = self.max_response_tokens
        if compact_retry:
            max_tokens = max(self.max_response_tokens, 280)

        payload = {
            "model": self.model,
            "temperature": 0.0 if compact_retry else 0.1,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        response = requests.post(
            self.endpoint,
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        return _extract_message_content(body)
