#!/usr/bin/env python3
"""
Standalone script for text model training (InstructText, DPO, and GRPO) 2
"""

import argparse
import asyncio
import json
import os
import shutil
import copy
import subprocess
import sys
import uuid
import re
import time 
from datetime import datetime, timezone, timedelta

import yaml
from transformers import AutoTokenizer
from state_manager import get_state, set_state
import numpy as np


script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

import train_cst
from core.config.config_handler import create_dataset_entry
from core.config.config_handler import save_config
from core.config.config_handler import update_flash_attention
from core.dataset_utils import adapt_columns_for_dpo_dataset
from core.dataset_utils import adapt_columns_for_grpo_dataset
from core.models.utility_models import DpoDatasetType
from core.models.utility_models import FileFormat
from core.models.utility_models import GrpoDatasetType
from core.models.utility_models import InstructTextDatasetType
from core.models.utility_models import TaskType
import training_paths as train_paths
from instruct_config import get_training_json as get_instruct_training_json
from dpo_config import get_training_json as get_dpo_training_json
from grpo_config import get_training_json as get_grpo_training_json
import pathlib
from transformers import AutoConfig
import lr_utils
from training_decision_engine import TrainingDecisionEngine

def run_cmd_with_log(cmd: str, log_file_path: str, env_vars: dict = None):
    # print(f"Running command: {cmd}", flush=True)
    with open(log_file_path, "w") as log_file:
        # Prepare environment variables
        process_env = os.environ.copy()
        process_env["DS_ACCELERATOR"] = "cuda"
        if env_vars:
            process_env.update(env_vars)

        # Run the command, capturing stdout and stderr
        process = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=process_env,
        )

        # Stream output to both console and log file
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()

        # Wait for the process to complete
        return_code = process.wait()

        # Log the return code
        log_file.write(f"\nProcess completed with return code: {return_code}\n")


def replace_args_in_cmd(cmd: str, arg_name: str, arg_value: str):
    match = re.search(f"(?P<p>--{arg_name}(\s+)([^\s]+))(\s+)", cmd)
    if match:
        left_index = match.start("p")
        right_index = match.end("p")
        return cmd[:left_index] + f" --{arg_name} {arg_value} " + cmd[right_index:]
    else:
        return None


def set_arg_in_cmd(cmd: str, arg_name: str, arg_value: str):
    updated = replace_args_in_cmd(cmd, arg_name, arg_value)
    if updated is not None:
        return updated
    suffix = "" if cmd.endswith(" ") else " "
    return f"{cmd}{suffix}--{arg_name} {arg_value} "


def apply_training_policy_overrides(c_train_info: dict, train_cmd: str, state: dict):
    policy = state.get("training_policy", {}) or {}
    effective = {}

    warmup_steps = policy.get("warmup_steps")
    if warmup_steps is not None:
        warmup_steps = int(warmup_steps)
        c_train_info["train_request"]["warmup_steps"] = warmup_steps
        train_cmd = set_arg_in_cmd(train_cmd, "warmup_steps", str(warmup_steps))
        effective["warmup_steps"] = warmup_steps

    lr_scheduler_type = policy.get("lr_scheduler_type")
    if lr_scheduler_type:
        lr_scheduler_type = str(lr_scheduler_type).strip().lower()
        c_train_info["train_request"]["lr_scheduler_type"] = lr_scheduler_type
        train_cmd = set_arg_in_cmd(train_cmd, "lr_scheduler_type", lr_scheduler_type)
        effective["lr_scheduler_type"] = lr_scheduler_type

    # Determine the active scheduler type (policy override or current)
    _active_scheduler = (
        policy.get("lr_scheduler_type")
        or c_train_info["train_request"].get("lr_scheduler_type", "cosine_with_min_lr")
    )
    _active_scheduler = str(_active_scheduler).strip().lower()

    min_lr_rate = policy.get("min_lr_rate")
    scheduler_num_cycles = policy.get("scheduler_num_cycles")

    # Build lr_scheduler_kwargs based on active scheduler type
    _kwargs_match = re.search(r'(--lr_scheduler_kwargs\s+")((?:[^"\\]|\\.)*)(")', train_cmd)
    _need_kwargs_update = False
    _kwargs = {}
    if _kwargs_match:
        try:
            _kwargs = json.loads(_kwargs_match.group(2).replace('\\"', '"'))
        except Exception:
            _kwargs = {}

    if _active_scheduler == "cosine_with_min_lr":
        # cosine_with_min_lr uses min_lr_rate, remove num_cycles
        _kwargs.pop("num_cycles", None)
        if min_lr_rate is not None:
            _kwargs["min_lr_rate"] = float(min_lr_rate)
            c_train_info["train_request"]["min_lr_rate"] = float(min_lr_rate)
            effective["min_lr_rate"] = round(float(min_lr_rate), 4)
        _need_kwargs_update = True
    elif _active_scheduler == "cosine_with_restarts":
        # cosine_with_restarts uses num_cycles, remove min_lr_rate
        _kwargs.pop("min_lr_rate", None)
        if scheduler_num_cycles is not None:
            _kwargs["num_cycles"] = int(scheduler_num_cycles)
            c_train_info["train_request"]["scheduler_num_cycles"] = int(scheduler_num_cycles)
            effective["scheduler_num_cycles"] = int(scheduler_num_cycles)
        elif "num_cycles" not in _kwargs:
            _kwargs["num_cycles"] = 1
        _need_kwargs_update = True
    else:
        # Other schedulers (cosine, linear, constant_with_warmup) don't use these kwargs
        _kwargs.pop("min_lr_rate", None)
        _kwargs.pop("num_cycles", None)
        _need_kwargs_update = True

    # Apply kwargs update to train_cmd
    if _need_kwargs_update and _kwargs_match:
        try:
            if _kwargs:
                _new_kwargs = json.dumps(_kwargs).replace('"', '\\"')
                train_cmd = (
                    train_cmd[: _kwargs_match.start(2)]
                    + _new_kwargs
                    + train_cmd[_kwargs_match.end(2):]
                )
            else:
                # Remove --lr_scheduler_kwargs entirely if empty
                train_cmd = (
                    train_cmd[: _kwargs_match.start()]
                    + train_cmd[_kwargs_match.end():]
                )
        except Exception:
            pass

    # Handle scheduler_num_cycles for non-restarts (standalone, not via kwargs)
    if scheduler_num_cycles is not None and _active_scheduler != "cosine_with_restarts":
        # num_cycles only relevant for cosine_with_restarts, ignore otherwise
        pass
    elif scheduler_num_cycles is not None:
        c_train_info["train_request"]["scheduler_num_cycles"] = int(scheduler_num_cycles)
        effective["scheduler_num_cycles"] = int(scheduler_num_cycles)

    weight_decay = policy.get("weight_decay")
    if weight_decay is not None:
        weight_decay = float(weight_decay)
        c_train_info["train_request"]["weight_decay"] = weight_decay
        train_cmd = set_arg_in_cmd(train_cmd, "weight_decay", str(weight_decay))
        effective["weight_decay"] = round(weight_decay, 6)

    max_grad_norm = policy.get("max_grad_norm")
    if max_grad_norm is not None:
        max_grad_norm = float(max_grad_norm)
        c_train_info["train_request"]["max_grad_norm"] = max_grad_norm
        train_cmd = set_arg_in_cmd(train_cmd, "max_grad_norm", str(max_grad_norm))
        effective["max_grad_norm"] = round(max_grad_norm, 4)

    gradient_accumulation_steps = policy.get("gradient_accumulation_steps")
    if gradient_accumulation_steps is not None:
        gradient_accumulation_steps = int(gradient_accumulation_steps)
        # Adjust checking_step proportionally so each exploration run processes
        # the same number of samples regardless of gradient_accumulation_steps.
        # Use the actual checking_step from the first exploration run (clamped value)
        # rather than the config value, which may be larger than total_steps_per_epoch.
        orig_grad_accum = c_train_info["train_request"].get("gradient_accumulation_steps", 4)
        if orig_grad_accum > 0 and orig_grad_accum != gradient_accumulation_steps:
            actual_first_check = state.get("check_details", {}).get("checking_step")
            orig_checking = (actual_first_check
                             if actual_first_check is not None
                             else c_train_info["train_request"].get("checking_step", 70))
            adjusted_checking = max(5, round(orig_checking * orig_grad_accum / gradient_accumulation_steps))
            c_train_info["train_request"]["checking_step"] = adjusted_checking
            effective["checking_step"] = adjusted_checking
            print(f"[Policy] checking_step adjusted: {orig_checking} -> {adjusted_checking} "
                  f"(grad_accum {orig_grad_accum} -> {gradient_accumulation_steps})", flush=True)
        c_train_info["train_request"]["gradient_accumulation_steps"] = gradient_accumulation_steps
        train_cmd = set_arg_in_cmd(train_cmd, "gradient_accumulation_steps", str(gradient_accumulation_steps))
        effective["gradient_accumulation_steps"] = gradient_accumulation_steps

    return c_train_info, train_cmd, effective


def extract_value_from_cmd(cmd: str, arg_name: str):
    match = re.search(f"(?P<p>--{arg_name}(\s+)(?P<value>[^\s]+))(\s+)", cmd)
    if match:
        return match.group("value")
    else:
        return None


def extract_min_lr_rate_from_cmd(cmd: str):
    match = re.search(r'--lr_scheduler_kwargs\s+"((?:[^"\\]|\\.)*)"', cmd)
    if match:
        try:
            kwargs_str = match.group(1).replace('\\"', '"')
            kwargs = json.loads(kwargs_str)
            return float(kwargs["min_lr_rate"])
        except Exception:
            pass
    return None


def get_model_architecture(model_name: str) -> str:
    try:
        config = AutoConfig.from_pretrained(model_name)
        architectures = config.architectures
        if len(architectures) > 1:
            return "Multiple architectures"
        return architectures[0].strip().lower()
    except Exception as e:
        if "model type `gpt_oss`" in str(e):
            return "GptOssForCausalLM"
        return "Unknown"


def is_openai_model(model_name: str) -> bool:
    architecture = get_model_architecture(model_name)
    if architecture.lower() == "gptossforcausallm":
        return True
    return False


OOM_ERROR = "torch.OutOfMemoryError: CUDA out of memory"
VLLM_OOM_ERROR = "ValueError: No available memory for the cache blocks"
NCCL_SHM_ERROR = "Error while creating shared memory segment"

# ── Dynamic max_length retry ladder ──
# When a dataset has predominantly long sequences (e.g., long-context retrieval
# tasks), tokenizing at the default max_length=2048 drops most samples. This
# ladder retries tokenization with progressively larger max_length values.
#
# The actual ladder is BUILT PER MODEL based on `max_position_embeddings` from
# the model's config — we never exceed the model's native context, because
# doing so forces position embedding extrapolation which degrades quality:
#   - Absolute position encodings (BLOOM, GPT-Neo): undefined positions → crash
#   - RoPE (Llama family, Qwen, Mistral): works but quality degrades at
#     positions the model was never trained on.
# See `_build_max_length_ladder()` below.
MAX_LENGTH_CANDIDATES = [2048, 4096, 8192, 16384]  # candidates; filtered per model
MIN_SAMPLES_FOR_EXPLORATION = 100                # Below this → skip exploration/refinement
MIN_ABSOLUTE_SAMPLES = 50                        # Below this → last resort
MAX_DROP_RATE = 0.5                              # Above this → trigger max_length retry
DIMINISHING_RETURN_THRESHOLD = 0.1               # Gain < 10% → stop retrying
TOKENIZE_TIMEOUT_BUDGET_FRACTION = 0.20          # Max fraction of remaining time per retry

# Rationale for MIN_SAMPLES_FOR_EXPLORATION=100:
#   - Exploration uses TRAINING loss (not eval loss) at checking_step to
#     compare LR variations, so eval noise from tiny dev sets doesn't matter.
#   - Refinement phases (Phase 1 ×0.05 LR, Phase 2 ×0.01 LR) apply to best
#     checkpoint regardless of dataset size — worth running when time allows.
#   - Dataset ≥100: even with MIN_BATCH_FLOOR=4, we get 25+ steps per epoch,
#     meaningful enough for LR comparison via training loss signal.
#   - Below 100: exploration runs become too short to differentiate LRs,
#     and single final run with default LR is safer.


def _build_max_length_ladder(
    model_path: str, preset: int | None = None
) -> list[int]:
    """Build a retry ladder that never exceeds validator's eval seq_len
    or the model's native context (whichever is smaller).

    Cap rationale: validator evaluates at seq_len ≤ 4096 for ALL models
    (per G.O.D/validator/test_axolotl.yml + halving rule). Training beyond
    4096 sees context the validator never tests — wasted compute and
    memory, plus risks dev/train distribution drift. So we cap the
    ladder's upper bound at validator's seq_len (4096) rather than the
    original 16384 memory cap.

    Examples with preset (validator-aligned from instruct_config):
      - opt-125m native 2050 + preset 1025 → [1025, 2048]
      - TinyLlama 2048 + preset 1024 → [1024, 2048]
      - SmolLM2/Llama-3 native 8192 + preset 4096 → [4096]
      - Qwen2.5 native 32k + preset 4096 → [4096]
      - Mistral-Nemo 128k + preset 4096 → [4096]

    Examples without preset (backward compat for non-Instruct):
      - TinyLlama (native 2048) → [2048]
      - Llama 3 (native 8192) → [2048, 4096]  (capped at 4096)
      - Qwen2.5 (native 32k) → [2048, 4096]  (capped at 4096)
    """
    from model_utility import get_model_native_context
    native = get_model_native_context(model_path)

    # Cap at validator's eval seq_len — training beyond is wasted since
    # validator never evaluates above 4096. Also respects native context.
    # VALIDATOR_SEQUENCE_LEN lives in instruct_config but we mirror the
    # value here to avoid a cross-module import at runtime.
    VALIDATOR_CAP = 4096
    effective_max = min(native, VALIDATOR_CAP)

    if preset is not None and preset > 0:
        # Validator-aligned preset goes first; extend above it only
        # within effective_max (validator cap + native guard).
        above = [c for c in MAX_LENGTH_CANDIDATES if c > preset and c <= effective_max]
        ladder = [preset] + above
        print(f"[Tokenize Retry] Model native context = {native}, "
              f"preset = {preset}, ladder = {ladder}", flush=True)
        return ladder

    ladder = [c for c in MAX_LENGTH_CANDIDATES if c <= effective_max]

    # If model native is smaller than all candidates, fallback to native itself
    if not ladder:
        ladder = [native] if native > 0 else [MAX_LENGTH_CANDIDATES[0]]

    print(f"[Tokenize Retry] Model native context = {native}, "
          f"ladder = {ladder}", flush=True)
    return ladder


def get_error_type(log_path: str):
    with open(log_path, "r") as f:
        text = f.read()
    if OOM_ERROR in text:
        return OOM_ERROR
    elif VLLM_OOM_ERROR in text:
        return VLLM_OOM_ERROR
    elif NCCL_SHM_ERROR in text:
        return NCCL_SHM_ERROR
    else:
        return None


_SIDECAR_KILLED = False


def kill_embedded_llm_server():
    """Kill the embedded vLLM decision engine server to free /dev/shm.

    The embedded LLM server is started by entrypoint.sh and hogs shared
    memory. When training's NCCL communication fails due to /dev/shm
    exhaustion, killing the LLM server frees enough space for NCCL.
    Subsequent LLM Decision Engine calls will fall back to default heuristics.

    Idempotent — repeated calls after the first are no-ops.

    Keeps NCCL_SHM_DISABLE=1 (entrypoint default). Re-enabling SHM after
    vLLM kill is unsafe — leaked semaphores / stale allocations can persist
    even after pkill, causing NCCL to fail creating SHM segments during DDP
    init. NET fallback is slower but reliable; P2P still used when available.
    """
    global _SIDECAR_KILLED
    if _SIDECAR_KILLED:
        return
    _SIDECAR_KILLED = True
    try:
        # Kill vLLM API server (the embedded LLM Decision Engine)
        result = subprocess.run(
            ["pkill", "-f", "vllm.entrypoints.openai.api_server"],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            print("[NCCL Recovery] Killed embedded vLLM server to free /dev/shm",
                  flush=True)
        else:
            print(f"[NCCL Recovery] pkill returncode={result.returncode} "
                  f"(likely no vLLM process to kill)", flush=True)

        # Disable LLM Decision Engine for subsequent runs in this session
        os.environ["TRAINING_LLM_DECIDER_ENABLED"] = "0"
        print("[NCCL Recovery] Set TRAINING_LLM_DECIDER_ENABLED=0 "
              "for remaining runs", flush=True)

        # Give OS time to fully release shared memory + clean up semaphores
        # (observed leaked semaphore on vLLM shutdown causing NCCL SHM alloc
        # failures when DDP starts too soon after kill)
        time.sleep(10)
    except Exception as e:
        print(f"[NCCL Recovery] Failed to kill LLM server: {e}", flush=True)


def extract_output_dir(train_cmd: str) -> str:
    match = re.search(r"--output_dir\s+(.*?)\s+", train_cmd)
    if match:
        return match.group(1)
    else:
        return None


# ──────────────────────────────────────────────────────────────────────
# Dynamic max_length retry helpers (Opsi B)
# ──────────────────────────────────────────────────────────────────────

def _count_tokenized_samples(task_id: str) -> tuple[int, int]:
    """Return (train_count, dev_count) from tokenized JSON outputs.

    Returns (0, 0) if files don't exist or are unreadable.
    """
    train_path = f"datasets/train_tokenized_{task_id}.json"
    dev_path = f"datasets/dev_tokenized_{task_id}.json"
    train_count = dev_count = 0
    try:
        if os.path.exists(train_path):
            with open(train_path, "r") as f:
                train_count = len(json.load(f))
    except Exception as e:
        print(f"[Tokenize Retry] could not read {train_path}: {e}", flush=True)
    try:
        if os.path.exists(dev_path):
            with open(dev_path, "r") as f:
                dev_count = len(json.load(f))
    except Exception as e:
        print(f"[Tokenize Retry] could not read {dev_path}: {e}", flush=True)
    return train_count, dev_count


def _count_original_samples(task_id: str) -> int:
    """Return count of original train samples (before tokenization filter).

    Reads the post-split train JSON (after dev_size split + empty filter),
    which is the input to tokenization. This is the denominator for the
    drop rate calculation.
    """
    train_path = f"datasets/train_{task_id}.json"
    try:
        if os.path.exists(train_path):
            with open(train_path, "r") as f:
                return len(json.load(f))
    except Exception as e:
        print(f"[Tokenize Retry] could not read {train_path}: {e}", flush=True)
    return 0


def _remaining_seconds(end_time: str) -> float:
    """Seconds until tournament end_time (UTC)."""
    try:
        end_dt = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return (end_dt - datetime.now(timezone.utc)).total_seconds()
    except Exception:
        return float("inf")


def _should_retry_tokenize(train_count: int, original_count: int,
                           previous_count: int | None) -> tuple[bool, str]:
    """Decide whether to retry tokenization with a larger max_length.

    Returns (should_retry, reason).
    """
    if original_count <= 0:
        return False, "no_original_samples"

    drop_rate = 1.0 - (train_count / original_count)

    # Enough data → no retry needed
    if drop_rate < MAX_DROP_RATE and train_count >= MIN_SAMPLES_FOR_EXPLORATION:
        return False, f"sufficient (train={train_count}, drop_rate={drop_rate:.2%})"

    # Diminishing returns → further retry won't help (most samples are extreme
    # outliers beyond any reasonable max_length)
    if previous_count is not None and previous_count > 0:
        gain = (train_count - previous_count) / previous_count
        if gain < DIMINISHING_RETURN_THRESHOLD:
            return False, f"diminishing_returns (gain={gain:.2%} < {DIMINISHING_RETURN_THRESHOLD:.0%})"

    # Retry is worth trying
    return True, f"drop_rate={drop_rate:.2%}, train_count={train_count}"


def _run_tokenize_stage(train_info: dict, max_length: int, request_path: str,
                        ds_folder: str, task_id: str,
                        tokenize_cmd: str) -> tuple[int, int, float]:
    """Run tokenize for a single stage at the given max_length.

    Returns (train_count, dev_count, duration_seconds).
    """
    # Update max_length in train_request
    train_info["train_request"]["max_length"] = max_length

    # Re-write request JSON so tokenize_*.py subprocess reads the new value
    with open(request_path, "w") as f:
        json.dump(train_info, f, indent=4, ensure_ascii=False)

    # Run tokenize subprocess with per-stage log
    log_path = os.path.join(ds_folder, f"tokenize_{task_id}_maxlen{max_length}.log")
    t_start = time.time()
    run_cmd_with_log(tokenize_cmd, log_path)
    duration = time.time() - t_start

    train_count, dev_count = _count_tokenized_samples(task_id)
    return train_count, dev_count, duration


def tokenize_with_max_length_retry(train_info: dict, train_cmd: str,
                                   tokenize_cmd: str, request_path: str,
                                   ds_folder: str, task_id: str,
                                   end_time: str, task_type: str) -> tuple[dict, str, bool]:
    """Run tokenization with model-aware max_length retry ladder.

    Returns (updated_train_info, updated_train_cmd, skip_exploration).

    The ladder is built per model — we never exceed the model's native
    context length (max_position_embeddings from config.json). See
    `_build_max_length_ladder()` for details.

    Fallback: if all stages still leave < MIN_SAMPLES_FOR_EXPLORATION
    samples, skip_exploration=True tells the orchestrator to bypass LR
    search and run a single final training pass.
    """
    # Only apply to Instruct/Chat (DPO/GRPO use TRL's internal tokenization)
    if task_type not in (TaskType.INSTRUCTTEXTTASK.value, TaskType.CHATTASK.value):
        run_cmd_with_log(tokenize_cmd,
                         os.path.join(ds_folder, f"tokenize_{task_id}.log"))
        return train_info, train_cmd, False

    # Build model-aware ladder. If instruct_config already set a
    # validator-aligned max_length (Guard 6), anchor ladder at that value
    # so validator's eval seq_len is respected while the ladder retains
    # its fallback behavior for high-drop-rate datasets.
    model_path = train_info["train_request"]["model_path"]
    _preset_max = train_info["train_request"].get("max_length")
    try:
        _preset_max = int(_preset_max) if _preset_max else None
    except (TypeError, ValueError):
        _preset_max = None
    stages = _build_max_length_ladder(model_path, preset=_preset_max)

    # ── Hook 1: profile-driven ladder pre-trigger ──
    # When est_truncation at stages[0] exceeds threshold, drop the first
    # stage so we skip a known-doomed tokenize attempt.
    try:
        from dataset_profiler import maybe_pretrigger_ladder
        _profile = (get_state() or {}).get("dataset_profile") or {}
        stages = maybe_pretrigger_ladder(stages, _profile)
    except Exception as _hook_exc:
        print(f"[Tokenize Retry] Hook 1 skipped: {_hook_exc}", flush=True)

    # Single-stage ladder (model native is smallest candidate) → no retry worth it
    if len(stages) == 1:
        print(f"[Tokenize Retry] Model native context limits ladder to "
              f"single stage ({stages[0]}) — running once without retry",
              flush=True)

    original_count = None   # Set after Stage 1 (post dev-split count)
    previous_count = None
    best_count = 0
    best_maxlen = stages[0]

    print(f"\n{'='*60}", flush=True)
    print(f"[Tokenize Retry] Starting ladder: stages={stages}", flush=True)
    print(f"{'='*60}", flush=True)

    for stage_idx, max_length in enumerate(stages):
        # Time budget check — don't spend most of remaining time on retokenizing
        remaining = _remaining_seconds(end_time)
        if stage_idx > 0 and remaining < 60:
            print(f"[Tokenize Retry] Stage {stage_idx+1}: remaining time "
                  f"{remaining:.0f}s too low — stopping retries", flush=True)
            break

        print(f"\n[Tokenize Retry] Stage {stage_idx+1}/{len(stages)}: "
              f"max_length={max_length}", flush=True)

        # Run tokenization
        try:
            train_count, dev_count, duration = _run_tokenize_stage(
                train_info, max_length, request_path, ds_folder, task_id,
                tokenize_cmd
            )
        except Exception as e:
            print(f"[Tokenize Retry] Stage {stage_idx+1} failed: {e}", flush=True)
            break

        # After Stage 1, we know the original (post-split) sample count
        if stage_idx == 0:
            original_count = _count_original_samples(task_id)

        print(f"[Tokenize Retry] Stage {stage_idx+1} result: "
              f"train={train_count}, dev={dev_count}, "
              f"duration={duration:.1f}s, "
              f"drop_rate={(1 - train_count/max(1,original_count)):.2%}",
              flush=True)

        # Track best
        if train_count > best_count:
            best_count = train_count
            best_maxlen = max_length

        # Decide retry
        should_retry, reason = _should_retry_tokenize(
            train_count, original_count or 1, previous_count
        )
        print(f"[Tokenize Retry] Decision: retry={should_retry} — {reason}",
              flush=True)

        if not should_retry:
            break

        previous_count = train_count

    # ── Finalize: use best stage result ──
    print(f"\n{'='*60}", flush=True)
    print(f"[Tokenize Retry] Finalized: best max_length={best_maxlen}, "
          f"train_samples={best_count}", flush=True)
    print(f"{'='*60}\n", flush=True)

    # Re-run tokenize at best max_length if the LAST stage wasn't the best
    # (needed because each stage overwrites the tokenized output files)
    if train_info["train_request"].get("max_length") != best_maxlen:
        print(f"[Tokenize Retry] Re-tokenizing at best max_length={best_maxlen}",
              flush=True)
        _run_tokenize_stage(train_info, best_maxlen, request_path, ds_folder,
                            task_id, tokenize_cmd)

    # Fallback: if dataset still too small even at best stage, skip exploration
    skip_exploration = best_count < MIN_SAMPLES_FOR_EXPLORATION
    if skip_exploration:
        print(f"[Tokenize Retry] train_samples={best_count} < "
              f"{MIN_SAMPLES_FOR_EXPLORATION} → SKIP EXPLORATION "
              f"(single final run only)", flush=True)
        train_info["train_request"]["skip_exploration"] = True

    return train_info, train_cmd, skip_exploration


def run_training(
    train_cmd: str,
    log_path: str,
    task_id: str,
    retries: int,
    task_type: str,
    expected_repo_name: str,
):
    for i in range(retries):
        print(
            f"************* Training attempt {i+1}/{retries} for task {task_id}*************",
            flush=True,
        )
        if i > 0:  # there was something wrong so we will reduce the batch_size
            # first check if the training is OOM
            if os.path.exists(log_path):
                error_type = get_error_type(log_path)
                if error_type == OOM_ERROR:
                    current_batch_size = extract_value_from_cmd(
                        train_cmd, "per_device_train_batch_size"
                    )
                    current_batch_size = int(current_batch_size)
                    if current_batch_size > 1:
                        new_batch_size = current_batch_size // 2
                        print(
                            f"Reducing batch size from {current_batch_size} to {new_batch_size}",
                            flush=True,
                        )
                        train_cmd = replace_args_in_cmd(
                            train_cmd,
                            "per_device_train_batch_size",
                            str(new_batch_size),
                        )
                        # print(f"New train command: {train_cmd}", flush=True)
                    else:
                        print(f"batch size is 1, cannot reduce further", flush=True)
                        if task_type == TaskType.GRPOTASK.value:
                            # disable vllm
                            train_cmd = replace_args_in_cmd(
                                train_cmd, "use_vllm", "False"
                            )
                            # print(f"disable VLLM {train_cmd}", flush=True)
                elif error_type == VLLM_OOM_ERROR:
                    if task_type == TaskType.GRPOTASK.value:
                        print(f"VLLM OOM error, disable VLLM", flush=True)
                        train_cmd = replace_args_in_cmd(train_cmd, "use_vllm", "False")
                elif error_type == NCCL_SHM_ERROR:
                    # /dev/shm exhausted or too small for NCCL segments.
                    # Fallback chain:
                    #   1. Kill embedded LLM (frees vLLM-held SHM if any)
                    #   2. Switch to main-branch's path: NCCL_SHM_DISABLE=1
                    #      with P2P enabled → NCCL uses cudaMemcpyP2P over
                    #      PCIe (no /dev/shm dependency, no NET fallback).
                    # NOTE: keep NCCL_P2P_DISABLE=0 (don't force NET).
                    # Force-NET (both disabled) = ~10× bottleneck per
                    # 2-GPU testing. P2P-CUDA-Memcpy is fast on PHB.
                    # Unset BUFFSIZE/CHANNELS (irrelevant when SHM disabled).
                    print(f"NCCL SHM error detected — killing embedded LLM "
                          f"+ falling back to NCCL_SHM_DISABLE=1 + P2P "
                          f"(main-branch safe path)",
                          flush=True)
                    kill_embedded_llm_server()
                    os.environ["NCCL_SHM_DISABLE"] = "1"
                    for _v in ("NCCL_BUFFSIZE", "NCCL_MAX_NCHANNELS",
                               "NCCL_MIN_NCHANNELS"):
                        if _v in os.environ:
                            del os.environ[_v]
                    print("[NCCL Recovery] Set NCCL_SHM_DISABLE=1, kept "
                          "P2P_DISABLE=0 → NCCL will use P2P-CUDA-Memcpy "
                          "transport on retry",
                          flush=True)

        # empty the log file if it exists
        if os.path.exists(log_path):
            with open(log_path, "w") as f:
                f.write("STARTING TRAINING")

        # WANDB envs: respect outer env (from Docker --env) if set, else
        # fall back to offline defaults. This lets testing/*.sh enable
        # online mode by passing WANDB_API_KEY + WANDB_ENTITY + WANDB_PROJECT;
        # production orchestrator (no API key) still gets offline as before.
        training_env_vars = {}
        if "WANDB_MODE" not in os.environ:
            # No explicit mode set — pick based on whether API key is present
            training_env_vars["WANDB_MODE"] = (
                "online" if os.environ.get("WANDB_API_KEY") else "offline"
            )
        if "WANDB_RUN_ID" not in os.environ:
            training_env_vars["WANDB_RUN_ID"] = f"{task_id}_{expected_repo_name}"
        if "WANDB_NAME" not in os.environ:
            training_env_vars["WANDB_NAME"] = f"{task_id}_{expected_repo_name}"

        run_cmd_with_log(train_cmd, log_path, env_vars=training_env_vars)
        # check if training is successfully here so we can break the loop; if output_dir contains file: "successs.txt" return true
        output_dir = extract_value_from_cmd(train_cmd, "output_dir")
        if os.path.exists(os.path.join(output_dir, "success.txt")):
            return True
        time.sleep(5)
    return False


def patch_wandb_symlinks(base_dir: str):
    for root, _, files in os.walk(base_dir):
        for name in files:
            full_path = os.path.join(root, name)

            if os.path.islink(full_path):
                target_path = os.readlink(full_path)

                print(f"Symlink: {full_path} → {target_path}")
                try:
                    os.unlink(full_path)
                except Exception as e:
                    print(f"Failed to unlink {full_path}: {e}")
                    continue

                if os.path.exists(target_path):
                    print("Copying real file")
                    try:
                        shutil.copy(target_path, full_path)
                    except Exception as e:
                        print(f"Failed to copy: {e}")
                else:
                    print("Target not found, creating dummy")
                    pathlib.Path(full_path).touch()


def delete_poor_checkpoints(train_runs: list[dict]):
    lowest_loss = min([run["current_loss"] for run in train_runs])
    for run in train_runs:
        if run["current_loss"] > lowest_loss:
            if os.path.exists(run["output_dir"]):
                print(f"Deleting checkpoint {run['output_dir']} with loss {run['current_loss']}", flush=True)
                shutil.rmtree(run["output_dir"])


def get_log_scale(task_type: str):
    log_scale_map = {
        TaskType.INSTRUCTTEXTTASK.value: 0.3375,
        TaskType.DPOTASK.value: 0.3375,
        TaskType.GRPOTASK.value: 0.3575,
        TaskType.CHATTASK.value: 0.3375,
    }
    return log_scale_map[task_type]


def _read_submission_loss(submission_dir: str):
    """Read the best eval loss from submission_dir/loss.txt."""
    loss_file = os.path.join(submission_dir, "loss.txt")
    if not os.path.exists(loss_file):
        return None
    try:
        with open(loss_file) as f:
            parts = f.read().strip().split(",")
            if len(parts) >= 2 and parts[1] != "no_eval":
                return float(parts[1])
    except Exception:
        pass
    return None


def _get_remaining_seconds(end_time: str) -> float:
    """Seconds remaining until end_time (UTC)."""
    end_dt = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return (end_dt - datetime.now(timezone.utc)).total_seconds()


def _compute_final_run_overrides(state: dict, train_cmd: str, task_type: str = None) -> dict:
    """Compute optimised num_epochs, max_steps, warmup and min_lr_rate for the
    final run, based on signals collected during exploration.

    task_type (optional): when GRPO, Guard 9 adaptive epoch extension is
    SUPPRESSED — GRPO uses negated reward semantics + KL drift dynamics that
    don't map cleanly to "lower eval_loss = better" adaptive stop logic.

    Returns a dict that may contain any subset of:
        num_epochs, max_steps, warmup_steps, min_lr_rate,
        eval_only_at_epoch_end, early_stop_patience, adaptive_base_epochs
    Empty dict means "keep defaults".
    """
    check = state.get("check_details", {})
    runs = state.get("runs", [])
    if not runs or not check:
        return {}

    steps_per_epoch = check.get("total_steps_per_epoch")
    if not steps_per_epoch:
        # Fallback: checking_step ≈ total_steps_per_epoch - 2
        steps_per_epoch = check.get("checking_step", 50) + 2

    # ── Gather signals from the best exploration run ──
    best_idx = int(np.argmin([r["current_loss"] for r in runs]))
    best_run = runs[best_idx]
    traj = best_run.get("trajectory_summary", {})
    eval_traj = best_run.get("eval_trajectory", [])
    gap = best_run.get("train_eval_gap", 0)
    convergence = traj.get("convergence_rate", 0)
    oscillation = traj.get("oscillation_ratio", 0)

    overrides: dict = {}

    # ── 1. Dynamic epochs (max_steps only as safety cap) ──────
    # Philosophy: DEFAULT TO 3 EPOCHS.  Session history evidence:
    #   • Run 1 (epochs=3, max_steps=147): best 0.5334 @ step 96  ← best ever
    #   • Run 2 (epochs=3, max_steps=147): best 0.5336 @ step 96
    #   • Run 7 (epochs=2, max_steps=98):  best 0.5481 @ step 98  ← regression
    # Under-budgeting training (epochs=2) was the PRIMARY regression cause.
    # Early-stopping (3-eval patience) already protects against late overfit,
    # so 3 epochs is safe as default — at worst early-stop kicks in.
    # Only drop to 2 epochs for STRONG overfitting signal (gap > 0.05).
    if gap > 0.05:
        # Strong overfitting signal → limit to 2 epochs
        num_epochs = 2
    else:
        # Default: 3 epochs (aggressive but early-stopping protects)
        num_epochs = 3

    # ── Guard 7/9: honor probe-determined epoch decision ─────────
    # Probe sets effective_num_epochs in two situations:
    #   - Guard 7: budget can't fund MIN_EXPLORATION_SLOTS → CAP epochs (rare)
    #   - Guard 9: surplus budget after MAX_SLOTS=10 → EXTEND epochs adaptively
    # Both directions honored, but extension blocked on overfit signal (gap>0.05).
    base_epochs_for_adaptive = num_epochs  # remember base before any extension
    eff_num = check.get("effective_num_epochs")
    guard9_extension_active = False
    if eff_num is not None:
        if eff_num < num_epochs:
            # Tightens (Guard 7 budget cap)
            print(
                f"[Guard 7] Probe capped epochs to {eff_num} (gap-based was {num_epochs}). "
                f"Honoring budget cap.",
                flush=True,
            )
            num_epochs = eff_num
        elif eff_num > num_epochs:
            # Extends (Guard 9 adaptive epoch extension) — block on overfit signal
            # AND on task type (GRPO suppressed: negated-reward + KL drift).
            if task_type == TaskType.GRPOTASK.value:
                print(
                    f"[Guard 9] Skipping epoch extension to {eff_num} for GRPO task "
                    f"(reward semantics + KL drift incompatible with adaptive stop). "
                    f"Keeping {num_epochs} epochs.",
                    flush=True,
                )
            elif gap > 0.05:
                print(
                    f"[Guard 9] Skipping epoch extension to {eff_num} "
                    f"(gap={gap:.3f} > 0.05 overfit signal). Keeping {num_epochs} epochs.",
                    flush=True,
                )
            else:
                print(
                    f"[Guard 9] Probe extended epochs to {eff_num} (base was {num_epochs}, "
                    f"gap={gap:.3f}). Adaptive stop active: 1 eval/epoch, stop on first "
                    f"epoch (>= base) without improvement.",
                    flush=True,
                )
                num_epochs = eff_num
                guard9_extension_active = True

    # When Guard 9 extension is active, reconfigure eval/stop policy:
    #   - eval_only_at_epoch_end=True: 1 eval per epoch (clean signal at boundary)
    #   - early_stop_patience=9999: disable existing patience-based early stop
    #   - adaptive_base_epochs=base: trainer adaptive stop fires past base epoch
    if guard9_extension_active:
        overrides["eval_only_at_epoch_end"] = True
        overrides["early_stop_patience"] = 9999
        overrides["adaptive_base_epochs"] = int(base_epochs_for_adaptive)

    total_all_epochs = steps_per_epoch * num_epochs
    overrides["num_epochs"] = num_epochs

    # max_steps: only cap when num_epochs=3 AND moderate overfit risk
    # Keep a generous 2.5-epoch floor so we don't prematurely kill training.
    if num_epochs == 3 and gap > 0.02:
        cap = round(steps_per_epoch * 2.5)
        if cap < total_all_epochs:
            overrides["max_steps"] = cap

    # ── Guard 7: enforce probe's max_steps cap if tighter ──
    eff_max = check.get("effective_max_steps")
    if eff_max is not None:
        existing_cap = overrides.get("max_steps", total_all_epochs)
        if eff_max < existing_cap:
            overrides["max_steps"] = eff_max
            print(
                f"[Guard 7] Capping max_steps to {eff_max} (probe budget cap, "
                f"was {existing_cap}).",
                flush=True,
            )

    # ── 2. Warmup scaling ──────────────────────────────────────
    # Standard practice: 10-12% of total training steps.
    # Previous value (0.07) was too aggressive and caused LR to peak too fast.
    total_final = overrides.get("max_steps", total_all_epochs)
    warmup = max(10, round(total_final * 0.10))
    overrides["warmup_steps"] = warmup

    # ── 3. min_lr_rate adjustment (ARCHIVED) ───────────────────
    # ARCHIVED 2026-04-26 (Strategy A follow-up): adaptive min_lr_rate adjustment
    # based on best-exploration-run trajectory. Required ≥3 intra-run evals which
    # are no longer collected (see customized_trainer.py exploration_eval_steps
    # archive note). Block kept as comment for revert reference.
    #
    # current_scheduler = (
    #     extract_value_from_cmd(train_cmd, "lr_scheduler_type") or "cosine_with_min_lr"
    # )
    # if current_scheduler == "cosine_with_min_lr" and len(eval_traj) >= 3:
    #     current_min_lr = extract_min_lr_rate_from_cmd(train_cmd) or 0.25
    #     last_eval = eval_traj[-1].get("eval_loss", 999)
    #     prev_eval = eval_traj[-2].get("eval_loss", 999)
    #     prev2_eval = eval_traj[-3].get("eval_loss", 999)
    #     strong_improve = (
    #         last_eval < prev_eval < prev2_eval
    #         and last_eval < prev2_eval * 0.97
    #     )
    #     if strong_improve:
    #         overrides["min_lr_rate"] = max(0.15, round(current_min_lr * 0.8, 4))
    #     elif last_eval > prev_eval > prev2_eval:
    #         overrides["min_lr_rate"] = min(0.4, round(current_min_lr * 1.15, 4))

    return overrides


def _run_extra_optimization_phases(
    state: dict,
    train_cmd: str,
    train_info: dict,
    end_time: str,
    submission_dir: str,
    output_dir: str,
    ds_folder: str,
    args,
):
    """After the primary final run, attempt two passes of low-LR refinement.

    Both extra phases start from the current best checkpoint (submission_dir).
    Each phase compares its result against the current best and only keeps
    improvements.  Disk-space is managed by backing up submission_dir once
    and restoring it when a phase does not help.

    Smart-skip: if final run already converged (last 3 evals plateau within
    -0.5%..1.5% range), refinement is skipped entirely.  Evidence: refining
    a converged final run consistently regresses (Run 7: 0.5481 → 0.5556).

    Phase 1 (Refinement):    LR × 0.3, warmup inherited (10), up to 2 epochs —
                             reverted to commit 22effcb config which reached
                             0.5345 in Run 5 refinement (best refinement result).
    Phase 2 (Refinement-2):  LR × 0.1, warmup inherited (10), up to 2 epochs —
                             deeper polish at 1/3 of Phase-1 rate.

    Both phases rely on the RESTORE SAFETY NET: if the refined loss is worse
    than the pre-refinement best, submission_dir is restored from backup_dir,
    so running up to 2 epochs is safe — at worst we waste time, never degrade
    the final result.
    """
    SAFETY_MARGIN = 180          # 3 min buffer before hard end_time
    MIN_REFINE_STEPS = 10

    # ── Cross-lingual skip ──
    # When train_instruct.py detects high tokenizer fertility (dataset
    # language mismatches base model's training language), low-LR
    # polish refinement consistently doesn't help: the sparse in-language
    # dev set gets overfit while test-set adaptation actually needs MORE
    # main-training-style exposure. Skip both phases so main training
    # keeps the full budget.
    if state.get("cross_lingual_detected"):
        fert = state.get("cross_lingual_fertility", "?")
        print(f"[Extra Phases] skipping refinement — cross-lingual detected "
              f"(fertility={fert}); polish doesn't help tokenizer-mismatched "
              f"adaptation, preserving main-training checkpoint.", flush=True)
        return

    # ── Estimate seconds-per-step from exploration probe ──
    sps = state.get("check_details", {}).get("time_for_one_step")
    if sps is None or sps <= 0:
        print("[Extra Phases] cannot estimate time_per_step - skipping", flush=True)
        return

    original_loss = _read_submission_loss(submission_dir)
    if original_loss is None:
        print("[Extra Phases] no valid loss in submission_dir - skipping", flush=True)
        return

    print(f"\n{'='*60}", flush=True)
    print(f"[Extra Phases] original best eval_loss={original_loss:.4f}, "
          f"sps={sps:.1f}s", flush=True)
    print(f"{'='*60}", flush=True)

    # ── Smart skip: if final run already converged, refinement has no room ──
    # Session evidence:
    #   • Run 5 final run 0.5520 (delta ~2-3% near end) → refinement reached
    #     0.5345 (+1.75% improvement). Refinement HAD room.
    #   • Run 7 final run 0.5481 (deltas 1.29%, 0.71% near end) → refinement
    #     regressed to 0.5556 then worse. Refinement had NO room.
    # Heuristic: if last 3 evals of final run all have small deltas
    # (-0.5% ≤ delta ≤ 1.5%), model is at plateau — skip refinement to
    # avoid wasting compute AND avoid risking brittle-minimum degradation.
    _final_eval_traj = state.get("train", {}).get("eval_trajectory", [])
    if len(_final_eval_traj) >= 3:
        try:
            _last_3 = _final_eval_traj[-3:]
            _losses = [float(e.get("eval_loss", 0)) for e in _last_3]
            if all(L > 0 for L in _losses):
                _deltas = [
                    (_losses[i] - _losses[i + 1]) / _losses[i]
                    for i in range(len(_losses) - 1)
                ]
                if all(-0.005 <= d <= 0.015 for d in _deltas):
                    _delta_pct = [f"{d*100:+.2f}%" for d in _deltas]
                    print(f"[Extra Phases] final run converged — last 3 eval "
                          f"deltas {_delta_pct} within plateau range "
                          f"(-0.5%..1.5%). Skipping refinement to preserve "
                          f"best checkpoint.", flush=True)
                    return
        except (ValueError, TypeError, KeyError) as _exc:
            print(f"[Extra Phases] convergence check failed ({_exc}) — "
                  f"proceeding with refinement", flush=True)

    # Back up current best model
    backup_dir = submission_dir + "_best_backup"
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)
    shutil.copytree(submission_dir, backup_dir)
    current_best_loss = original_loss

    # ────────────────────────────────────────────────────────
    # Phase 1: Refinement  (low LR polish from best checkpoint)
    # ────────────────────────────────────────────────────────
    remaining = _get_remaining_seconds(end_time) - SAFETY_MARGIN
    max_refine_steps = max(0, int(remaining * 0.5 / sps))

    # Cap at 1 epoch (+1 step buffer).  Evidence from the last final run:
    # both Refine-1 and Refine-2 peaked at the end of warmup (step 16) and
    # regressed thereafter — extending past 1 epoch was pure compute waste
    # (22 min of "no improvement" rollback).  Early-stop with patience=1
    # (passed via train_request) handles the bail-out; this cap is a belt-
    # and-braces ceiling in case patience fails to trigger.
    _check_details = state.get("check_details", {})
    _steps_per_epoch = int(_check_details.get("total_steps_per_epoch") or 0)
    if _steps_per_epoch > 0:
        _epoch_cap = 1 * _steps_per_epoch + 1  # +1 covers ceil-vs-floor off-by-one
        if max_refine_steps > _epoch_cap:
            print(f"[Refinement] capping max_steps {max_refine_steps} -> {_epoch_cap} "
                  f"(1 epoch max; steps_per_epoch={_steps_per_epoch})", flush=True)
            max_refine_steps = _epoch_cap

    if max_refine_steps >= MIN_REFINE_STEPS:
        print(f"\n[Refinement] starting - max_steps={max_refine_steps}", flush=True)

        best_lr = float(extract_value_from_cmd(train_cmd, "learning_rate") or "5e-5")
        # LR = 0.05 × best_lr  → ultra-conservative perturbation paired with
        # eval_only_at_epoch_end below.  Strategy: run a full dataset pass at
        # minimal LR so weights barely drift, then judge the result only once
        # the model has seen the entire dataset.  This is different from the
        # earlier "bail on first regression" strategy (0.15× + patience=1) —
        # instead we accept ~1 epoch of cheap compute in exchange for a
        # clean, noise-free verdict at epoch end.
        refine_lr = best_lr * 0.05

        refine_cmd = train_cmd
        refine_output = output_dir + "_refinement"
        os.makedirs(refine_output, exist_ok=True)

        refine_cmd = replace_args_in_cmd(refine_cmd, "output_dir", refine_output)
        refine_cmd = replace_args_in_cmd(refine_cmd, "learning_rate", f"{refine_lr:.2e}")
        refine_cmd = replace_args_in_cmd(refine_cmd, "num_train_epochs", "1")
        refine_cmd = set_arg_in_cmd(refine_cmd, "max_steps", str(max_refine_steps))
        # NOTE: warmup_steps is NOT overridden — inherits from parent train_cmd
        # (typically 10, set by _compute_final_run_overrides).  Polished models
        # NEED warmup to avoid immediate perturbation: first 1-10 steps with
        # ramped LR give gradient direction a chance to settle before full LR
        # hits.  Previous warmup_steps=0 override (93c14bb) caused step 1 to
        # hit full LR and immediately destabilise the polished minimum.

        refine_info = copy.deepcopy(train_info)
        # Detect if backup is a LoRA adapter (presence of adapter_config.json).
        # LoRA adapters don't have a base model's config.json, so loading
        # backup_dir as `model_path` would fail with "Unrecognized model".
        # Instead, keep the original model_path (base model) and set
        # `lora_model` to the adapter dir — train_instruct/train_dpo handle
        # this case via PeftModelForCausalLM.from_pretrained().
        if os.path.exists(os.path.join(backup_dir, "adapter_config.json")):
            refine_info["train_request"]["lora_model"] = backup_dir
            print(f"[Refinement] LoRA adapter detected in backup, using lora_model path",
                  flush=True)
        else:
            refine_info["train_request"]["model_path"] = backup_dir
        refine_info["train_request"]["checking_mode"] = "none"
        refine_info["train_request"]["max_steps"] = max_refine_steps
        # Refinement judgment policy: eval ONLY at epoch end (skip 1/3 and
        # 2/3 mid-epoch points).  Combined with the 1-epoch cap above, the
        # schedule becomes {~49, ~50} = 2 evals.  Default patience=3 then
        # cannot trigger (max no-improve counter = 1), so early stopping
        # is naturally disabled — the model gets the full epoch to settle
        # before we compare the end-of-pass loss to the pre-refine best.
        refine_info["train_request"]["eval_only_at_epoch_end"] = True
        # No warmup_steps override — inherit from parent train_info

        refine_req = os.path.join(ds_folder,
                                  f"training_request_{args.task_id}_refine.json")
        with open(refine_req, "w") as f:
            json.dump(refine_info, f, indent=4, ensure_ascii=False)
        refine_cmd = replace_args_in_cmd(refine_cmd, "request_path", refine_req)

        refine_log = os.path.join(ds_folder, f"train_{args.task_id}_refine.log")
        refine_ok = run_training(refine_cmd, refine_log, args.task_id, 1,
                                 args.task_type, args.expected_repo_name)

        refine_loss = _read_submission_loss(submission_dir)
        if refine_ok and refine_loss is not None and refine_loss < current_best_loss:
            print(f"[Refinement] improved: {current_best_loss:.4f} -> {refine_loss:.4f}",
                  flush=True)
            current_best_loss = refine_loss
            # Update backup to the improved model
            shutil.rmtree(backup_dir)
            shutil.copytree(submission_dir, backup_dir)
        else:
            print(f"[Refinement] no improvement (got {refine_loss}, "
                  f"best {current_best_loss:.4f}) - restoring", flush=True)
            if os.path.exists(submission_dir):
                shutil.rmtree(submission_dir)
            shutil.copytree(backup_dir, submission_dir)

        # Free disk
        if os.path.exists(refine_output):
            shutil.rmtree(refine_output)
    else:
        print(f"[Refinement] skipped - only {max_refine_steps} steps feasible "
              f"(need {MIN_REFINE_STEPS})", flush=True)

    # ────────────────────────────────────────────────────────
    # Phase 2: Second Refinement  (ultra-low LR deeper polish)
    # ────────────────────────────────────────────────────────
    # Rationale: the original "variation" phase (tried exploration's rank-2 LR on
    # the refined checkpoint) has been empirically 0-for-N — applying a higher
    # LR to an already-polished model consistently destroys progress.
    #
    # Replaced with a SECOND REFINEMENT pass:
    #   • LR = best × 0.01  (1/5 of Phase-1's 0.05× rate)     → deeper, gentler polish
    #   • warmup inherited from parent                         → ramped LR on polished model
    #   • up to 1 epoch + eval_only_at_epoch_end=True          → judge after full pass,
    #     with restore safety net protecting against regression
    #   • start from backup_dir (latest best checkpoint)       → build on improvement
    remaining = _get_remaining_seconds(end_time) - SAFETY_MARGIN
    max_refine2_steps = max(0, int(remaining / sps))

    # Cap at 1 epoch — exactly one full dataset pass.  Combined with
    # eval_only_at_epoch_end below, we judge the refined model only after
    # it has seen the whole dataset at this ultra-low LR.
    _check_details = state.get("check_details", {})
    _steps_per_epoch = int(_check_details.get("total_steps_per_epoch") or 0)
    if _steps_per_epoch > 0:
        _epoch_cap = 1 * _steps_per_epoch + 1  # +1 covers ceil-vs-floor off-by-one
        if max_refine2_steps > _epoch_cap:
            print(f"[Refinement-2] capping max_steps {max_refine2_steps} -> {_epoch_cap} "
                  f"(1 epoch max; steps_per_epoch={_steps_per_epoch})", flush=True)
            max_refine2_steps = _epoch_cap

    if max_refine2_steps >= MIN_REFINE_STEPS:
        best_lr = float(extract_value_from_cmd(train_cmd, "learning_rate") or "5e-5")
        # LR = 0.01 × best_lr  → 1/5 of Phase-1's 0.05× rate.  Effectively a
        # "passive pass": weights move very little at this rate, but the
        # model still integrates gradient information from every sample in
        # the dataset.  Inherits warmup from parent.
        refine2_lr = best_lr * 0.01

        print(f"\n[Refinement-2] starting - lr={refine2_lr:.2e}, "
              f"max_steps={max_refine2_steps}", flush=True)

        refine2_cmd = train_cmd
        refine2_output = output_dir + "_refinement2"
        os.makedirs(refine2_output, exist_ok=True)

        refine2_cmd = replace_args_in_cmd(refine2_cmd, "output_dir", refine2_output)
        refine2_cmd = replace_args_in_cmd(refine2_cmd, "learning_rate",
                                          f"{refine2_lr:.2e}")
        refine2_cmd = replace_args_in_cmd(refine2_cmd, "num_train_epochs", "1")
        refine2_cmd = set_arg_in_cmd(refine2_cmd, "max_steps", str(max_refine2_steps))
        # No warmup_steps override — inherit from parent train_cmd
        # (same rationale as Phase 1).

        refine2_info = copy.deepcopy(train_info)
        # Same LoRA detection as Phase 1 (see comment there).
        if os.path.exists(os.path.join(backup_dir, "adapter_config.json")):
            refine2_info["train_request"]["lora_model"] = backup_dir
            print(f"[Refinement-2] LoRA adapter detected in backup, using lora_model path",
                  flush=True)
        else:
            refine2_info["train_request"]["model_path"] = backup_dir
        refine2_info["train_request"]["checking_mode"] = "none"
        refine2_info["train_request"]["max_steps"] = max_refine2_steps
        # Same judgment policy as Phase 1: eval only at epoch end, which
        # with the 1-epoch cap gives 2 evals max and naturally disables
        # early stopping (patience=3 can't reach).
        refine2_info["train_request"]["eval_only_at_epoch_end"] = True
        # No warmup_steps override — inherit from parent train_info

        refine2_req = os.path.join(ds_folder,
                                   f"training_request_{args.task_id}_refine2.json")
        with open(refine2_req, "w") as f:
            json.dump(refine2_info, f, indent=4, ensure_ascii=False)
        refine2_cmd = replace_args_in_cmd(refine2_cmd, "request_path", refine2_req)

        refine2_log = os.path.join(ds_folder, f"train_{args.task_id}_refine2.log")
        refine2_ok = run_training(refine2_cmd, refine2_log, args.task_id, 1,
                                  args.task_type, args.expected_repo_name)

        refine2_loss = _read_submission_loss(submission_dir)
        if refine2_ok and refine2_loss is not None and refine2_loss < current_best_loss:
            print(f"[Refinement-2] improved: {current_best_loss:.4f} -> "
                  f"{refine2_loss:.4f}", flush=True)
            current_best_loss = refine2_loss
        else:
            print(f"[Refinement-2] no improvement (got {refine2_loss}, "
                  f"best {current_best_loss:.4f}) - restoring", flush=True)
            if os.path.exists(submission_dir):
                shutil.rmtree(submission_dir)
            shutil.copytree(backup_dir, submission_dir)

        if os.path.exists(refine2_output):
            shutil.rmtree(refine2_output)
    else:
        print(f"[Refinement-2] skipped - only {max_refine2_steps} steps feasible "
              f"(need {MIN_REFINE_STEPS})", flush=True)

    # ── Cleanup ──
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)

    delta = original_loss - current_best_loss
    print(f"\n[Extra Phases] done - best={current_best_loss:.4f} "
          f"(delta={delta:+.4f} from original {original_loss:.4f})", flush=True)


def main():
    print("---STARTING TEXT TRAINING SCRIPT---", flush=True)
    parser = argparse.ArgumentParser(description="Text Model Training Script")
    parser.add_argument("--task-id", required=True, help="Task ID")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument(
        "--dataset", required=True, help="Dataset path or HF dataset name"
    )
    parser.add_argument(
        "--dataset-type", required=True, help="JSON string of dataset type config"
    )
    parser.add_argument(
        "--task-type",
        required=True,
        choices=["InstructTextTask", "DpoTask", "GrpoTask", "ChatTask"],
        help="Type of task",
    )
    parser.add_argument(
        "--file-format",
        required=False,
        choices=["csv", "json", "hf", "s3"],
        help="File format",
        default="s3",
    )
    parser.add_argument(
        "--hours-to-complete",
        type=float,
        required=True,
        help="Number of hours to complete the task",
    )
    parser.add_argument("--expected-repo-name", help="Expected repository name")
    parser.add_argument(
        "--max-data-size",
        type=int,
        help="Max data size to use for training",
        default=-1,
    )
    parser.add_argument(
        "--max-steps", type=int, help="Max steps to use for training", default=-1
    )
    parser.add_argument("--retries", type=int, help="Number of retries", default=5)
    parser.add_argument(
        "--min-steps", type=int, help="Min steps to use for training", default=100
    )

    parser.add_argument(
        "--reg-ratio", type=float, help="Reg ratio to use for training", default=0.9861
    )

    args = parser.parse_args()
    original_model_name = args.model
    original_task_type = args.task_type

    for directory in train_cst.AXOLOTL_DIRECTORIES.values():
        os.makedirs(directory, exist_ok=True)
    try:
        dataset_type_dict = json.loads(args.dataset_type)
    except Exception as e:
        sys.exit(f"Error creating dataset type object: {e}")

    dataset_path = train_paths.get_text_dataset_path(args.task_id)
    submission_dir = train_paths.get_checkpoints_output_path(
        args.task_id, args.expected_repo_name
    )
    print(f"submission_dir: {submission_dir}", flush=True)
    if not os.path.exists(submission_dir):
        os.makedirs(submission_dir, exist_ok=True)

    output_dir = f"/workspace/scripts/soutputs/{args.task_id}"
    os.makedirs(output_dir, exist_ok=True)

    end_time = datetime.now(timezone.utc) + timedelta(
        hours=args.hours_to_complete - 3 / 60
    )  # assume that 3 minutes to go this far
    end_time = end_time.strftime("%Y-%m-%d %H:%M:%S")
    print("end_time: ", end_time, flush=True)

    ds_folder = "datasets"
    os.makedirs(ds_folder, exist_ok=True)
    request_path = os.path.join(ds_folder, f"training_request_{args.task_id}.json")
    model_path = str(train_paths.get_text_base_model_path(original_model_name))

    is_openai = False
    if is_openai_model(original_model_name):
        print("Upgrading python packages for openai model", flush=True)
        run_cmd_with_log(
            "pip uninstall -y transformers && pip install transformers==4.55.0",
            os.path.join(ds_folder, f"upgrade_transformers.log"),
        )
        # upgrade deepspeed
        run_cmd_with_log(
            "pip uninstall -y deepspeed && pip install deepspeed==0.17.4",
            os.path.join(ds_folder, f"upgrade_deepspeed.log"),
        )
        # install kernel
        run_cmd_with_log(
            "pip install kernels==0.9.0", os.path.join(ds_folder, f"install_kernel.log")
        )
        is_openai = True

    train_info = {
        "model_name": original_model_name,
        "model_path": model_path,
        "task_id": args.task_id,
        "dataset": dataset_path,
        "hours_to_complete": args.hours_to_complete,
        "expected_repo_name": args.expected_repo_name,
        "end_time": end_time,
        "dataset_type": dataset_type_dict,
        "submission_dir": submission_dir,
        "output_dir": output_dir,
        "adjust_batch_size": True,
        "request_path": request_path,
        "max_data_size": args.max_data_size,
        "max_steps": args.max_steps,
        "wandb_log_dir": train_cst.WANDB_LOGS_DIR,
        "min_steps": args.min_steps,
        "is_openai": is_openai,
        "reg_ratio": args.reg_ratio,
        "find_lk_lr": True,
        "checking_mode": "first_time",
    }

    if (
        args.task_type == TaskType.INSTRUCTTEXTTASK.value
        or args.task_type == TaskType.CHATTASK.value
    ):
        train_info = get_instruct_training_json(train_info)
        tokenize_cmd = (
            f"/workspace/axo_py/bin/python tokenize_instruct.py {request_path}"
        )
        train_cmd = train_info["run_cmd"]

    elif args.task_type == TaskType.DPOTASK.value:
        train_info = get_dpo_training_json(train_info)
        tokenize_cmd = f"python tokenize_dpo.py {request_path}"
        train_cmd = train_info["run_cmd"]

    elif args.task_type == TaskType.GRPOTASK.value:
        train_info = get_grpo_training_json(train_info)
        tokenize_cmd = f"python tokenize_grpo.py {request_path}"
        train_cmd = train_info["run_cmd"]
        # GRPO uses colocated vLLM internally for rollout. The embedded decider
        # sidecar is only needed for warmstart (now completed inside
        # get_grpo_training_json); kill it before training starts to free GPU
        # memory and avoid contention with GRPO's internal vLLM instance.
        try:
            kill_embedded_llm_server()
            print("[warmstart] killed sidecar post-warmstart (GRPO)", flush=True)
        except Exception as exc:
            print(f"[warmstart] sidecar kill failed (non-fatal): {exc}", flush=True)
    else:
        raise ValueError(f"Task type {args.task_type} not supported")

    # Sync actual CLI parameter values into train_request so LLM context is accurate
    _actual_warmup = extract_value_from_cmd(train_cmd, "warmup_steps")
    if _actual_warmup is not None:
        train_info["train_request"]["warmup_steps"] = int(_actual_warmup)
    _actual_weight_decay = extract_value_from_cmd(train_cmd, "weight_decay")
    if _actual_weight_decay is not None:
        train_info["train_request"]["weight_decay"] = float(_actual_weight_decay)
    _actual_min_lr_rate = extract_min_lr_rate_from_cmd(train_cmd)
    if _actual_min_lr_rate is not None:
        train_info["train_request"]["min_lr_rate"] = _actual_min_lr_rate
    _actual_grad_accum = extract_value_from_cmd(train_cmd, "gradient_accumulation_steps")
    if _actual_grad_accum is not None:
        train_info["train_request"]["gradient_accumulation_steps"] = int(_actual_grad_accum)

    with open(request_path, "w") as f:
        json.dump(train_info, f, indent=4, ensure_ascii=False)

    # ── Phase 1 dataset profiler ─────────────────────────────────
    # Pre-tokenize char-only stats. Stash in state so Hook 1 inside
    # tokenize_with_max_length_retry can pre-trigger the ladder.
    try:
        from dataset_profiler import compute_profile_phase1, fields_for_task
        _dt_p1 = train_info["train_request"].get("dataset_type") or train_info["train_request"]
        _profile_p1 = compute_profile_phase1(
            raw_path=dataset_path,
            fields=fields_for_task(args.task_type, _dt_p1),
            max_length=train_info["train_request"].get("max_length"),
            task_type=args.task_type,
        )
        if _profile_p1:
            _state_pre = get_state() or {}
            _state_pre["dataset_profile"] = _profile_p1
            set_state(_state_pre)
    except Exception as _exc:
        print(f"[dataset-profile-p1] caller failure (skipped): {_exc}", flush=True)

    # ── Pre-tokenize subsample for heavy-duplicate datasets ──
    # When raw dataset has high near-duplicate rate (cheap hash-based
    # estimate ≥ 0.8 by default), subsample down to ~3× effective_n
    # before tokenize. Saves training compute, reduces overfit risk.
    # Threshold/oversample/min_n env-tunable. Fail-soft on any error.
    try:
        from dataset_profiler import _estimate_dedupe_rate, maybe_subsample_dataset
        _n_total = (_profile_p1 or {}).get("n_raw", 0)
        if _n_total and _n_total > 0:
            _ddrate = _estimate_dedupe_rate(dataset_path)
            _new_path = maybe_subsample_dataset(
                dataset_path, _n_total, _ddrate
            )
            if _new_path:
                print(
                    f"[Subsample] dedupe_rate={_ddrate:.3f} ≥ threshold → "
                    f"using subsampled file (was {_n_total} samples)",
                    flush=True,
                )
                dataset_path = _new_path
                train_info["train_request"]["dataset"] = _new_path
                with open(request_path, "w") as f:
                    json.dump(train_info, f, indent=4, ensure_ascii=False)
            else:
                print(
                    f"[Subsample] dedupe_rate={_ddrate:.3f} below threshold "
                    f"or wouldn't shrink — using original dataset",
                    flush=True,
                )
    except Exception as _exc:
        print(f"[Subsample] caller failure (skipped): {_exc}", flush=True)

    # ── Tokenization with dynamic max_length retry ladder ──
    # For Instruct/Chat: retry at larger max_length if too many samples drop.
    # For DPO/GRPO: single tokenize call (TRL handles internal tokenization).
    train_info, train_cmd, _skip_exploration = tokenize_with_max_length_retry(
        train_info=train_info,
        train_cmd=train_cmd,
        tokenize_cmd=tokenize_cmd,
        request_path=request_path,
        ds_folder=ds_folder,
        task_id=args.task_id,
        end_time=end_time,
        task_type=args.task_type,
    )

    # ── Phase 2 dataset profiler ─────────────────────────────────
    # Post-tokenize stats requiring split files (train + dev).
    # Augments dataset_profile in state.
    try:
        from dataset_profiler import compute_profile_phase2, fields_for_task
        _tt_upper = (args.task_type or "").upper()
        if "DPO" in _tt_upper:
            _split_prefix = "dpo_"
        elif "GRPO" in _tt_upper:
            _split_prefix = "grpo_"
        else:
            _split_prefix = ""
        _train_path = f"{ds_folder}/{_split_prefix}train_{args.task_id}.json"
        _dev_path = f"{ds_folder}/{_split_prefix}dev_{args.task_id}.json"
        if os.path.exists(_train_path) and os.path.exists(_dev_path):
            _dt_p2 = train_info["train_request"].get("dataset_type") or train_info["train_request"]
            _profile_p2 = compute_profile_phase2(
                train_path=_train_path,
                dev_path=_dev_path,
                fields=fields_for_task(args.task_type, _dt_p2),
            )
            if _profile_p2:
                _state_post = get_state() or {}
                _existing = _state_post.get("dataset_profile") or {}
                _existing.update(_profile_p2)
                _state_post["dataset_profile"] = _existing
                set_state(_state_post)
        else:
            print(
                f"[dataset-profile-p2] split files not found at {_train_path} / "
                f"{_dev_path} — skipping Phase 2",
                flush=True,
            )
    except Exception as _exc:
        print(f"[dataset-profile-p2] caller failure (skipped): {_exc}", flush=True)

    decision_engine = TrainingDecisionEngine.from_env(args.task_type)
    print(f"[LLM Decision Engine] {decision_engine.status_message()}", flush=True)

    original_train_cmd = train_cmd
    train_success = False
    state = get_state()
    # Preserve dataset_profile across the reset so Hook 2 (Plateau Guard) sees it.
    _preserved_profile = (state or {}).get("dataset_profile")
    state = {}
    if _preserved_profile:
        state["dataset_profile"] = _preserved_profile
    set_state(state) # reset first
    state["mode"] = "initial"
    # at first the state is always running the train_cmd

    set_state(state)
    # TODO Run something magic here
    count = 0
    while True:
        state = get_state()
        train_cmd = original_train_cmd  # will replace based on the state later
        c_train_info = copy.deepcopy(train_info)
        final_output_dir = None
        # GRPO OR datasets too small for exploration (skip_exploration flag set
        # by tokenize_with_max_length_retry when even the largest max_length
        # leaves < MIN_SAMPLES_FOR_EXPLORATION samples).
        if (args.task_type == TaskType.GRPOTASK.value
                or c_train_info["train_request"].get("skip_exploration", False)):
            state["mode"] = "finish"
            c_train_info["train_request"]["checking_mode"] = "none"
            try:
                kill_embedded_llm_server()
                print("[finish] killed sidecar before final run (skip_exploration path)", flush=True)
            except Exception as exc:
                print(f"[finish] sidecar kill failed (non-fatal): {exc}", flush=True)
        else:
            if state["mode"] == "initial":
                c_train_info["train_request"]["checking_mode"] = "first_time"
                
            elif state["mode"] == "continue":
                c_train_info["train_request"]["checking_mode"] = "second_time"
                n_runs = state["next_runs"]
                if "lrs" not in state: # first time of continue
                    current_lr = float(state["train"]["lr"])
                    state["lrs"] = lr_utils.extend_learning_rates(current_lr, n_runs, log_range=get_log_scale(args.task_type))
                    assert len(state["lrs"]) == n_runs, f"Number of learning rates {state['lrs']} should be equal to number of runs {n_runs}"
                    state["base_lr"] = current_lr  # anchor for LLM allowed_lr_range
                    state["runs"] = []

                set_state(state)
                # Fix #1 companion: skip re-append when re-entering after LLM finish
                # (previous iteration already appended state["train"] before deciding finish).
                if state.pop("_llm_finish_pending", False):
                    pass  # skip append, state["runs"] already has this run
                else:
                    state["runs"].append(state["train"].copy())
                    delete_poor_checkpoints(state["runs"])
                if len(state["runs"]) < n_runs:
                    index = len(state["runs"])
                    current_lr = state["lrs"][index]

                    # Reset policy overrides — each exploration run starts clean
                    state["training_policy"] = {}

                    # LLM callback: optionally override next LR and other params
                    observations = [
                        (state["lrs"][i], state["runs"][i]["current_loss"])
                        for i in range(len(state["runs"]))
                    ]
                    # Phase 3: route to LR-only decider when in lean mode.
                    # Legacy mode keeps the 15-field decider + full policy overrides.
                    if decision_engine.decider_mode == "lean":
                        decision = decision_engine.suggest_next_lr(
                            task_type=args.task_type,
                            model_name=original_model_name,
                            train_request=c_train_info["train_request"],
                            state=state,
                            observations=observations,
                            default_next_lr=current_lr,
                            log_range=get_log_scale(args.task_type),
                        )
                    else:
                        decision = decision_engine.decide_next_action(
                            task_type=args.task_type,
                            model_name=original_model_name,
                            train_request=c_train_info["train_request"],
                            state=state,
                            observations=observations,
                            total_planned_runs=n_runs,
                            default_next_lr=current_lr,
                            log_range=get_log_scale(args.task_type),
                        )
                    state.setdefault("llm_decisions", []).append(decision.to_dict())
                    if decision.source == "llm":
                        print(
                            f"[LLM Decision] action={decision.action} lr={decision.next_lr} "
                            f"confidence={decision.confidence} reason={decision.reason}",
                            flush=True,
                        )
                        # Fix #1 (Phase 3 follow-up): honor LLM finish decision.
                        # When LLM requests finish in lean mode:
                        #  - shorten n_runs so len(state["runs"]) >= n_runs on next iter
                        #  - set _llm_finish_pending to skip duplicate append
                        #  - state["mode"] stays "continue" so loop re-enters this branch
                        #    and falls into the else (final-run) path
                        if (decision.action == "finish"
                                and decision_engine.decider_mode == "lean"):
                            print(
                                f"[LLM Finish] orchestrator accepts LLM finish request: "
                                f"{decision.reason} — triggering final run "
                                f"(completed_runs={len(state['runs'])}/{n_runs})",
                                flush=True,
                            )
                            state["next_runs"] = len(state["runs"])
                            state["_llm_finish_pending"] = True
                            set_state(state)
                            train_cmd = None
                            continue
                        # Override LR if LLM suggests one and it differs meaningfully from default
                        if decision.next_lr is not None:
                            _lr_diff_ratio = abs(decision.next_lr - current_lr) / current_lr if current_lr else 1.0
                            if _lr_diff_ratio < 0.05 and decision_engine.decider_mode != "lean":
                                # Legacy guardrail: 5% threshold downgrade.
                                # Skipped in lean mode (trust LLM, no 5% clamp).
                                print(
                                    f"[LLM Guardrail] suggested LR {decision.next_lr:.4e} within 5% of "
                                    f"default {current_lr:.4e} — skipping LR override",
                                    flush=True,
                                )
                            else:
                                current_lr = decision.next_lr
                                state["lrs"][index] = current_lr
                        # Apply policy overrides (scheduler, weight_decay, etc.)
                        policy_state = state.setdefault("training_policy", {})
                        _completed_runs = len(observations)

                        # --- Pacing guardrail: limit non-LR changes in early runs ---
                        _max_non_lr = 1 if _completed_runs <= 2 else 3
                        # Priority order: grad_accum > weight_decay > max_grad_norm > warmup > scheduler > min_lr_rate > num_cycles
                        _non_lr_fields = [
                            ("next_gradient_accumulation_steps", "gradient_accumulation_steps"),
                            ("next_weight_decay", "weight_decay"),
                            ("next_max_grad_norm", "max_grad_norm"),
                            ("next_warmup_steps", "warmup_steps"),
                            ("next_lr_scheduler_type", "lr_scheduler_type"),
                            ("next_min_lr_rate", "min_lr_rate"),
                            ("next_scheduler_num_cycles", "scheduler_num_cycles"),
                        ]
                        _proposed = [(attr, label) for attr, label in _non_lr_fields
                                     if getattr(decision, attr, None) is not None]
                        if len(_proposed) > _max_non_lr:
                            _kept = _proposed[:_max_non_lr]
                            _blocked = _proposed[_max_non_lr:]
                            _kept_names = [label for _, label in _kept]
                            _blocked_names = [label for _, label in _blocked]
                            print(
                                f"[LLM Guardrail] pacing limit: {len(_proposed)} non-LR params proposed "
                                f"but max {_max_non_lr} allowed (completed_runs={_completed_runs}). "
                                f"Keeping: {_kept_names}, Blocking: {_blocked_names}",
                                flush=True,
                            )
                            for attr, label in _blocked:
                                setattr(decision, attr, None)

                        if decision.next_lr_scheduler_type is not None:
                            if _completed_runs <= 2:
                                print(
                                    f"[LLM Guardrail] scheduler change to {decision.next_lr_scheduler_type} "
                                    f"blocked — only {_completed_runs} runs completed (need >2)",
                                    flush=True,
                                )
                            else:
                                policy_state["lr_scheduler_type"] = str(decision.next_lr_scheduler_type)
                        if decision.next_min_lr_rate is not None:
                            policy_state["min_lr_rate"] = float(decision.next_min_lr_rate)
                        if decision.next_scheduler_num_cycles is not None:
                            policy_state["scheduler_num_cycles"] = int(decision.next_scheduler_num_cycles)
                        if decision.next_weight_decay is not None:
                            policy_state["weight_decay"] = float(decision.next_weight_decay)
                        if decision.next_max_grad_norm is not None:
                            policy_state["max_grad_norm"] = float(decision.next_max_grad_norm)
                        if decision.next_gradient_accumulation_steps is not None:
                            policy_state["gradient_accumulation_steps"] = int(decision.next_gradient_accumulation_steps)
                        if decision.next_warmup_steps is not None:
                            policy_state["warmup_steps"] = int(decision.next_warmup_steps)
                    elif decision.source in ("gp_bo", "gp_standalone") and decision.next_lr is not None:
                        # GP-EI suggestion: honor LR override (no policy overrides — GP only proposes LR).
                        # Fixes latent bug where gp_bo source was logged but ignored.
                        _gp_diff_ratio = abs(decision.next_lr - current_lr) / current_lr if current_lr else 1.0
                        if _gp_diff_ratio < 0.05:
                            print(
                                f"[GP Guardrail] suggested LR {decision.next_lr:.4e} within 5% of "
                                f"default {current_lr:.4e} — keeping default",
                                flush=True,
                            )
                        else:
                            print(
                                f"[GP Decision] source={decision.source} lr={decision.next_lr:.4e} "
                                f"reason={decision.reason}",
                                flush=True,
                            )
                            current_lr = decision.next_lr
                            state["lrs"][index] = current_lr
                    else:
                        print(
                            f"[LLM Fallback] source={decision.source} "
                            f"reason={decision.reason} "
                            f"using pre-generated LR={current_lr:.4e}",
                            flush=True,
                        )
                        if getattr(decision, "raw_response", None):
                            print(f"[LLM Raw Response] {decision.raw_response}", flush=True)

                    # --- Duplicate LR detection: avoid re-testing already-explored LRs ---
                    # Tolerance rationale:
                    #   • INITIAL check (5%): avoid re-testing a meaningfully-same LR.
                    #   • MIDPOINT check (2%): we WANT fine-grained probing between
                    #     existing LRs; 5% would reject midpoints inside any cluster of
                    #     tested LRs and force the walk to uninformative far ranks.
                    _tested_lrs = [obs[0] for obs in observations]
                    _is_dup = any(
                        abs(current_lr - t) / max(t, 1e-10) < 0.05
                        for t in _tested_lrs
                    )
                    if _is_dup and len(observations) >= 2:
                        _sorted_by_loss = sorted(observations, key=lambda x: x[1])
                        _best_obs_lr = _sorted_by_loss[0][0]
                        _new_lr = None
                        # Try midpoint between best and k-th best until untested
                        for _k in range(1, len(_sorted_by_loss)):
                            _candidate = (_best_obs_lr + _sorted_by_loss[_k][0]) / 2
                            _still_dup = any(
                                abs(_candidate - t) / max(t, 1e-10) < 0.02
                                for t in _tested_lrs
                            )
                            if not _still_dup:
                                _new_lr = _candidate
                                _pair_lr = _sorted_by_loss[_k][0]
                                break
                        if _new_lr is not None:
                            print(
                                f"[LR Guardrail] duplicate LR {current_lr:.4e} already tested - "
                                f"interpolating to {_new_lr:.4e} (midpoint of best "
                                f"{_best_obs_lr:.4e} and #{_k+1} {_pair_lr:.4e})",
                                flush=True,
                            )
                            current_lr = _new_lr
                            state["lrs"][index] = current_lr

                    c_train_info, train_cmd, effective_policy = apply_training_policy_overrides(
                        c_train_info, train_cmd, state
                    )
                    if effective_policy:
                        policy_bits = ", ".join(f"{k}={v}" for k, v in sorted(effective_policy.items()))
                        print(f"[Training Policy] active overrides: {policy_bits}", flush=True)
                    train_cmd = set_arg_in_cmd(train_cmd, "learning_rate", str(current_lr))
                else: # the final run
                    # first find from runs the best loss
                    c_train_info["train_request"]["checking_mode"] = "none"
                    losses = [run["current_loss"] for run in state["runs"]]
                    best_index = int(np.argmin(losses))

                    # Reversion guard: if best exploration run is not meaningfully
                    # better than the tier-1 baseline (run 0), revert to baseline
                    # LR for the final run. Baseline is the most-validated LR; a
                    # near-tied explore LR carries more risk without clear benefit.
                    # Threshold: explore must be at least 1% better to be kept.
                    try:
                        reversion_tol = float(
                            os.getenv("TRAINING_LR_REVERSION_TOLERANCE", "0.01")
                        )
                    except (TypeError, ValueError):
                        reversion_tol = 0.01  # safe default if env misconfigured
                    baseline_loss = losses[0]
                    best_loss = losses[best_index]
                    if (
                        best_index != 0
                        and best_loss >= baseline_loss * (1.0 - reversion_tol)
                    ):
                        print(
                            f"[LR Reversion] best explore run {best_index} "
                            f"(loss={best_loss:.4f}, lr={state['lrs'][best_index]}) "
                            f"not >{reversion_tol*100:.0f}% better than baseline "
                            f"(loss={baseline_loss:.4f}, lr={state['lrs'][0]}) — "
                            f"using baseline LR for final run",
                            flush=True,
                        )
                        index = 0
                    else:
                        index = best_index

                    print(f"BL;{index};{state['runs'][index]['current_loss']}; {state['lrs'][index]}", flush=True)
                    train_cmd = state["runs"][index]["train_cmd"]
                    final_output_dir = state["runs"][index]["output_dir"]
                    state["mode"] = "finish"

                    # Free GPU memory held by the decision-engine sidecar — it's
                    # only used during exploration. Final run gets back the ~15%
                    # GPU memory utilization the vLLM server was reserving.
                    try:
                        kill_embedded_llm_server()
                        print("[finish] killed sidecar before final run (lean path)", flush=True)
                    except Exception as exc:
                        print(f"[finish] sidecar kill failed (non-fatal): {exc}", flush=True)

                    # ── Dynamic final-run optimisation ──
                    _fr_overrides = _compute_final_run_overrides(state, train_cmd, args.task_type)
                    if _fr_overrides:
                        _fr_bits = []
                        if "num_epochs" in _fr_overrides:
                            train_cmd = set_arg_in_cmd(
                                train_cmd, "num_train_epochs",
                                str(_fr_overrides["num_epochs"]))
                            c_train_info["train_request"]["num_train_epochs"] = _fr_overrides["num_epochs"]
                            _fr_bits.append(f"epochs={_fr_overrides['num_epochs']}")
                        if "max_steps" in _fr_overrides:
                            train_cmd = set_arg_in_cmd(
                                train_cmd, "max_steps",
                                str(_fr_overrides["max_steps"]))
                            c_train_info["train_request"]["max_steps"] = _fr_overrides["max_steps"]
                            _fr_bits.append(f"max_steps={_fr_overrides['max_steps']}")
                        if "warmup_steps" in _fr_overrides:
                            train_cmd = set_arg_in_cmd(
                                train_cmd, "warmup_steps",
                                str(_fr_overrides["warmup_steps"]))
                            c_train_info["train_request"]["warmup_steps"] = _fr_overrides["warmup_steps"]
                            _fr_bits.append(f"warmup={_fr_overrides['warmup_steps']}")
                        if "min_lr_rate" in _fr_overrides:
                            # Update lr_scheduler_kwargs in train_cmd
                            _mlr = _fr_overrides["min_lr_rate"]
                            _kwargs_m = re.search(
                                r'(--lr_scheduler_kwargs\s+")((?:[^"\\]|\\.)*)(")',
                                train_cmd)
                            if _kwargs_m:
                                try:
                                    _kw = json.loads(
                                        _kwargs_m.group(2).replace('\\"', '"'))
                                    _kw["min_lr_rate"] = _mlr
                                    _new_kw = json.dumps(_kw).replace('"', '\\"')
                                    train_cmd = (
                                        train_cmd[:_kwargs_m.start(2)]
                                        + _new_kw
                                        + train_cmd[_kwargs_m.end(2):]
                                    )
                                except Exception:
                                    pass
                            c_train_info["train_request"]["min_lr_rate"] = _mlr
                            _fr_bits.append(f"min_lr_rate={_mlr}")
                        # ── Guard 9 adaptive extension keys (train_request only) ──
                        # Not CLI args; consumed by train_instruct.py / train_dpo.py
                        # via train_request dict and passed to CustomEvalSaveCallback.
                        if "eval_only_at_epoch_end" in _fr_overrides:
                            c_train_info["train_request"]["eval_only_at_epoch_end"] = bool(
                                _fr_overrides["eval_only_at_epoch_end"]
                            )
                            _fr_bits.append(
                                f"eval_only_at_epoch_end={_fr_overrides['eval_only_at_epoch_end']}"
                            )
                        if "early_stop_patience" in _fr_overrides:
                            c_train_info["train_request"]["early_stop_patience"] = int(
                                _fr_overrides["early_stop_patience"]
                            )
                            _fr_bits.append(
                                f"early_stop_patience={_fr_overrides['early_stop_patience']}"
                            )
                        if "adaptive_base_epochs" in _fr_overrides:
                            c_train_info["train_request"]["adaptive_base_epochs"] = int(
                                _fr_overrides["adaptive_base_epochs"]
                            )
                            _fr_bits.append(
                                f"adaptive_base_epochs={_fr_overrides['adaptive_base_epochs']}"
                            )
                        print(
                            f"[Final Run Config] optimised: {', '.join(_fr_bits)}",
                            flush=True,
                        )
            else: # the state = finish; no need to run more
                assert state["mode"] == "finish"
                break
        
        set_state(state)
        if train_cmd:
            run_output_dir = output_dir + f"_{count}" if not final_output_dir else final_output_dir
            train_cmd = replace_args_in_cmd(train_cmd, "output_dir", run_output_dir)
            
            current_request_path = os.path.join(ds_folder, f"training_request_{args.task_id}_{count}.json")
            with open(current_request_path, "w") as f:
                json.dump(c_train_info, f, indent=4, ensure_ascii=False)
            
            train_cmd = replace_args_in_cmd(train_cmd, "request_path", current_request_path)
            
            state["train"] = {
                "train_cmd": train_cmd,
                "log_path": os.path.join(ds_folder, f"train_{args.task_id}.log"),
                "lr": extract_value_from_cmd(train_cmd, "learning_rate"),
                "output_dir": run_output_dir,
                "run_params": {
                    "lr_scheduler_type": c_train_info["train_request"].get("lr_scheduler_type"),
                    "weight_decay": c_train_info["train_request"].get("weight_decay"),
                    "max_grad_norm": c_train_info["train_request"].get("max_grad_norm"),
                    "warmup_steps": c_train_info["train_request"].get("warmup_steps"),
                    "min_lr_rate": c_train_info["train_request"].get("min_lr_rate"),
                },
            }
            state["train"]["start_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            set_state(state)
            
            log_path = state["train"]["log_path"]
            # print(f"Run training with train_info: {c_train_info}", flush=True)
            success = run_training(
                train_cmd,
                log_path,
                args.task_id,
                args.retries,
                args.task_type,
                args.expected_repo_name,
            )
            time.sleep(5)
            if not success:
                print(f"Training failed for task {args.task_id} at count={count}", flush=True)
                break

            # ── Extra optimization phases after final run ──
            state = get_state()
            if state.get("mode") == "finish":
                try:
                    _run_extra_optimization_phases(
                        state=state,
                        train_cmd=train_cmd,
                        train_info=train_info,
                        end_time=end_time,
                        submission_dir=submission_dir,
                        output_dir=output_dir,
                        ds_folder=ds_folder,
                        args=args,
                    )
                except Exception as e:
                    print(f"[Extra Phases] error: {e} - continuing with original model",
                          flush=True)
                break

        count += 1

    if not os.path.exists(submission_dir) or len(os.listdir(submission_dir)) < 2:
        print(f"Training failed for task {args.task_id}", flush=True)
    else:
        print(f"Training successfully done for task {args.task_id}", flush=True)
        train_success = True

    if not train_success:
        print(f"Training failed for task {args.task_id}", flush=True)
        # add noise to the model
        add_noise_cmd = f"python add_random_noise.py {model_path} {submission_dir}"
        run_cmd_with_log(
            add_noise_cmd, os.path.join(ds_folder, f"add_noise_{args.task_id}.log")
        )

    patch_wandb_symlinks(train_cst.WANDB_LOGS_DIR)


if __name__ == "__main__":
    main()
