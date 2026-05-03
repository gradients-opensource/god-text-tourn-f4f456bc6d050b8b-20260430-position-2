"""Dataset profiler — pure-text analysis of training data.

Two-phase entrypoints:
  Phase 1: compute_profile_phase1(raw_path, ...)  — pre-tokenize, char stats
  Phase 2: compute_profile_phase2(train_path, dev_path, ...) — post-tokenize, overlap

Two policy hooks (pure functions):
  maybe_pretrigger_ladder(stages, profile) — Hook 1 for max_length ladder
  maybe_get_plateau_override(profile)      — Hook 2 for Plateau Guard

Designed to fail-soft: any exception returns empty dict / None override,
caller falls back to existing behavior. Pure-additive contract.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple


def _parse_bool(value, default: bool = True) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def fields_for_task(
    task_type: Optional[str], dataset_type: Dict[str, Any]
) -> Dict[str, Optional[str]]:
    """Map a task_type + dataset_type schema to profiler-internal field keys.

    DPO mapping: prompt→instruct, rejected→input, chosen→output (matches
    `_estimate_truncation_rate`'s DPO worst-case forward). GRPO has no
    response field — only prompt is profiled. Default (instruct/chat):
    field_instruction/input/output.
    """
    dt = dataset_type or {}
    tt = (task_type or "").upper()
    if "DPO" in tt:
        return {
            "instruct": dt.get("field_prompt"),
            "input":    dt.get("field_rejected"),
            "output":   dt.get("field_chosen"),
        }
    if "GRPO" in tt:
        return {
            "instruct": dt.get("field_prompt"),
            "input":    None,
            "output":   None,
        }
    return {
        "instruct": dt.get("field_instruction"),
        "input":    dt.get("field_input"),
        "output":   dt.get("field_output"),
    }


def _quantiles(xs: List[int], qs: List[float]) -> List[int]:
    """Return ordered quantile values from xs at fractions qs.

    Empty list returns zeros. Non-interpolating: picks the floor index of
    each quantile (q*len), clamped to len-1.
    """
    if not xs:
        return [0] * len(qs)
    xs_sorted = sorted(xs)
    return [xs_sorted[min(int(q * len(xs_sorted)), len(xs_sorted) - 1)] for q in qs]


# Unicode script ranges (mirrors cross_lingual_detector.py).
SCRIPT_RANGES: List[Tuple[str, int, int]] = [
    ("latin",      0x0020, 0x024F),
    ("cyrillic",   0x0400, 0x04FF),
    ("greek",      0x0370, 0x03FF),
    ("arabic",     0x0600, 0x06FF),
    ("hebrew",     0x0590, 0x05FF),
    ("thai",       0x0E00, 0x0E7F),
    ("devanagari", 0x0900, 0x097F),
    ("chinese",    0x4E00, 0x9FFF),
    ("hiragana",   0x3040, 0x309F),
    ("katakana",   0x30A0, 0x30FF),
    ("hangul",     0xAC00, 0xD7AF),
]


def _dominant_script(s: str, max_chars: int = 2000) -> str:
    """Return name of the Unicode script that dominates non-whitespace chars.

    Returns 'unknown' if input is empty or contains only whitespace/control.
    Returns 'other' (via SCRIPT_RANGES miss) for symbols, emojis, etc.
    """
    if not s:
        return "unknown"
    counts: Counter = Counter()
    for ch in s[:max_chars]:
        if ch.isspace() or ord(ch) < 0x20:
            continue
        cp = ord(ch)
        classified = False
        for name, lo, hi in SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[name] += 1
                classified = True
                break
        if not classified:
            counts["other"] += 1
    return counts.most_common(1)[0][0] if counts else "unknown"


# Char-to-token ratio estimates per dominant script. Rough — calibrated
# only at the order-of-magnitude level. Used for truncation estimation
# when no tokenizer is loaded. Keep this conservative (over-estimate
# tokens) so truncation rate doesn't under-trigger the ladder.
LANG_RATIO: Dict[str, float] = {
    "latin":      0.25,
    "cyrillic":   0.33,
    "arabic":     0.33,
    "devanagari": 0.33,
    "hebrew":     0.33,
    "greek":      0.33,
    "thai":       0.5,
    "chinese":    0.5,
    "hiragana":   0.5,
    "katakana":   0.5,
    "hangul":     0.5,
    "other":      0.4,
}


def _gather_field_stats(
    data: List[Dict[str, Any]], field: str
) -> Tuple[List[int], Counter]:
    """Return (char_lengths, script_counter) for the given field across data.

    None values and missing fields are skipped silently.
    """
    lens: List[int] = []
    scripts: Counter = Counter()
    if not field:
        return lens, scripts
    for item in data:
        v = item.get(field)
        if v is None:
            continue
        s = str(v)
        lens.append(len(s))
        if s:
            scripts[_dominant_script(s)] += 1
    return lens, scripts


def _estimate_truncation_rate(
    data: List[Dict[str, Any]],
    fields: Dict[str, str],
    max_length: int,
    lang_ratio: float,
    task_type: Optional[str] = None,
) -> float:
    """Fraction of samples where total estimated tokens exceed max_length.

    For instruct/GRPO: token estimate = sum(len(field)) × lang_ratio across
    all active fields (single forward concatenation).

    For DPO: training is on (prompt+chosen) and (prompt+rejected) separately,
    so the worst-case forward is max(prompt+chosen, prompt+rejected). Mapping
    convention here matches profile_all_tournament_datasets.py:
      fields["instruct"] = field_prompt
      fields["input"]    = field_rejected
      fields["output"]   = field_chosen

    Returns 0.0 for empty data, missing max_length, or any error.
    """
    if not data or max_length is None or max_length <= 0:
        return 0.0

    is_dpo = bool(task_type) and "dpo" in str(task_type).lower()

    over = 0
    for item in data:
        if is_dpo:
            prompt_chars = len(str(item.get(fields.get("instruct"), "") or ""))
            rejected_chars = len(str(item.get(fields.get("input"), "") or ""))
            chosen_chars = len(str(item.get(fields.get("output"), "") or ""))
            total_chars = max(prompt_chars + chosen_chars, prompt_chars + rejected_chars)
        else:
            total_chars = 0
            for f in fields.values():
                if not f:
                    continue
                v = item.get(f)
                if v is not None:
                    total_chars += len(str(v))
        if total_chars * lang_ratio > max_length:
            over += 1
    return over / len(data)


def _log_block(prefix: str, lines: List[str]) -> None:
    """Print a [prefix] block, one line per entry. flush=True for streaming."""
    for line in lines:
        print(f"[{prefix}] {line}", flush=True)


def compute_profile_phase1(
    *,
    raw_path: str,
    fields: Dict[str, Optional[str]],
    max_length: Optional[int],
    task_type: str,
) -> Dict[str, Any]:
    """Phase 1: pre-tokenize char-only stats from raw dataset.

    Cheap (~1s on 17k samples). Run BEFORE tokenize_with_max_length_retry
    so Hook 1 can pre-trigger the ladder based on est_truncation_rate.

    Returns a dict (possibly empty on failure / disabled). Never raises.
    """
    if not _parse_bool(os.getenv("TRAINING_PROFILER_ENABLED"), default=True):
        return {}
    t0 = time.time()
    try:
        with open(raw_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return {}
        n_raw = len(data)

        # Sampling cap: for very large datasets, working set is bounded to keep
        # Phase 1 runtime < ~30s. Random subsample with fixed seed=42 for
        # reproducibility. n_raw still reports the FULL dataset size; only the
        # stat computations use the sample.
        try:
            sample_cap = int(
                os.getenv("TRAINING_PROFILER_PHASE1_SAMPLE_CAP", "50000")
            )
        except (TypeError, ValueError):
            sample_cap = 50000
        if sample_cap > 0 and n_raw > sample_cap:
            rng = random.Random(42)
            working = rng.sample(data, sample_cap)
            sampled = True
        else:
            working = data
            sampled = False

        active_fields: Dict[str, str] = {k: v for k, v in fields.items() if v}

        char_len: Dict[str, Dict[str, int]] = {}
        script: Dict[str, str] = {}
        sample0_preview: Dict[str, str] = {}
        all_scripts: Counter = Counter()

        for label, fname in active_fields.items():
            lens, scripts = _gather_field_stats(working, fname)
            qs = _quantiles(lens, [0.5, 0.95, 0.99, 1.0])
            char_len[label] = {
                "p50": qs[0], "p95": qs[1], "p99": qs[2], "max": qs[3],
            }
            if scripts:
                script[label] = scripts.most_common(1)[0][0]
                all_scripts.update(scripts)
            if working and isinstance(working[0], dict):
                v = working[0].get(fname)
                if v is not None:
                    sample0_preview[label] = str(v)[:120]

        overall_script = (
            all_scripts.most_common(1)[0][0] if all_scripts else "latin"
        )
        lang_ratio = LANG_RATIO.get(overall_script, LANG_RATIO["other"])

        est_token_p99 = {
            label: int(stats["p99"] * lang_ratio)
            for label, stats in char_len.items()
        }

        if max_length and max_length > 0:
            est_truncation_rate = _estimate_truncation_rate(
                working, active_fields, max_length, lang_ratio, task_type=task_type
            )
            max_length_at_estimate: Optional[int] = max_length
        else:
            est_truncation_rate = 0.0
            max_length_at_estimate = None

        runtime = round(time.time() - t0, 3)

        result: Dict[str, Any] = {
            "task_type": task_type,
            "n_raw": n_raw,
            "n_sampled": len(working) if sampled else n_raw,
            "char_len": char_len,
            "script": script,
            "overall_script": overall_script,
            "lang_ratio": lang_ratio,
            "est_token_p99": est_token_p99,
            "est_truncation_rate": round(est_truncation_rate, 4),
            "max_length_at_estimate": max_length_at_estimate,
            "sample0_preview": sample0_preview,
            "phase1_runtime_s": runtime,
        }

        # Log block
        sampled_note = f" (sampled {len(working)})" if sampled else ""
        lines = [f"task_type={task_type} n_raw={n_raw}{sampled_note}"]
        for label, stats in char_len.items():
            lines.append(
                f"char_len.{label}: p50={stats['p50']} p95={stats['p95']} "
                f"p99={stats['p99']} max={stats['max']}"
            )
        if est_token_p99:
            lines.append(
                "est_token_p99: "
                + " ".join(f"{k}={v}" for k, v in est_token_p99.items())
                + (f" (max_length={max_length})" if max_length else "")
            )
        lines.append(
            f"est_truncation_rate={result['est_truncation_rate']:.3f} "
            f"(at max_length={max_length_at_estimate})"
        )
        for label, sname in script.items():
            lines.append(f"script.{label}={sname}")
        lines.append(
            f"overall_script={overall_script} lang_ratio={lang_ratio}"
        )
        lines.append(f"runtime={runtime}s")
        lines.append("-- end --")
        _log_block("dataset-profile-p1", lines)
        return result
    except Exception as exc:
        print(
            f"[dataset-profile-p1] ERROR (skipped): {type(exc).__name__}: {exc}",
            flush=True,
        )
        return {}


def maybe_pretrigger_ladder(
    stages: List[int],
    profile: Dict[str, Any],
    threshold: Optional[float] = None,
) -> List[int]:
    """Hook 1: Drop stages[0] from the ladder when estimated truncation
    at that max_length is high. Pure function for testability.

    Returns:
      stages unchanged if:
        - TRAINING_PROFILER_TRUNCATION_PRETRIG=0
        - profile is empty / missing fields
        - len(stages) <= 1
        - profile estimate was computed at a different max_length
        - rate <= threshold

    Otherwise returns stages[1:].
    """
    if not _parse_bool(
        os.getenv("TRAINING_PROFILER_TRUNCATION_PRETRIG"), default=True
    ):
        return stages
    if not stages or len(stages) <= 1 or not profile:
        return stages

    if threshold is None:
        try:
            threshold = float(
                os.getenv("TRAINING_PROFILER_TRUNCATION_THRESHOLD", "0.30")
            )
        except (TypeError, ValueError):
            threshold = 0.30

    rate = profile.get("est_truncation_rate", 0.0)
    estimate_at = profile.get("max_length_at_estimate")
    if estimate_at != stages[0]:
        return stages

    if rate > threshold:
        new_stages = stages[1:]
        print(
            f"[dataset-profile-p1] Hook 1 PRETRIGGER: est_truncation={rate:.3f} "
            f"> {threshold:.3f} at max_length={stages[0]}; "
            f"advancing ladder to start at {new_stages[0]}",
            flush=True,
        )
        return new_stages

    return stages


DEFAULT_PROFILER_SAMPLE_LIMIT = 200

# Heuristic patterns
COT_KEYWORDS: Tuple[str, ...] = (
    "step by step", "let's think", "<think>", "reasoning:", "step 1",
)
MATH_PATTERN = re.compile(r"\d+\s*[+\-*/=]\s*\d+|\\frac|\\sum")
CODE_KEYWORDS: Tuple[str, ...] = ("def ", "function ", "import ", "```")


def _io_jaccard_stats(
    data: List[Dict[str, Any]],
    inst_field: str,
    out_field: str,
    sample_limit: int,
) -> Dict[str, float]:
    """Token-set Jaccard between instruct and output fields, sampled.

    Returns dict with p50/p95/mean keys, or empty dict on no usable data.
    Sampling uses fixed seed 42 for reproducibility.
    """
    if not data or not inst_field or not out_field:
        return {}
    if len(data) > sample_limit:
        rng = random.Random(42)
        sampled = rng.sample(data, sample_limit)
    else:
        sampled = data

    jaccs: List[float] = []
    for item in sampled:
        inst = str(item.get(inst_field, ""))
        out = str(item.get(out_field, ""))
        if not inst or not out:
            continue
        it = set(re.findall(r"\w+", inst.lower()))
        ot = set(re.findall(r"\w+", out.lower()))
        union = it | ot
        if union:
            jaccs.append(len(it & ot) / len(union))
    if not jaccs:
        return {}
    qs = _quantiles([int(j * 1000) for j in jaccs], [0.5, 0.95])
    return {
        "p50": round(qs[0] / 1000, 4),
        "p95": round(qs[1] / 1000, 4),
        "mean": round(sum(jaccs) / len(jaccs), 4),
    }


def _heuristic_counts(
    data: List[Dict[str, Any]],
    fields: Dict[str, str],
) -> Dict[str, float]:
    """Fractions of samples matching CoT / Math / Code keyword patterns.

    Returns dict with {cot_ratio, math_ratio, code_ratio}, or empty on no data.
    """
    if not data:
        return {}
    n = len(data)
    cot = math_c = code = 0
    active = [f for f in fields.values() if f]
    for item in data:
        text = " ".join(str(item.get(f, "")).lower() for f in active)
        if any(kw in text for kw in COT_KEYWORDS):
            cot += 1
        if MATH_PATTERN.search(text):
            math_c += 1
        if any(kw in text for kw in CODE_KEYWORDS):
            code += 1
    return {
        "cot_ratio":  round(cot / n, 4),
        "math_ratio": round(math_c / n, 4),
        "code_ratio": round(code / n, 4),
    }


def _near_dup_ratio(
    data: List[Dict[str, Any]],
    inst_field: str,
    out_field: str,
) -> float:
    """Fraction of samples whose (instruct[:80], output[:80]) tuple appears
    more than once in the dataset.

    Cheap proxy for near-duplicate detection. Catches templated repetition
    and leakage; may miss sample-level paraphrase.
    """
    if not data or len(data) < 2:
        return 0.0
    counter: Counter = Counter()
    for item in data:
        inst = str(item.get(inst_field, ""))[:80] if inst_field else ""
        out = str(item.get(out_field, ""))[:80] if out_field else ""
        counter[(inst, out)] += 1
    dups = sum(c for c in counter.values() if c > 1)
    return round(dups / len(data), 4)


def _train_dev_jaccard(
    train_data: List[Dict[str, Any]],
    dev_data: List[Dict[str, Any]],
    fields: Dict[str, str],
    sample_limit: int,
) -> float:
    """Sampled token-set Jaccard between train and dev.

    Computes |train_tokens ∩ dev_tokens| / |train_tokens ∪ dev_tokens| over
    word tokens from up to sample_limit samples (fixed seed 42).
    """
    if not train_data or not dev_data:
        return 0.0
    rng = random.Random(42)
    t_n = min(sample_limit, len(train_data))
    d_n = min(sample_limit, len(dev_data))
    t_sample = rng.sample(train_data, t_n) if t_n < len(train_data) else train_data
    d_sample = rng.sample(dev_data, d_n) if d_n < len(dev_data) else dev_data

    active = [f for f in fields.values() if f]

    def tokens_of(item: Dict[str, Any]) -> set:
        text = " ".join(str(item.get(f, "")).lower() for f in active)
        return set(re.findall(r"\w+", text))

    train_tokens: set = set()
    for item in t_sample:
        train_tokens |= tokens_of(item)
    dev_tokens: set = set()
    for item in d_sample:
        dev_tokens |= tokens_of(item)
    union = train_tokens | dev_tokens
    if not union:
        return 0.0
    return round(len(train_tokens & dev_tokens) / len(union), 4)


def compute_profile_phase2(
    *,
    train_path: str,
    dev_path: str,
    fields: Dict[str, Optional[str]],
) -> Dict[str, Any]:
    """Phase 2: post-tokenize stats requiring split files (train + dev).

    Run AFTER tokenize_with_max_length_retry succeeds. Computes I/O Jaccard,
    keyword heuristics, near-dup ratio, and train-dev token overlap.

    Returns dict (possibly empty on failure / disabled). Never raises.
    """
    if not _parse_bool(os.getenv("TRAINING_PROFILER_ENABLED"), default=True):
        return {}
    t0 = time.time()
    try:
        with open(train_path, "r", encoding="utf-8") as f:
            train_data = json.load(f)
        with open(dev_path, "r", encoding="utf-8") as f:
            dev_data = json.load(f)
        if not isinstance(train_data, list) or not isinstance(dev_data, list):
            return {}

        active_fields: Dict[str, str] = {k: v for k, v in fields.items() if v}
        try:
            sample_limit = int(
                os.getenv("TRAINING_PROFILER_SAMPLE_LIMIT", DEFAULT_PROFILER_SAMPLE_LIMIT)
            )
        except (TypeError, ValueError):
            sample_limit = DEFAULT_PROFILER_SAMPLE_LIMIT

        # _near_dup_ratio and _heuristic_counts run on full train_data:
        # near_dup observations are sample-rate dependent (P(both in sample)
        # = rate^2), so subsampling underreports near-dup. These helpers
        # are O(n) with cheap ops (~1-3s on 200k samples). io_jaccard +
        # train_dev_jaccard sample internally via sample_limit (default 200).
        result: Dict[str, Any] = {
            "n_train": len(train_data),
            "n_dev": len(dev_data),
        }

        inst_field = active_fields.get("instruct")
        out_field = active_fields.get("output")

        if inst_field and out_field:
            io = _io_jaccard_stats(train_data, inst_field, out_field, sample_limit)
            if io:
                result["io_jaccard"] = io

        heur = _heuristic_counts(train_data, active_fields)
        if heur:
            result["heuristic"] = heur

        if inst_field:
            result["near_dup_ratio"] = _near_dup_ratio(
                train_data, inst_field, out_field or ""
            )

        result["train_dev_jaccard"] = _train_dev_jaccard(
            train_data, dev_data, active_fields, sample_limit
        )

        runtime = round(time.time() - t0, 3)
        result["phase2_runtime_s"] = runtime

        # Logging
        lines = [f"n_train={result['n_train']} n_dev={result['n_dev']}"]
        if "io_jaccard" in result:
            io = result["io_jaccard"]
            lines.append(
                f"io_jaccard: p50={io.get('p50', 0)} "
                f"p95={io.get('p95', 0)} mean={io.get('mean', 0)}"
            )
        if "heuristic" in result:
            h = result["heuristic"]
            lines.append(
                f"heuristic: cot={h.get('cot_ratio', 0):.3f} "
                f"math={h.get('math_ratio', 0):.3f} "
                f"code={h.get('code_ratio', 0):.3f}"
            )
        if "near_dup_ratio" in result:
            lines.append(f"near_dup_ratio={result['near_dup_ratio']}")
        if "train_dev_jaccard" in result:
            lines.append(f"train_dev_jaccard={result['train_dev_jaccard']}")
        lines.append(f"runtime={runtime}s")
        lines.append("-- end --")
        _log_block("dataset-profile-p2", lines)
        return result
    except Exception as exc:
        print(
            f"[dataset-profile-p2] ERROR (skipped): {type(exc).__name__}: {exc}",
            flush=True,
        )
        return {}


def maybe_get_plateau_override(
    profile: Dict[str, Any], task_type: Optional[str] = None
) -> Optional[float]:
    """Hook 2: Return tightened plateau_tolerance value (2× current env
    default) when near-dup ratio or train-dev overlap signals unreliable
    eval signal. Returns None when no override needed. Pure function.

    Restricted to instruct/chat task types — for GRPO/DPO, plateau
    tightening picks ckpts that maximize raw reward/loss but ignore the
    KL term that dominates validator scoring (see
    `hook2_grpo_regression.md`: GRPO 091116b6 -04 vs -03 regressed
    -0.156 due to Hook 2 picking higher-KL ckpt).

    Conditions for override:
      - TRAINING_PROFILER_PLATEAU_TIGHTEN != 0 (default on)
      - task_type ∈ {"InstructTextTask", "ChatTask", None} (None = legacy
        callers pre-patch; safer default = allow)
      - profile.near_dup_ratio > TRAINING_PROFILER_DUP_THRESHOLD (default 0.05)
        OR profile.train_dev_jaccard > TRAINING_PROFILER_OVERLAP_THRESHOLD (default 0.05)
    """
    if not _parse_bool(
        os.getenv("TRAINING_PROFILER_PLATEAU_TIGHTEN"), default=True
    ):
        return None
    if not profile:
        return None
    if task_type is not None:
        tt = str(task_type).upper()
        if "DPO" in tt or "GRPO" in tt:
            return None

    try:
        dup_threshold = float(
            os.getenv("TRAINING_PROFILER_DUP_THRESHOLD", "0.05")
        )
        overlap_threshold = float(
            os.getenv("TRAINING_PROFILER_OVERLAP_THRESHOLD", "0.05")
        )
        base_tolerance = float(
            os.getenv("TRAINING_PLATEAU_TOLERANCE", "0.02")
        )
    except (TypeError, ValueError):
        return None

    near_dup = profile.get("near_dup_ratio", 0.0) or 0.0
    overlap = profile.get("train_dev_jaccard", 0.0) or 0.0

    if near_dup > dup_threshold or overlap > overlap_threshold:
        return base_tolerance * 2.0
    return None


def _per_sample_tokens(
    profile: Dict[str, Any],
    task_type: Optional[str],
    max_length: Optional[int] = None,
) -> int:
    """Estimate worst-case token count per training sample from profile.

    Instruct/chat: min(sum of all field tokens, max_length) — single forward.
    DPO: min(prompt + max(chosen, rejected), max_length) × 2 — chosen and
         rejected each go through a forward pass with the prompt prepended,
         each forward capped at max_length by TRL's DPOTrainer tokenizer.
    GRPO: min(prompt, max_length) — prompt only (response sampled).

    `max_length` cap reflects the actual per-forward compute after the
    trainer truncates inputs. Without it, long-tail token estimates would
    over-state real compute and force unnecessarily small batches.

    Returns 0 if profile lacks `est_token_p99` (caller treats as no-op).
    """
    est = profile.get("est_token_p99") or {}
    if not isinstance(est, dict) or not est:
        return 0
    instruct = int(est.get("instruct") or 0)
    output = int(est.get("output") or 0)
    input_tok = int(est.get("input") or 0)
    tt = (task_type or "").upper()
    if "DPO" in tt:
        per_fwd = instruct + max(output, input_tok)
        if max_length and max_length > 0:
            per_fwd = min(per_fwd, max_length)
        return per_fwd * 2
    if "GRPO" in tt:
        per_fwd = instruct
        if max_length and max_length > 0:
            per_fwd = min(per_fwd, max_length)
        return per_fwd
    per_fwd = instruct + output + input_tok
    if max_length and max_length > 0:
        per_fwd = min(per_fwd, max_length)
    return per_fwd


def maybe_adjust_batch_for_tokens(
    per_device_batch: int,
    grad_accum: int,
    profile: Dict[str, Any],
    task_type: Optional[str] = None,
    max_length: Optional[int] = None,
    target_tokens: Optional[int] = None,
    min_per_device_batch: Optional[int] = None,
) -> Tuple[int, int]:
    """Trade `per_device_batch` for `grad_accum` to bound per-step token compute.

    When `est_token_p99 × per_device_batch > target_tokens`, reduces
    `per_device_batch` and proportionally increases `grad_accum` so that
    `effective_batch = per_device_batch × grad_accum × world_size` is
    preserved (or slightly increased due to integer rounding).

    `max_length` (when provided) caps per-forward tokens — required for
    accurate compute estimate when long samples are truncated by the
    tokenizer.

    Reduce-only — never increases per_device_batch. Fail-soft on missing
    profile or zero estimate.

    Default `target_tokens=24576` is calibrated as a SAFETY NET — fires
    only on extreme-token tasks (e.g. b38b474c-style instruct with both
    long inputs AND outputs), no-op on healthy production configs (DPO
    pd=12 max_length=1024 = 24576 tokens per device per forward boundary).

    Env knobs:
      - TRAINING_PROFILER_BATCH_TOKENS_ENABLED (default 1)
      - TRAINING_PROFILER_BATCH_TARGET_TOKENS (default 24576)
      - TRAINING_PROFILER_BATCH_MIN_PD       (default 1)
    """
    if not _parse_bool(
        os.environ.get("TRAINING_PROFILER_BATCH_TOKENS_ENABLED"), default=True
    ):
        return per_device_batch, grad_accum
    if not profile or per_device_batch <= 0 or grad_accum <= 0:
        return per_device_batch, grad_accum

    if target_tokens is None:
        try:
            target_tokens = int(
                os.environ.get("TRAINING_PROFILER_BATCH_TARGET_TOKENS", "24576")
            )
        except (TypeError, ValueError):
            target_tokens = 24576
    if min_per_device_batch is None:
        try:
            min_per_device_batch = int(
                os.environ.get("TRAINING_PROFILER_BATCH_MIN_PD", "1")
            )
        except (TypeError, ValueError):
            min_per_device_batch = 1

    per_sample = _per_sample_tokens(profile, task_type, max_length=max_length)
    if per_sample <= 0:
        return per_device_batch, grad_accum

    target_pd = max(min_per_device_batch, target_tokens // per_sample)
    if target_pd >= per_device_batch:
        return per_device_batch, grad_accum

    new_pd = target_pd
    # Preserve effective_batch via ceil; may slightly overshoot but never
    # under-shoots — convergence safety > exact equality.
    new_ga = max(1, math.ceil(per_device_batch * grad_accum / new_pd))
    return new_pd, new_ga


def grpo_proxy_score(
    rewards: List[float],
    kls: List[float],
    kl_coef: float = 0.5,
) -> Optional[float]:
    """Direct training-time mirror of validator's GRPO eval formula.

    Validator final score (docker_evaluation.py:192):
      eval_loss = normalized_reward − BETA_GRPO × kl_divergence
                = normalized_reward − 0.5 × kl_divergence

    Training-time proxy uses raw reward (no cross-repo normalization yet)
    and rolling-avg KL. Higher = better, mirrors validator semantics.

    Returns None when either window is empty (caller treats as "not ready").
    """
    if not rewards or not kls:
        return None
    return (sum(rewards) / len(rewards)) - kl_coef * (sum(kls) / len(kls))


def grpo_plateau_window(total_steps: int) -> Tuple[int, int]:
    """Compute (warmup_steps, patience_steps) scaled per total training steps.

    Option α (pure scaling): warmup = 15% of total, patience = 15% of
    post-warmup window. Floor at 50 to avoid degenerate windows on tiny
    runs. NO upper cap — long trainings get proportionally long windows.

    Rationale:
    - Fixed 500/500 default missed short-training tasks (e.g. 9347f710
      4-GPU GRPO with total_steps=284 < warmup=500 → Hook 3 dormant).
    - Scaling lets Hook 3 activate proportionally regardless of task
      length, while floor=50 prevents premature trigger on very short runs.

    Env overrides (per-component, takes precedence over scaling):
      - TRAINING_GRPO_PLATEAU_WARMUP_STEPS
      - TRAINING_GRPO_PLATEAU_PATIENCE_STEPS

    Examples:
      total_steps=284  → warmup=50  (floored), patience=50  (floored)
      total_steps=1000 → warmup=150, patience=127
      total_steps=4378 → warmup=656, patience=558
    """
    warmup_env = os.environ.get("TRAINING_GRPO_PLATEAU_WARMUP_STEPS")
    patience_env = os.environ.get("TRAINING_GRPO_PLATEAU_PATIENCE_STEPS")

    try:
        if warmup_env:
            warmup = max(1, int(warmup_env))
        else:
            warmup = max(50, int(total_steps * 0.15))
    except (TypeError, ValueError):
        warmup = max(50, int(total_steps * 0.15))

    try:
        if patience_env:
            patience = max(1, int(patience_env))
        else:
            patience = max(50, int((total_steps - warmup) * 0.15))
    except (TypeError, ValueError):
        patience = max(50, int((total_steps - warmup) * 0.15))

    return warmup, patience


def maybe_grpo_plateau_stop(
    current_step: int,
    current_proxy: Optional[float],
    best_proxy: Optional[float],
    best_step: int,
    *,
    warmup_steps: Optional[int] = None,
    patience_steps: Optional[int] = None,
    enabled: Optional[bool] = None,
) -> Tuple[Optional[float], int, bool]:
    """Hook 3: GRPO reward-based plateau early stop.

    Track `(reward − 0.5×KL)` rolling proxy across training. When proxy
    fails to improve for `patience_steps` after `warmup_steps`, signals
    early stop. Caller is responsible for triggering save+stop via TRL
    `TrainerControl`.

    Returns `(new_best_proxy, new_best_step, should_stop)`. Caller updates
    its tracked state from the first two returns.

    Env knobs (only consulted when corresponding arg is None):
      - TRAINING_GRPO_PLATEAU_ENABLED        (default 1)
      - TRAINING_GRPO_PLATEAU_WARMUP_STEPS   (default 500)
      - TRAINING_GRPO_PLATEAU_PATIENCE_STEPS (default 500)

    Fail-soft: returns (best_proxy, best_step, False) on missing proxy or
    pre-warmup steps.
    """
    if enabled is None:
        enabled = _parse_bool(
            os.environ.get("TRAINING_GRPO_PLATEAU_ENABLED"), default=True
        )
    if not enabled:
        return best_proxy, best_step, False

    if current_proxy is None:
        return best_proxy, best_step, False

    if warmup_steps is None:
        try:
            warmup_steps = int(
                os.environ.get("TRAINING_GRPO_PLATEAU_WARMUP_STEPS", "500")
            )
        except (TypeError, ValueError):
            warmup_steps = 500
    if patience_steps is None:
        try:
            patience_steps = int(
                os.environ.get("TRAINING_GRPO_PLATEAU_PATIENCE_STEPS", "500")
            )
        except (TypeError, ValueError):
            patience_steps = 500

    if current_step < warmup_steps:
        return best_proxy, best_step, False

    # First non-warmup observation seeds the best.
    if best_proxy is None or current_proxy > best_proxy:
        return current_proxy, current_step, False

    # Plateau check: best hasn't moved in `patience_steps`.
    if (current_step - best_step) > patience_steps:
        return best_proxy, best_step, True

    return best_proxy, best_step, False


# ── Cross-lingual LR multiplier ─────────────────────────────────────

LANG_HINTS: Dict[str, List[str]] = {
    "korean":   ["_ko-", "_ko_", "-ko-", "korean", "-kor-", "_kor"],
    "japanese": ["_ja-", "_ja_", "-ja-", "japanese", "-jpn-", "_jpn"],
    "chinese":  ["_zh-", "_zh_", "-zh-", "chinese", "-cn-"],
    "thai":     ["_th-", "_th_", "-th-", "thai", "-tha-"],
    "arabic":   ["_ar-", "_ar_", "-ar-", "arabic", "-ara-"],
    "russian":  ["vikhr", "saiga", "ruadapt", "russian", "_ru-", "_ru_"],
}


def detect_target_language(
    model_name: Optional[str], dataset_script: Optional[str]
) -> str:
    """Determine target language via model name hints + dataset script.

    Model name takes precedence — addresses cross-lingual mis-detection
    on code/math datasets where prompts are Latin even for non-Latin
    target models (e.g., llama2_ko-7b with Latin code prompts gets
    `dataset_script=latin` from char detection alone).

    Returns one of: "korean", "japanese", "chinese", "thai", "arabic",
    "russian", or falls back to dataset_script (typically "latin").
    """
    name = (model_name or "").lower()
    for lang, hints in LANG_HINTS.items():
        for h in hints:
            if h in name:
                return lang
    return (dataset_script or "latin")


def _quick_script_detect(dataset_path: str, sample_n: int = 200) -> str:
    """Inline cheap script detection — for use when full Phase 1 hasn't
    run yet (e.g., during config selection before LR is decided).

    Samples first text-bearing field from N random items, returns dominant
    script across them. Falls back to "latin" on any error.
    """
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or not data:
            return "latin"
        target = min(sample_n, len(data))
        sampled = (
            random.Random(42).sample(data, target)
            if len(data) > target
            else data
        )
        # Find text-bearing field (DPO/GRPO/instruct vary)
        text_field = None
        for f_name in (
            "instruct", "instruction", "prompt", "field_instruction",
            "input", "text", "question",
        ):
            if isinstance(sampled[0], dict) and f_name in sampled[0]:
                text_field = f_name
                break
        if not text_field:
            return "latin"
        all_scripts: Counter = Counter()
        for item in sampled:
            if not isinstance(item, dict):
                continue
            text = str(item.get(text_field, ""))[:500]
            if text:
                all_scripts[_dominant_script(text)] += 1
        if all_scripts:
            return all_scripts.most_common(1)[0][0]
        return "latin"
    except Exception:
        return "latin"


def lr_multiplier_for_profile(
    model_name: Optional[str],
    profile: Dict[str, Any],
    dataset_path: Optional[str] = None,
) -> float:
    """Return LR multiplier based on dataset+model profile.

    Currently applies cross-lingual penalty only:
    - Non-Latin target language → ×0.7 (configurable via env)
    - Otherwise → ×1.0

    Detection precedence:
    1. Model name hints (e.g., llama2_ko-7b → korean)
    2. Existing profile.overall_script (Phase 1 output)
    3. Quick inline scan on dataset_path (when Phase 1 hasn't run yet)
    4. Fall back to "latin" → no penalty

    Step 3 added because LR is decided in config selection BEFORE Phase 1
    populates state — so for tasks where target lang is only in data
    (not model name), the profile-based detection misses it. Quick scan
    fixes the gap with negligible cost (~10ms).

    Env: TRAINING_PROFILER_LR_CROSS_LINGUAL_MULT (default 0.7)
    """
    if not _parse_bool(
        os.environ.get("TRAINING_PROFILER_LR_MULT_ENABLED"), default=True
    ):
        return 1.0
    target_lang = detect_target_language(
        model_name, (profile or {}).get("overall_script")
    )
    # If still ambiguous (latin/unknown) AND we have a dataset path,
    # do an inline mini-detect. Helps tasks where script signal is in
    # data, not model name (e.g., 2dc6c46f Thai with phi-3-mini model).
    if target_lang in ("latin", "unknown") and dataset_path:
        target_lang = _quick_script_detect(dataset_path)

    if target_lang in ("latin", "unknown"):
        return 1.0
    try:
        return float(
            os.environ.get("TRAINING_PROFILER_LR_CROSS_LINGUAL_MULT", "0.7")
        )
    except (TypeError, ValueError):
        return 0.7


# ── Pre-tokenize subsample by dedupe rate ────────────────────────────

def _estimate_dedupe_rate(raw_path: str, sample_n: int = 0) -> float:
    """Pre-tokenize estimate that MIRRORS Phase 2's near_dup_ratio logic.

    Phase 2 (`_near_dup_ratio`) counts (inst[:80], out[:80]) tuples across
    ALL samples and returns fraction with count > 1. We do the SAME here.

    Default `sample_n=0` means scan FULL dataset for accuracy. Random
    sampling under-estimates when duplicate groups are spread across many
    unique tuples (e.g., DPO 110k with 92% near_dup_ratio: sampled 2000
    only catches ~12% in collision because dup groups don't co-occur in
    sample frequently). Full scan cost is ~500ms for 200k JSON — cheap.

    Tries common (input_field, output_field) pairs in order until both
    are found. Generic across instruct/DPO/GRPO/chat schemas.

    Returns 0.0 on any error or when no field pair matches.
    """
    try:
        with open(raw_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or len(data) < 2:
            return 0.0
        n_total = len(data)
        # sample_n=0 (default) → full scan. Otherwise random sample.
        if sample_n > 0 and sample_n < n_total:
            scan_data = random.Random(42).sample(data, sample_n)
        else:
            scan_data = data
        if not isinstance(scan_data[0], dict):
            return 0.0

        # Field-pair priority: try most specific first. Mirrors how
        # `fields_for_task` resolves schema for instruct/DPO/GRPO.
        FIELD_PAIRS = (
            ("instruct", "output"),       # instruct (most direct)
            ("instruction", "output"),
            ("instruction", "response"),
            ("prompt", "chosen"),         # DPO
            ("prompt", "output"),         # GRPO/some instruct
            ("prompt", "response"),
            ("question", "answer"),
            ("input", "output"),
            ("text", "label"),
        )
        inst_f = out_f = None
        keys = scan_data[0].keys()
        for cand_in, cand_out in FIELD_PAIRS:
            if cand_in in keys and cand_out in keys:
                inst_f, out_f = cand_in, cand_out
                break
        if inst_f is None:
            # Fallback: pair first text field with itself (input-only dedupe)
            for f_name in ("instruct", "prompt", "instruction", "input", "text"):
                if f_name in keys:
                    inst_f = out_f = f_name
                    break
        if inst_f is None:
            return 0.0

        counter: Counter = Counter()
        for item in scan_data:
            if not isinstance(item, dict):
                continue
            inst = str(item.get(inst_f, ""))[:80]
            out = str(item.get(out_f, ""))[:80]
            counter[(inst, out)] += 1
        dups = sum(c for c in counter.values() if c > 1)
        return max(0.0, min(1.0, dups / len(scan_data)))
    except Exception:
        return 0.0


def maybe_subsample_dataset(
    raw_path: str,
    n_total: int,
    dedupe_rate: float,
    *,
    threshold: Optional[float] = None,
    oversample: Optional[float] = None,
    min_n: Optional[int] = None,
) -> Optional[str]:
    """If dedupe_rate ≥ threshold, write subsampled dataset and return path.

    Subsample formula:
        effective_n = n_total × (1 − dedupe_rate)
        target_n = max(min_n, int(effective_n × oversample))
        target_n = min(target_n, n_total)         # never exceed input

    Returns the new path (with `_subsampled` suffix) when subsampling
    occurs, None when threshold not met or subsample wouldn't shrink.

    Env knobs:
      - TRAINING_PROFILER_SUBSAMPLE_ENABLED (default 1)
      - TRAINING_PROFILER_SUBSAMPLE_THRESHOLD (default 0.8)
      - TRAINING_PROFILER_SUBSAMPLE_OVERSAMPLE (default 3.0)
      - TRAINING_PROFILER_SUBSAMPLE_MIN_N (default 10000)
    """
    if not _parse_bool(
        os.environ.get("TRAINING_PROFILER_SUBSAMPLE_ENABLED"), default=True
    ):
        return None

    if threshold is None:
        try:
            threshold = float(
                os.environ.get("TRAINING_PROFILER_SUBSAMPLE_THRESHOLD", "0.8")
            )
        except (TypeError, ValueError):
            threshold = 0.8
    if oversample is None:
        try:
            oversample = float(
                os.environ.get("TRAINING_PROFILER_SUBSAMPLE_OVERSAMPLE", "3.0")
            )
        except (TypeError, ValueError):
            oversample = 3.0
    if min_n is None:
        try:
            min_n = int(
                os.environ.get("TRAINING_PROFILER_SUBSAMPLE_MIN_N", "10000")
            )
        except (TypeError, ValueError):
            min_n = 10000

    if dedupe_rate < threshold or n_total <= 0:
        return None

    effective_n = max(1, int(n_total * (1.0 - dedupe_rate)))
    target_n = max(min_n, int(effective_n * oversample))
    target_n = min(target_n, n_total)
    if target_n >= n_total:
        return None  # subsample wouldn't shrink

    try:
        with open(raw_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or len(data) != n_total:
            return None
        sampled = random.Random(42).sample(data, target_n)
        # Place subsampled file next to original; preserve extension
        base, dot, ext = raw_path.rpartition(".")
        out_path = f"{base}_subsampled.{ext}" if dot else f"{raw_path}_subsampled"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(sampled, f, ensure_ascii=False)
        return out_path
    except Exception:
        return None
