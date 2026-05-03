"""Scrape dataset-profiler signals + run outcome from a training log.

Usage:
    python scrape_profile_log.py /path/to/<expected_repo_name>.log [--json]

Emits a one-line summary table (default) or JSON (--json) with:
  task_id, repo, n_raw, n_train, n_dev, overall_script,
  est_truncation, train_dev_jaccard, near_dup_ratio, io_jaccard_mean,
  cot_ratio, math_ratio, code_ratio, hook1_fired, hook2_fired,
  best_step, best_eval_loss, exploration_best_step

Designed to be run on each completed log; output is appended to
logging/profile_correlation.tsv for cross-task analysis.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, Optional


def _grep(lines: list, pattern: str) -> list:
    rx = re.compile(pattern)
    return [ln for ln in lines if rx.search(ln)]


def _first_match(lines: list, pattern: str, group: int = 1) -> Optional[str]:
    rx = re.compile(pattern)
    for ln in lines:
        m = rx.search(ln)
        if m:
            return m.group(group)
    return None


def _last_match(lines: list, pattern: str, group: int = 1) -> Optional[str]:
    rx = re.compile(pattern)
    last = None
    for ln in lines:
        m = rx.search(ln)
        if m:
            last = m.group(group)
    return last


def _to_float(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _to_int(s: Optional[str]) -> Optional[int]:
    if s is None:
        return None
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def scrape(log_path: str) -> Dict[str, Any]:
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    repo = os.path.basename(log_path).replace(".log", "")
    task_id = _first_match(lines, r"task_id\s*[:=]\s*([0-9a-f-]{36})")
    if not task_id:
        # Fallback: extract short hex from repo name like "1gpu-instruct-2dc6c46f-06"
        m = re.search(r"[a-f0-9]{8}", repo)
        task_id = m.group(0) if m else None

    # Phase 1
    n_raw = _to_int(_first_match(lines, r"\[dataset-profile-p1\] task_type=\S+ n_raw=(\d+)"))
    overall_script = _first_match(lines, r"\[dataset-profile-p1\] overall_script=(\S+)")
    est_truncation = _to_float(_first_match(lines, r"\[dataset-profile-p1\] est_truncation_rate=([0-9.]+)"))
    char_p99_inst = _to_int(_first_match(lines, r"\[dataset-profile-p1\] char_len\.instruct: .*p99=(\d+)"))
    char_p99_out = _to_int(_first_match(lines, r"\[dataset-profile-p1\] char_len\.output: .*p99=(\d+)"))
    est_token_p99_inst = _to_int(_first_match(lines, r"est_token_p99: instruct=(\d+)"))

    # Phase 2
    n_train = _to_int(_first_match(lines, r"\[dataset-profile-p2\] n_train=(\d+)"))
    n_dev = _to_int(_first_match(lines, r"\[dataset-profile-p2\] n_train=\d+ n_dev=(\d+)"))
    io_jaccard_mean = _to_float(_first_match(lines, r"\[dataset-profile-p2\] io_jaccard: .*mean=([0-9.]+)"))
    near_dup_ratio = _to_float(_first_match(lines, r"\[dataset-profile-p2\] near_dup_ratio=([0-9.]+)"))
    train_dev_jaccard = _to_float(_first_match(lines, r"\[dataset-profile-p2\] train_dev_jaccard=([0-9.]+)"))
    cot = _to_float(_first_match(lines, r"heuristic: cot=([0-9.]+)"))
    math_r = _to_float(_first_match(lines, r"heuristic: cot=[0-9.]+ math=([0-9.]+)"))
    code = _to_float(_first_match(lines, r"heuristic: .*code=([0-9.]+)"))

    # Hooks
    hook1_lines = _grep(lines, r"Hook 1 PRETRIGGER")
    hook2_lines = _grep(lines, r"\[Plateau Guard\] tightening")
    hook1_fired = bool(hook1_lines)
    hook2_fired = bool(hook2_lines)
    hook2_old = _to_float(_first_match(hook2_lines, r"tolerance ([0-9.]+) -> [0-9.]+")) if hook2_fired else None
    hook2_new = _to_float(_first_match(hook2_lines, r"tolerance [0-9.]+ -> ([0-9.]+)")) if hook2_fired else None

    # Outcomes
    # Exploration eval (single eval at checking_step)
    exp_best_step = _to_int(_first_match(
        lines,
        r"Updating the best checkpoint info at step:\s*(\d+) with eval_loss",
    ))
    exp_best_loss = _to_float(_first_match(
        lines,
        r"Updating the best checkpoint info at step:\s*\d+ with eval_loss:\s*([0-9.]+)",
    ))
    # Best across all evals (last "Updating the best" in log)
    best_step = _to_int(_last_match(
        lines,
        r"Updating the best checkpoint info at step:\s*(\d+) with eval_loss",
    ))
    best_loss = _to_float(_last_match(
        lines,
        r"Updating the best checkpoint info at step:\s*\d+ with eval_loss:\s*([0-9.]+)",
    ))
    plateau_kept_earlier = bool(_grep(lines, r"plateau.*keeping earlier|below.*threshold.*keep"))

    # Final completion marker
    completed = bool(_grep(lines, r"Log saved to:|=== Log saved"))

    return {
        "repo": repo,
        "task_id": task_id,
        "n_raw": n_raw,
        "n_train": n_train,
        "n_dev": n_dev,
        "overall_script": overall_script,
        "char_len_instruct_p99": char_p99_inst,
        "char_len_output_p99": char_p99_out,
        "est_token_p99_instruct": est_token_p99_inst,
        "est_truncation_rate": est_truncation,
        "io_jaccard_mean": io_jaccard_mean,
        "near_dup_ratio": near_dup_ratio,
        "train_dev_jaccard": train_dev_jaccard,
        "cot_ratio": cot,
        "math_ratio": math_r,
        "code_ratio": code,
        "hook1_fired": hook1_fired,
        "hook2_fired": hook2_fired,
        "hook2_tolerance_old": hook2_old,
        "hook2_tolerance_new": hook2_new,
        "exploration_best_step": exp_best_step,
        "exploration_best_loss": exp_best_loss,
        "best_step": best_step,
        "best_loss": best_loss,
        "plateau_kept_earlier": plateau_kept_earlier,
        "run_completed": completed,
    }


def format_pretty(result: Dict[str, Any]) -> str:
    lines = [
        f"=== {result['repo']} ===",
        f"task_id={result['task_id']}",
        f"n_raw={result['n_raw']} n_train={result['n_train']} n_dev={result['n_dev']}",
        f"script={result['overall_script']} char_p99(inst/out)="
        f"{result['char_len_instruct_p99']}/{result['char_len_output_p99']} "
        f"est_truncation={result['est_truncation_rate']}",
        f"io_jaccard_mean={result['io_jaccard_mean']} "
        f"near_dup={result['near_dup_ratio']} "
        f"train_dev_jaccard={result['train_dev_jaccard']}",
        f"heuristic: cot={result['cot_ratio']} math={result['math_ratio']} "
        f"code={result['code_ratio']}",
        f"hook1_fired={result['hook1_fired']}  "
        f"hook2_fired={result['hook2_fired']}"
        + (f" ({result['hook2_tolerance_old']}->{result['hook2_tolerance_new']})"
           if result['hook2_fired'] else ""),
        f"exploration_best=step {result['exploration_best_step']} "
        f"loss={result['exploration_best_loss']}",
        f"final_best=step {result['best_step']} loss={result['best_loss']}  "
        f"plateau_kept_earlier={result['plateau_kept_earlier']}",
        f"run_completed={result['run_completed']}",
    ]
    return "\n".join(lines)


def append_tsv(result: Dict[str, Any], tsv_path: str) -> None:
    cols = [
        "repo", "task_id", "n_raw", "n_train", "n_dev", "overall_script",
        "char_len_instruct_p99", "char_len_output_p99", "est_token_p99_instruct",
        "est_truncation_rate", "io_jaccard_mean", "near_dup_ratio",
        "train_dev_jaccard", "cot_ratio", "math_ratio", "code_ratio",
        "hook1_fired", "hook2_fired", "hook2_tolerance_old", "hook2_tolerance_new",
        "exploration_best_step", "exploration_best_loss",
        "best_step", "best_loss", "plateau_kept_earlier", "run_completed",
    ]
    new_file = not os.path.exists(tsv_path)
    with open(tsv_path, "a", encoding="utf-8") as f:
        if new_file:
            f.write("\t".join(cols) + "\n")
        f.write("\t".join(str(result.get(c, "")) for c in cols) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log_path")
    p.add_argument("--json", action="store_true", help="emit JSON instead of pretty text")
    p.add_argument("--tsv", help="append result row to this TSV (auto-creates header)")
    args = p.parse_args()

    if not os.path.exists(args.log_path):
        print(f"error: log not found: {args.log_path}", file=sys.stderr)
        sys.exit(1)

    result = scrape(args.log_path)
    if args.tsv:
        append_tsv(result, args.tsv)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_pretty(result))


if __name__ == "__main__":
    main()
