"""Batch-profile all tournament datasets defined in testing/*.sh files.

Reads each <task>_<type>.sh, extracts the DATASET URL + DATASET_TYPE JSON,
downloads to /tmp/ds_<task_short>.json (cached), then runs Phase 1 (raw)
and Phase 2 (split-based) profilers per-task with task-appropriate fields.

Aggregates all results into logging/profile_correlation_all14.tsv.

Schema handling per task_type:
  instruct/chat: field_instruction, field_input, field_output
  dpo:           field_prompt + max(field_chosen, field_rejected) length stats
                 (jaccard between chosen vs rejected = useful proxy for DPO signal)
  grpo:          field_prompt only (no train/dev/output fields)

For Phase 2 (which normally needs post-tokenize train/dev), we mimic
tokenize_instruct's behavior: split first 200 samples as dev, rest as train.
Saves to a temp dir; cleaned up after.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_profiler import (
    compute_profile_phase1,
    compute_profile_phase2,
    maybe_pretrigger_ladder,
    maybe_get_plateau_override,
    fields_for_task as _profiler_fields_for_task,
)


TESTING_DIR = Path(__file__).resolve().parent.parent / "testing"
LOGGING_DIR = Path(__file__).resolve().parent.parent / "logging"
DS_CACHE_DIR = Path("/tmp")
TSV_PATH = LOGGING_DIR / "profile_correlation_all14.tsv"

# Task scripts in testing/ that follow <id>_<type>.sh pattern
TASK_SCRIPT_RE = re.compile(r"^([0-9a-f]{8})_(instruct|dpo|grpo)\.sh$")


def parse_script(path: Path) -> dict:
    """Extract DATASET URL, DATASET_TYPE JSON, MODEL, hours, suffix from a .sh script."""
    text = path.read_text()
    info: dict = {"script": path.name}

    m = TASK_SCRIPT_RE.match(path.name)
    if m:
        info["task_short"] = m.group(1)
        info["task_type_str"] = m.group(2)

    m = re.search(r'^TASK_ID="([^"]+)"', text, re.MULTILINE)
    if m:
        info["task_id"] = m.group(1)

    m = re.search(r'^MODEL="([^"]+)"', text, re.MULTILINE)
    if m:
        info["model"] = m.group(1)

    m = re.search(r'^DATASET="([^"]+)"', text, re.MULTILINE)
    if m:
        info["dataset_url"] = m.group(1)

    m = re.search(r"^DATASET_TYPE='(\{.+?\})'", text, re.MULTILINE | re.DOTALL)
    if m:
        try:
            info["dataset_type"] = json.loads(m.group(1))
        except json.JSONDecodeError:
            info["dataset_type"] = {}

    m = re.search(r"^HOURS_TO_COMPLETE=(\d+)", text, re.MULTILINE)
    if m:
        info["hours"] = int(m.group(1))

    return info


def download_dataset(url: str, dest: Path) -> bool:
    """Download dataset to dest, skip if already present and non-empty."""
    if dest.exists() and dest.stat().st_size > 1024:
        return True
    print(f"  downloading {dest.name} ...", flush=True)
    try:
        urllib.request.urlretrieve(url, str(dest))
        return True
    except Exception as exc:
        print(f"  ERROR downloading: {exc}", flush=True)
        return False


def fields_for_task(task_type_str: str, dataset_type: dict) -> dict:
    """Map `<id>_<type>.sh` task_type label to profiler fields.

    Delegates to dataset_profiler.fields_for_task — the production helper —
    so the batch profiler and the trainer share one schema-mapping path.
    """
    canonical = {
        "instruct": "InstructTextTask",
        "chat":     "ChatTask",
        "dpo":      "DpoTask",
        "grpo":     "GrpoTask",
    }.get(task_type_str, task_type_str)
    return _profiler_fields_for_task(canonical, dataset_type or {})


def split_for_phase2(raw_path: Path, dev_size: int = 200):
    """Split raw dataset into train + dev temp files (mimics tokenize_*.py output)."""
    with raw_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if len(data) < dev_size + 50:
        dev_size = max(10, len(data) // 10)
    dev = data[:dev_size]
    train = data[dev_size:]
    tmpdir = Path(tempfile.mkdtemp(prefix="profile_"))
    train_path = tmpdir / "train.json"
    dev_path = tmpdir / "dev.json"
    train_path.write_text(json.dumps(train, ensure_ascii=False))
    dev_path.write_text(json.dumps(dev, ensure_ascii=False))
    return train_path, dev_path, tmpdir


def append_tsv(row: dict, header_done_holder: list) -> None:
    cols = [
        "task_short", "task_type_str", "model", "hours",
        "n_raw",
        "char_len_instruct_p99", "char_len_input_p99", "char_len_output_p99",
        "overall_script", "lang_ratio",
        "est_token_p99_total", "est_truncation_rate",
        "n_train", "n_dev",
        "io_jaccard_p50", "io_jaccard_mean",
        "near_dup_ratio", "train_dev_jaccard",
        "cot_ratio", "math_ratio", "code_ratio",
        "would_hook1_fire", "would_hook2_fire",
        "phase1_runtime_s", "phase2_runtime_s",
    ]
    new_file = not TSV_PATH.exists() and not header_done_holder
    with TSV_PATH.open("a", encoding="utf-8") as f:
        if new_file:
            f.write("\t".join(cols) + "\n")
            header_done_holder.append(True)
        f.write("\t".join(str(row.get(c, "")) for c in cols) + "\n")


def profile_one_task(info: dict) -> dict:
    """Run Phase 1 + Phase 2 for one task script, return aggregated row."""
    task_short = info.get("task_short", "?")
    task_type_str = info.get("task_type_str", "?")
    print(f"\n=== {task_short} ({task_type_str}) — {info.get('model','?')} ===", flush=True)

    row = {
        "task_short": task_short,
        "task_type_str": task_type_str,
        "model": info.get("model"),
        "hours": info.get("hours"),
    }

    if not info.get("dataset_url"):
        print("  no DATASET URL, skipping", flush=True)
        return row

    ds_path = DS_CACHE_DIR / f"ds_{task_short}.json"
    if not download_dataset(info["dataset_url"], ds_path):
        return row

    fields = fields_for_task(task_type_str, info.get("dataset_type", {}))
    if not any(fields.values()):
        print(f"  no usable fields for {task_type_str}; raw n_raw only", flush=True)

    # task_type string for profiler logging — match what trainer would pass
    task_type_canonical = {
        "instruct": "InstructTextTask",
        "dpo":      "DpoTask",
        "grpo":     "GrpoTask",
    }.get(task_type_str, task_type_str)

    p1 = compute_profile_phase1(
        raw_path=str(ds_path),
        fields=fields,
        max_length=2048,  # default; we evaluate Hook 1 readiness against this
        task_type=task_type_canonical,
    )

    if not p1:
        return row

    row["n_raw"] = p1.get("n_raw")
    row["overall_script"] = p1.get("overall_script")
    row["lang_ratio"] = p1.get("lang_ratio")
    row["est_truncation_rate"] = p1.get("est_truncation_rate")
    row["phase1_runtime_s"] = p1.get("phase1_runtime_s")

    char_len = p1.get("char_len", {})
    row["char_len_instruct_p99"] = char_len.get("instruct", {}).get("p99")
    row["char_len_input_p99"] = char_len.get("input", {}).get("p99")
    row["char_len_output_p99"] = char_len.get("output", {}).get("p99")

    est_tok_p99 = p1.get("est_token_p99", {})
    row["est_token_p99_total"] = sum(v for v in est_tok_p99.values() if isinstance(v, int))

    # Hook 1 simulated check
    new_stages = maybe_pretrigger_ladder([2048, 4096], p1)
    row["would_hook1_fire"] = new_stages != [2048, 4096]

    # Phase 2 — needs split. Use first-N-dev split.
    try:
        train_path, dev_path, tmpdir = split_for_phase2(ds_path)
        try:
            p2 = compute_profile_phase2(
                train_path=str(train_path),
                dev_path=str(dev_path),
                fields=fields,
            )
            if p2:
                row["n_train"] = p2.get("n_train")
                row["n_dev"] = p2.get("n_dev")
                row["near_dup_ratio"] = p2.get("near_dup_ratio")
                row["train_dev_jaccard"] = p2.get("train_dev_jaccard")
                row["phase2_runtime_s"] = p2.get("phase2_runtime_s")
                io = p2.get("io_jaccard", {})
                row["io_jaccard_p50"] = io.get("p50")
                row["io_jaccard_mean"] = io.get("mean")
                heur = p2.get("heuristic", {})
                row["cot_ratio"] = heur.get("cot_ratio")
                row["math_ratio"] = heur.get("math_ratio")
                row["code_ratio"] = heur.get("code_ratio")

                # Hook 2 simulated check
                merged = {**p1, **p2}
                override = maybe_get_plateau_override(merged)
                row["would_hook2_fire"] = override is not None
        finally:
            for p in (train_path, dev_path):
                if p.exists():
                    p.unlink()
            tmpdir.rmdir()
    except Exception as exc:
        print(f"  Phase 2 failed: {exc}", flush=True)

    return row


def main():
    LOGGING_DIR.mkdir(exist_ok=True)
    if TSV_PATH.exists():
        TSV_PATH.unlink()

    # Discover all task scripts
    scripts = sorted([
        p for p in TESTING_DIR.iterdir()
        if TASK_SCRIPT_RE.match(p.name)
    ])
    print(f"Found {len(scripts)} task scripts in {TESTING_DIR}", flush=True)

    rows: list = []
    header_done: list = []
    for script in scripts:
        info = parse_script(script)
        row = profile_one_task(info)
        rows.append(row)
        append_tsv(row, header_done)

    print(f"\n=== Done. Profile of {len(rows)} tasks written to {TSV_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
