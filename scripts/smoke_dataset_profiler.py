"""Smoke test: run profiler against real tournament-shape data files.

Usage:
    # Download a fresh signed S3 URL via the auditing endpoint, then:
    python smoke_dataset_profiler.py /path/to/raw_dataset.json

    # Or split it manually (mimics tokenize_*.py output):
    python smoke_dataset_profiler.py /path/to/train.json /path/to/dev.json

The script invokes Phase 1 + Phase 2 + both hooks and prints results,
then asserts a few invariants per task type.
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_profiler import (
    compute_profile_phase1, compute_profile_phase2,
    maybe_pretrigger_ladder, maybe_get_plateau_override,
)


def split_dataset(raw_path: str, dev_size: int = 50):
    """Quick split for smoke purposes — mimics tokenize_instruct's behavior."""
    with open(raw_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    dev = data[:dev_size]
    train = data[dev_size:]
    train_fd, train_path = tempfile.mkstemp(suffix="_train.json")
    dev_fd, dev_path = tempfile.mkstemp(suffix="_dev.json")
    os.close(train_fd)
    os.close(dev_fd)
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False)
    with open(dev_path, "w", encoding="utf-8") as f:
        json.dump(dev, f, ensure_ascii=False)
    return train_path, dev_path


def run(raw_path: str, train_path: str, dev_path: str):
    print(f"\n=== PHASE 1 on raw {raw_path} ===")
    p1 = compute_profile_phase1(
        raw_path=raw_path,
        fields={"instruct": "instruct", "input": None, "output": "output"},
        max_length=2048,
        task_type="InstructTextTask",
    )
    assert "n_raw" in p1, f"Phase 1 returned empty: {p1}"
    print(f"\n  result keys: {list(p1.keys())}")

    print(f"\n=== HOOK 1 on stages [2048, 4096] ===")
    new_stages = maybe_pretrigger_ladder([2048, 4096], p1)
    print(f"  stages: [2048, 4096] -> {new_stages}")

    print(f"\n=== PHASE 2 on split ({train_path}, {dev_path}) ===")
    p2 = compute_profile_phase2(
        train_path=train_path, dev_path=dev_path,
        fields={"instruct": "instruct", "input": None, "output": "output"},
    )
    assert "n_train" in p2, f"Phase 2 returned empty: {p2}"
    print(f"\n  result keys: {list(p2.keys())}")

    merged = {**p1, **p2}
    print(f"\n=== HOOK 2 plateau check ===")
    override = maybe_get_plateau_override(merged)
    print(f"  override: {override}")

    # Invariants
    assert p1["n_raw"] > 0
    assert p2["n_train"] > 0
    assert p2["n_dev"] > 0
    assert "char_len" in p1
    assert "io_jaccard" in p2 or "train_dev_jaccard" in p2
    print("\nSmoke test passed.")


def main():
    if len(sys.argv) == 2:
        raw_path = sys.argv[1]
        train_path, dev_path = split_dataset(raw_path)
        try:
            run(raw_path, train_path, dev_path)
        finally:
            for p in (train_path, dev_path):
                if os.path.exists(p):
                    os.unlink(p)
    elif len(sys.argv) == 3:
        run(sys.argv[1], sys.argv[1], sys.argv[2])
    else:
        print("Usage: python smoke_dataset_profiler.py <raw.json>")
        print("   or: python smoke_dataset_profiler.py <train.json> <dev.json>")
        sys.exit(1)


if __name__ == "__main__":
    main()
