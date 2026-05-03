"""Standalone test for dataset_profiler.

Usage from winner/scripts/:
    python test_dataset_profiler.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_profiler import (
    _quantiles,
    _dominant_script,
    _gather_field_stats,
    _estimate_truncation_rate,
    compute_profile_phase1,
    maybe_pretrigger_ladder,
    _io_jaccard_stats,
    _heuristic_counts,
    _near_dup_ratio,
    _train_dev_jaccard,
    compute_profile_phase2,
    maybe_get_plateau_override,
    fields_for_task,
    maybe_adjust_batch_for_tokens,
    _per_sample_tokens,
    grpo_proxy_score,
    grpo_plateau_window,
    maybe_grpo_plateau_stop,
    detect_target_language,
    lr_multiplier_for_profile,
    _quick_script_detect,
    _estimate_dedupe_rate,
    maybe_subsample_dataset,
)


def test_quantiles():
    assert _quantiles([], [0.5]) == [0]
    assert _quantiles([1, 2, 3, 4, 5], [0.0, 0.5, 1.0]) == [1, 3, 5]
    assert _quantiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0.5, 0.95, 0.99]) == [6, 10, 10]
    print("test_quantiles OK")


def test_dominant_script_thai():
    s = "ใช้คอมพิวเตอร์ดีไหม โน้ตบุ๊กตัวนี้ดีจริงๆ"
    assert _dominant_script(s) == "thai", f"got {_dominant_script(s)}"
    print("test_dominant_script_thai OK")


def test_dominant_script_latin():
    assert _dominant_script("Hello World 123") == "latin"
    print("test_dominant_script_latin OK")


def test_dominant_script_cjk():
    assert _dominant_script("你好世界 你好") == "chinese"
    print("test_dominant_script_cjk OK")


def test_dominant_script_empty():
    assert _dominant_script("") == "unknown"
    assert _dominant_script("   \n\t") == "unknown"
    print("test_dominant_script_empty OK")


def test_gather_field_stats():
    data = [{"a": "hello"}, {"a": "world!"}, {"a": "x"}, {"a": None}]
    lens, scripts = _gather_field_stats(data, "a")
    assert lens == [5, 6, 1], f"got {lens}"  # None skipped
    assert scripts["latin"] == 3
    print("test_gather_field_stats OK")


def test_gather_field_stats_missing_field():
    data = [{"a": "x"}]
    lens, scripts = _gather_field_stats(data, "nonexistent")
    assert lens == []
    assert len(scripts) == 0
    print("test_gather_field_stats_missing_field OK")


def test_estimate_truncation_rate():
    # latin lang_ratio = 0.25 → tokens = chars × 0.25
    data = [
        {"a": "x" * 200, "b": "y" * 200},      # 400ch → 100 tokens
        {"a": "x" * 4000, "b": "y" * 4000},    # 8000ch → 2000 tokens
        {"a": "x" * 8000, "b": "y" * 8000},    # 16000ch → 4000 tokens (over 2048)
    ]
    fields = {"inst": "a", "out": "b"}
    rate = _estimate_truncation_rate(data, fields, max_length=2048, lang_ratio=0.25)
    assert abs(rate - 1/3) < 1e-9, f"expected 0.333, got {rate}"
    print("test_estimate_truncation_rate OK")


def test_estimate_truncation_rate_empty():
    assert _estimate_truncation_rate([], {"a": "a"}, 100, 0.25) == 0.0
    assert _estimate_truncation_rate([{"a": "x"}], {"a": "a"}, 0, 0.25) == 0.0
    print("test_estimate_truncation_rate_empty OK")


def test_phase1_thai_dataset():
    """Mimics 2dc6c46f Thai dataset shape."""
    data = [
        {
            "instruct": "ใช้คอมพิวเตอร์ดีไหม",
            "output": "การใช้คอมพิวเตอร์มีประโยชน์มากมาย " * 5,
        }
        for _ in range(100)
    ]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(data, f, ensure_ascii=False)
        path = f.name
    try:
        profile = compute_profile_phase1(
            raw_path=path,
            fields={"instruct": "instruct", "input": None, "output": "output"},
            max_length=2048,
            task_type="InstructTextTask",
        )
        assert profile["n_raw"] == 100
        assert profile["script"]["instruct"] == "thai"
        assert profile["script"]["output"] == "thai"
        assert profile["overall_script"] == "thai"
        assert profile["lang_ratio"] == 0.5
        assert profile["max_length_at_estimate"] == 2048
        assert "char_len" in profile
        assert profile["char_len"]["instruct"]["p99"] > 0
        assert profile["est_token_p99"]["instruct"] > 0
        assert profile["est_truncation_rate"] >= 0
        assert profile["phase1_runtime_s"] >= 0
        assert "task_type" in profile and profile["task_type"] == "InstructTextTask"
    finally:
        os.unlink(path)
    print("test_phase1_thai_dataset OK")


def test_phase1_disabled():
    os.environ["TRAINING_PROFILER_ENABLED"] = "0"
    path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump([{"a": "b"}], f)
            path = f.name
        profile = compute_profile_phase1(
            raw_path=path,
            fields={"a": "a"},
            max_length=100,
            task_type="X",
        )
        assert profile == {}, f"expected empty when disabled, got {profile}"
    finally:
        os.environ.pop("TRAINING_PROFILER_ENABLED", None)
        if path and os.path.exists(path):
            os.unlink(path)
    print("test_phase1_disabled OK")


def test_phase1_missing_file():
    profile = compute_profile_phase1(
        raw_path="/nonexistent/path/dataset.json",
        fields={"a": "a"},
        max_length=100,
        task_type="X",
    )
    assert profile == {}
    print("test_phase1_missing_file OK")


def test_pretrigger_fires_on_high_truncation():
    profile = {"est_truncation_rate": 0.50, "max_length_at_estimate": 2048}
    new_stages = maybe_pretrigger_ladder([2048, 4096], profile, threshold=0.30)
    assert new_stages == [4096]
    print("test_pretrigger_fires_on_high_truncation OK")


def test_pretrigger_skips_when_low_truncation():
    profile = {"est_truncation_rate": 0.05, "max_length_at_estimate": 2048}
    new_stages = maybe_pretrigger_ladder([2048, 4096], profile, threshold=0.30)
    assert new_stages == [2048, 4096]
    print("test_pretrigger_skips_when_low_truncation OK")


def test_pretrigger_skips_single_stage():
    profile = {"est_truncation_rate": 0.99, "max_length_at_estimate": 2048}
    new_stages = maybe_pretrigger_ladder([2048], profile, threshold=0.30)
    assert new_stages == [2048]
    print("test_pretrigger_skips_single_stage OK")


def test_pretrigger_skips_when_estimate_at_other_length():
    profile = {"est_truncation_rate": 0.99, "max_length_at_estimate": 4096}
    new_stages = maybe_pretrigger_ladder([2048, 4096], profile, threshold=0.30)
    assert new_stages == [2048, 4096]
    print("test_pretrigger_skips_when_estimate_at_other_length OK")


def test_pretrigger_skips_empty_profile():
    new_stages = maybe_pretrigger_ladder([2048, 4096], {}, threshold=0.30)
    assert new_stages == [2048, 4096]
    print("test_pretrigger_skips_empty_profile OK")


def test_pretrigger_disabled_via_env():
    os.environ["TRAINING_PROFILER_TRUNCATION_PRETRIG"] = "0"
    try:
        profile = {"est_truncation_rate": 0.99, "max_length_at_estimate": 2048}
        new_stages = maybe_pretrigger_ladder([2048, 4096], profile, threshold=0.30)
        assert new_stages == [2048, 4096]
    finally:
        os.environ.pop("TRAINING_PROFILER_TRUNCATION_PRETRIG", None)
    print("test_pretrigger_disabled_via_env OK")


def test_io_jaccard_overlap():
    data = [
        {"inst": "the quick brown fox", "out": "the brown dog"},
        {"inst": "hello world", "out": "different thing"},
    ]
    s = _io_jaccard_stats(data, "inst", "out", sample_limit=100)
    assert "p50" in s and "p95" in s and "mean" in s
    assert 0.0 <= s["mean"] <= 1.0
    assert abs(s["mean"] - 0.2) < 0.01, f"got mean={s['mean']}"
    print("test_io_jaccard_overlap OK")


def test_io_jaccard_empty_data():
    assert _io_jaccard_stats([], "a", "b", 100) == {}
    print("test_io_jaccard_empty_data OK")


def test_heuristic_cot():
    data = [
        {"inst": "Let's think step by step", "out": "ans1"},
        {"inst": "regular question", "out": "ans2"},
    ]
    h = _heuristic_counts(data, {"inst": "inst", "out": "out"})
    assert h["cot_ratio"] == 0.5
    assert h["math_ratio"] == 0.0
    assert h["code_ratio"] == 0.0
    print("test_heuristic_cot OK")


def test_heuristic_math():
    data = [
        {"inst": "1 + 1 = 2", "out": "yes"},
        {"inst": "what is 5*3?", "out": "15"},
        {"inst": "regular", "out": "no math"},
    ]
    h = _heuristic_counts(data, {"inst": "inst", "out": "out"})
    assert h["math_ratio"] >= 1/3, f"got {h['math_ratio']}"
    print("test_heuristic_math OK")


def test_heuristic_code():
    data = [
        {"inst": "def foo(): return 1", "out": "code"},
        {"inst": "import sys", "out": "yes"},
        {"inst": "regular text", "out": "no code"},
    ]
    h = _heuristic_counts(data, {"inst": "inst", "out": "out"})
    assert abs(h["code_ratio"] - 2/3) < 1e-3, f"got {h['code_ratio']}"
    print("test_heuristic_code OK")


def test_heuristic_empty():
    assert _heuristic_counts([], {"a": "a"}) == {}
    print("test_heuristic_empty OK")


def test_near_dup_with_dups():
    data = [
        {"inst": "same prefix", "out": "same out"},
        {"inst": "same prefix", "out": "same out"},
        {"inst": "same prefix", "out": "same out"},
        {"inst": "different", "out": "different"},
    ]
    rate = _near_dup_ratio(data, "inst", "out")
    assert rate == 0.75, f"got {rate}"
    print("test_near_dup_with_dups OK")


def test_near_dup_no_dups():
    data = [
        {"inst": f"unique{i}", "out": f"out{i}"} for i in range(5)
    ]
    rate = _near_dup_ratio(data, "inst", "out")
    assert rate == 0.0
    print("test_near_dup_no_dups OK")


def test_near_dup_empty():
    assert _near_dup_ratio([], "a", "b") == 0.0
    assert _near_dup_ratio([{"a": "x"}], "a", "b") == 0.0
    print("test_near_dup_empty OK")


def test_train_dev_jaccard_overlap():
    train = [{"a": "alpha bravo charlie"}, {"a": "delta echo foxtrot"}]
    dev = [{"a": "alpha bravo zulu"}]
    j = _train_dev_jaccard(train, dev, {"a": "a"}, sample_limit=100)
    assert abs(j - 2/7) < 0.01, f"got {j}"
    print("test_train_dev_jaccard_overlap OK")


def test_train_dev_jaccard_disjoint():
    train = [{"a": "alpha bravo charlie"}]
    dev = [{"a": "delta echo foxtrot"}]
    j = _train_dev_jaccard(train, dev, {"a": "a"}, sample_limit=100)
    assert j == 0.0
    print("test_train_dev_jaccard_disjoint OK")


def test_train_dev_jaccard_empty():
    assert _train_dev_jaccard([], [{"a": "x"}], {"a": "a"}, 100) == 0.0
    assert _train_dev_jaccard([{"a": "x"}], [], {"a": "a"}, 100) == 0.0
    print("test_train_dev_jaccard_empty OK")


def test_phase2_overlapping_train_dev():
    train = [
        {"instruct": f"q{i % 3}", "output": f"a{i % 3} response"} for i in range(50)
    ]
    dev = [
        {"instruct": f"q{i % 3}", "output": f"a{i % 3} response"} for i in range(10)
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(train, f)
        tp = f.name
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(dev, f)
        dp = f.name
    try:
        profile = compute_profile_phase2(
            train_path=tp,
            dev_path=dp,
            fields={"instruct": "instruct", "input": None, "output": "output"},
        )
        assert profile["n_train"] == 50
        assert profile["n_dev"] == 10
        assert "io_jaccard" in profile
        assert "heuristic" in profile
        assert "near_dup_ratio" in profile
        assert profile["near_dup_ratio"] > 0
        assert profile["train_dev_jaccard"] > 0
        assert profile["phase2_runtime_s"] >= 0
    finally:
        os.unlink(tp)
        os.unlink(dp)
    print("test_phase2_overlapping_train_dev OK")


def test_phase2_disabled():
    os.environ["TRAINING_PROFILER_ENABLED"] = "0"
    p1 = p2 = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump([{"a": "x"}], f)
            p1 = f.name
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump([{"a": "y"}], f)
            p2 = f.name
        result = compute_profile_phase2(train_path=p1, dev_path=p2, fields={"a": "a"})
        assert result == {}
    finally:
        os.environ.pop("TRAINING_PROFILER_ENABLED", None)
        for p in (p1, p2):
            if p and os.path.exists(p):
                os.unlink(p)
    print("test_phase2_disabled OK")


def test_phase2_missing_file():
    result = compute_profile_phase2(
        train_path="/no/such/train.json",
        dev_path="/no/such/dev.json",
        fields={"a": "a"},
    )
    assert result == {}
    print("test_phase2_missing_file OK")


def test_plateau_override_fires_on_high_dup():
    profile = {"near_dup_ratio": 0.10, "train_dev_jaccard": 0.01}
    o = maybe_get_plateau_override(profile)
    assert o is not None
    assert abs(o - 0.04) < 1e-9, f"got {o}"
    print("test_plateau_override_fires_on_high_dup OK")


def test_plateau_override_fires_on_high_overlap():
    profile = {"near_dup_ratio": 0.01, "train_dev_jaccard": 0.10}
    o = maybe_get_plateau_override(profile)
    assert o is not None
    print("test_plateau_override_fires_on_high_overlap OK")


def test_plateau_override_skips_clean_profile():
    profile = {"near_dup_ratio": 0.01, "train_dev_jaccard": 0.02}
    o = maybe_get_plateau_override(profile)
    assert o is None
    print("test_plateau_override_skips_clean_profile OK")


def test_plateau_override_skips_empty_profile():
    assert maybe_get_plateau_override({}) is None
    assert maybe_get_plateau_override({"unrelated": 1}) is None
    print("test_plateau_override_skips_empty_profile OK")


def test_plateau_override_disabled_via_env():
    os.environ["TRAINING_PROFILER_PLATEAU_TIGHTEN"] = "0"
    try:
        profile = {"near_dup_ratio": 0.99, "train_dev_jaccard": 0.99}
        assert maybe_get_plateau_override(profile) is None
    finally:
        os.environ.pop("TRAINING_PROFILER_PLATEAU_TIGHTEN", None)
    print("test_plateau_override_disabled_via_env OK")


def test_plateau_override_uses_base_tolerance_env():
    os.environ["TRAINING_PLATEAU_TOLERANCE"] = "0.05"
    try:
        profile = {"near_dup_ratio": 0.10, "train_dev_jaccard": 0.0}
        o = maybe_get_plateau_override(profile)
        assert o is not None
        assert abs(o - 0.10) < 1e-9, f"got {o}"
    finally:
        os.environ.pop("TRAINING_PLATEAU_TOLERANCE", None)
    print("test_plateau_override_uses_base_tolerance_env OK")


def test_fields_for_task_instruct():
    dt = {
        "field_instruction": "prompt_field",
        "field_input": "ctx_field",
        "field_output": "resp_field",
    }
    fields = fields_for_task("InstructTextTask", dt)
    assert fields["instruct"] == "prompt_field"
    assert fields["input"] == "ctx_field"
    assert fields["output"] == "resp_field"
    # chat task type also routes through default branch
    assert fields_for_task("ChatTextTask", dt)["instruct"] == "prompt_field"
    print("test_fields_for_task_instruct OK")


def test_fields_for_task_dpo():
    dt = {
        "field_prompt": "prompt",
        "field_chosen": "chosen",
        "field_rejected": "rejected",
    }
    fields = fields_for_task("DpoTask", dt)
    assert fields["instruct"] == "prompt"
    # chosen → output (worst-case forward), rejected → input
    assert fields["output"] == "chosen"
    assert fields["input"] == "rejected"
    # case-insensitive
    assert fields_for_task("dpo", dt)["instruct"] == "prompt"
    print("test_fields_for_task_dpo OK")


def test_fields_for_task_grpo():
    dt = {"field_prompt": "prompt"}
    fields = fields_for_task("GrpoTask", dt)
    assert fields["instruct"] == "prompt"
    assert fields["input"] is None
    assert fields["output"] is None
    print("test_fields_for_task_grpo OK")


def test_fields_for_task_missing_schema():
    # Empty / None schema → all None values, no crash.
    assert fields_for_task("DpoTask", {}) == {
        "instruct": None, "input": None, "output": None
    }
    assert fields_for_task(None, {}) == {
        "instruct": None, "input": None, "output": None
    }
    print("test_fields_for_task_missing_schema OK")


def test_per_sample_tokens_instruct():
    profile = {"est_token_p99": {"instruct": 200, "input": 100, "output": 300}}
    assert _per_sample_tokens(profile, "InstructTextTask") == 600
    assert _per_sample_tokens(profile, "ChatTask") == 600
    print("test_per_sample_tokens_instruct OK")


def test_per_sample_tokens_dpo():
    # DPO worst case = (prompt + max(chosen, rejected)) × 2
    profile = {"est_token_p99": {"instruct": 1500, "input": 700, "output": 800}}
    assert _per_sample_tokens(profile, "DpoTask") == (1500 + 800) * 2
    # With max_length cap: per_fwd = min(2300, 1024) = 1024, × 2 = 2048
    assert _per_sample_tokens(profile, "DpoTask", max_length=1024) == 2048
    # max_length above raw → no cap
    assert _per_sample_tokens(profile, "DpoTask", max_length=4096) == (1500 + 800) * 2
    print("test_per_sample_tokens_dpo OK")


def test_per_sample_tokens_max_length_cap():
    # Instruct: per_sample = sum, capped at max_length
    profile = {"est_token_p99": {"instruct": 5000, "output": 2000}}
    assert _per_sample_tokens(profile, "InstructTextTask") == 7000  # no cap
    assert _per_sample_tokens(profile, "InstructTextTask", max_length=4096) == 4096
    # GRPO with cap
    profile_grpo = {"est_token_p99": {"instruct": 1500}}
    assert _per_sample_tokens(profile_grpo, "GrpoTask", max_length=512) == 512
    print("test_per_sample_tokens_max_length_cap OK")


def test_per_sample_tokens_grpo():
    # GRPO only profiles prompt (response sampled, not in profile)
    profile = {"est_token_p99": {"instruct": 500}}
    assert _per_sample_tokens(profile, "GrpoTask") == 500
    print("test_per_sample_tokens_grpo OK")


def test_per_sample_tokens_empty():
    assert _per_sample_tokens({}, "InstructTextTask") == 0
    assert _per_sample_tokens({"est_token_p99": {}}, "DpoTask") == 0
    assert _per_sample_tokens({"est_token_p99": None}, "GrpoTask") == 0
    print("test_per_sample_tokens_empty OK")


def test_batch_adjust_reduces_when_tokens_long():
    # Extreme-token instruct (b38b474c-style p99=26k tokens)
    profile = {"est_token_p99": {"instruct": 26000}}
    # With max_length=4096 cap: per_sample = 4096
    # target_tokens default 24576 // 4096 = 6 → reduce 12→6
    new_pd, new_ga = maybe_adjust_batch_for_tokens(
        per_device_batch=12, grad_accum=2, profile=profile,
        task_type="InstructTextTask", max_length=4096,
    )
    assert new_pd == 6, new_pd
    # effective_batch invariant: 12*2 = 24, new must be >= 24
    assert new_pd * new_ga >= 12 * 2, (new_pd, new_ga)
    print("test_batch_adjust_reduces_when_tokens_long OK")


def test_batch_adjust_no_op_on_healthy_dpo():
    # 96421f46 DPO with TRL default max_length=1024:
    # per_sample = min(1582+694, 1024) × 2 = 2048
    # target_pd at default 32768 = 32768 // 2048 = 16 → no-op (current=12 ≤ 16)
    profile = {"est_token_p99": {"instruct": 1582, "input": 694, "output": 681}}
    new_pd, new_ga = maybe_adjust_batch_for_tokens(
        per_device_batch=12, grad_accum=2, profile=profile,
        task_type="DpoTask", max_length=1024,
    )
    assert (new_pd, new_ga) == (12, 2), (new_pd, new_ga)
    print("test_batch_adjust_no_op_on_healthy_dpo OK")


def test_batch_adjust_no_change_when_tokens_short():
    # 556992ae-style instruct: short tokens, target_pd >> current → no change
    profile = {"est_token_p99": {"instruct": 202, "output": 472}}
    # per_sample = 202 + 472 = 674; target_pd at 32768 = 48 >> 6 → no-op
    new_pd, new_ga = maybe_adjust_batch_for_tokens(
        per_device_batch=6, grad_accum=4, profile=profile,
        task_type="InstructTextTask",
    )
    assert new_pd == 6 and new_ga == 4
    print("test_batch_adjust_no_change_when_tokens_short OK")


def test_batch_adjust_preserves_effective_batch():
    # Extreme-token to force fire: target=8192 with per_sample=2484 → pd=3
    profile = {"est_token_p99": {"instruct": 192, "input": 1144, "output": 1148}}
    new_pd, new_ga = maybe_adjust_batch_for_tokens(
        per_device_batch=8, grad_accum=2, profile=profile,
        task_type="InstructTextTask", target_tokens=8192,
    )
    assert new_pd == 3, new_pd  # 8192 // 2484 = 3
    # effective = 8*2 = 16, new must be >= 16
    assert new_pd * new_ga >= 16, (new_pd, new_ga)
    print("test_batch_adjust_preserves_effective_batch OK")


def test_batch_adjust_fail_soft_empty_profile():
    new_pd, new_ga = maybe_adjust_batch_for_tokens(
        per_device_batch=12, grad_accum=2, profile={}, task_type="DpoTask",
    )
    assert (new_pd, new_ga) == (12, 2)
    print("test_batch_adjust_fail_soft_empty_profile OK")


def test_batch_adjust_disabled_via_env():
    os.environ["TRAINING_PROFILER_BATCH_TOKENS_ENABLED"] = "0"
    try:
        profile = {"est_token_p99": {"instruct": 50000}}  # extreme
        new_pd, new_ga = maybe_adjust_batch_for_tokens(
            per_device_batch=12, grad_accum=2, profile=profile,
            task_type="InstructTextTask", max_length=4096, target_tokens=8192,
        )
        assert (new_pd, new_ga) == (12, 2)  # no change despite extreme tokens
    finally:
        os.environ.pop("TRAINING_PROFILER_BATCH_TOKENS_ENABLED", None)
    print("test_batch_adjust_disabled_via_env OK")


def test_batch_adjust_min_pd_floor():
    # Even with extreme long tokens beyond max_length, pd floors at MIN_PD
    profile = {"est_token_p99": {"instruct": 100000}}
    # per_sample capped at max_length=2048; target=4096 → pd=2; floor=4 wins
    new_pd, new_ga = maybe_adjust_batch_for_tokens(
        per_device_batch=12, grad_accum=2, profile=profile,
        task_type="InstructTextTask",
        max_length=2048, target_tokens=4096, min_per_device_batch=4,
    )
    assert new_pd == 4, new_pd
    print("test_batch_adjust_min_pd_floor OK")


def test_plateau_override_skips_dpo():
    # Hook 2 must NOT fire on DPO — see hook2_grpo_regression.md
    profile = {"near_dup_ratio": 0.9, "train_dev_jaccard": 0.5}
    assert maybe_get_plateau_override(profile, task_type="DpoTask") is None
    print("test_plateau_override_skips_dpo OK")


def test_plateau_override_skips_grpo():
    profile = {"near_dup_ratio": 0.9, "train_dev_jaccard": 0.5}
    assert maybe_get_plateau_override(profile, task_type="GrpoTask") is None
    print("test_plateau_override_skips_grpo OK")


def test_plateau_override_fires_on_instruct():
    profile = {"near_dup_ratio": 0.9, "train_dev_jaccard": 0.0}
    # Default behavior unchanged for instruct
    assert maybe_get_plateau_override(profile, task_type="InstructTextTask") == 0.04
    # Legacy callers (no task_type) preserve prior behavior
    assert maybe_get_plateau_override(profile) == 0.04
    print("test_plateau_override_fires_on_instruct OK")


def test_grpo_proxy_basic():
    # proxy = mean(reward) - 0.5 * mean(kl)
    # = mean(-1.0, -0.95, -0.98) - 0.5 * mean(0.4, 0.5, 0.6)
    # = -0.9767 - 0.5 * 0.5 = -1.2267
    p = grpo_proxy_score([-1.0, -0.95, -0.98], [0.4, 0.5, 0.6])
    assert abs(p - (-1.2267)) < 1e-3, p
    print("test_grpo_proxy_basic OK")


def test_grpo_proxy_kl_drift_detection():
    # Same reward across windows, but KL grew → proxy must drop
    p_early = grpo_proxy_score([-1.0] * 10, [0.4] * 10)  # KL=0.4
    p_late  = grpo_proxy_score([-1.0] * 10, [0.6] * 10)  # KL=0.6 (drift)
    assert p_early > p_late, (p_early, p_late)
    # Drop magnitude = 0.5 × (0.6-0.4) = 0.10 — matches validator KL coef
    assert abs((p_early - p_late) - 0.10) < 1e-6
    print("test_grpo_proxy_kl_drift_detection OK")


def test_grpo_proxy_empty():
    assert grpo_proxy_score([], [0.5]) is None
    assert grpo_proxy_score([1.0], []) is None
    assert grpo_proxy_score([], []) is None
    print("test_grpo_proxy_empty OK")


def test_detect_target_language_korean():
    # 9347f710 case — model name has _ko- but data prompts may be Latin
    assert detect_target_language("The-matt/llama2_ko-7b_distinctive", "latin") == "korean"
    assert detect_target_language("kfkas/Korean-Mistral-7B", "latin") == "korean"
    print("test_detect_target_language_korean OK")


def test_detect_target_language_russian():
    # Vikhr / Saiga are Russian-tuned models
    assert detect_target_language("Vikhrmodels/Vikhr-7B-instruct_0.4", "latin") == "russian"
    assert detect_target_language("IlyaGusev/saiga_llama3_8b", "latin") == "russian"
    print("test_detect_target_language_russian OK")


def test_detect_target_language_falls_back_to_data():
    # No model name hint → use dataset script
    assert detect_target_language("Qwen/Qwen2.5-1.5B", "latin") == "latin"
    assert detect_target_language("phi-3-mini", "thai") == "thai"
    print("test_detect_target_language_falls_back_to_data OK")


def test_lr_multiplier_cross_lingual():
    # Korean model → 0.7 default
    profile = {"overall_script": "latin"}
    assert lr_multiplier_for_profile("llama2_ko-7b", profile) == 0.7
    print("test_lr_multiplier_cross_lingual OK")


def test_lr_multiplier_no_op_for_latin():
    profile = {"overall_script": "latin"}
    assert lr_multiplier_for_profile("Qwen/Qwen2.5-1.5B", profile) == 1.0
    print("test_lr_multiplier_no_op_for_latin OK")


def test_lr_multiplier_quick_detect_thai():
    # Phi-3-mini-style task: model name has no language hint, profile empty,
    # but dataset has Thai content → quick_script_detect picks up thai → ×0.7
    data = [{"instruct": "สวัสดี โลก ตัวอย่าง"}, {"instruct": "อยากกินข้าว"}]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        # No model hint, empty profile, dataset_path provided → triggers detect
        mult = lr_multiplier_for_profile("phi-3-mini", {}, dataset_path=path)
        assert mult == 0.7, mult
    finally:
        os.unlink(path)
    print("test_lr_multiplier_quick_detect_thai OK")


def test_quick_script_detect_thai():
    data = [{"prompt": "สวัสดี"} for _ in range(10)]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        assert _quick_script_detect(path) == "thai"
    finally:
        os.unlink(path)
    print("test_quick_script_detect_thai OK")


def test_quick_script_detect_latin():
    data = [{"instruct": "hello world"} for _ in range(10)]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        assert _quick_script_detect(path) == "latin"
    finally:
        os.unlink(path)
    print("test_quick_script_detect_latin OK")


def test_quick_script_detect_missing_file():
    # Should fail-soft to "latin"
    assert _quick_script_detect("/no/such/file.json") == "latin"
    print("test_quick_script_detect_missing_file OK")


def test_lr_multiplier_disabled_via_env():
    os.environ["TRAINING_PROFILER_LR_MULT_ENABLED"] = "0"
    try:
        profile = {"overall_script": "latin"}
        # Even with korean detected, env disable returns 1.0
        assert lr_multiplier_for_profile("llama2_ko-7b", profile) == 1.0
    finally:
        os.environ.pop("TRAINING_PROFILER_LR_MULT_ENABLED", None)
    print("test_lr_multiplier_disabled_via_env OK")


def test_lr_multiplier_custom_value():
    os.environ["TRAINING_PROFILER_LR_CROSS_LINGUAL_MULT"] = "0.5"
    try:
        profile = {"overall_script": "latin"}
        assert lr_multiplier_for_profile("llama2_ko-7b", profile) == 0.5
    finally:
        os.environ.pop("TRAINING_PROFILER_LR_CROSS_LINGUAL_MULT", None)
    print("test_lr_multiplier_custom_value OK")


def test_estimate_dedupe_instruct_high_dup():
    # 50% of samples have identical (instruct, output) pair → dedupe ≈ 1.0
    # (Phase 2-style: counts samples in any duplicate group)
    data = []
    for i in range(50):
        data.append({"instruct": "common prompt", "output": "common response"})
    for i in range(50):
        data.append({"instruct": f"unique{i}", "output": f"out{i}"})
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        rate = _estimate_dedupe_rate(path)
        # 50/100 samples in the duplicate group → rate ≈ 0.5
        assert 0.4 < rate < 0.6, f"expected ~0.5, got {rate}"
    finally:
        os.unlink(path)
    print("test_estimate_dedupe_instruct_high_dup OK")


def test_estimate_dedupe_dpo_unique_chosen():
    # DPO with shared prompt (template prefix + question), unique chosen/rejected.
    # Phase 2-style metric: (prompt[:80], chosen[:80]) tuples — all unique → 0.
    template = "You are a helpful AI assistant. " * 8
    data = [
        {"prompt": template + f" question{i}",
         "chosen": f"answer-A {i}",
         "rejected": f"answer-B {i}"}
        for i in range(200)
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        rate = _estimate_dedupe_rate(path)
        # Different chosen[:80] per row → all unique tuples
        assert rate < 0.1, f"unique chosen should give low rate, got {rate}"
    finally:
        os.unlink(path)
    print("test_estimate_dedupe_dpo_unique_chosen OK")


def test_estimate_dedupe_full_scan_accuracy():
    # Full scan should match Phase 2's metric exactly. Test on dataset
    # where small-sample under-estimates (many small dup groups across
    # large dataset). 1000 samples, 90% in groups of 2.
    data = []
    # 450 groups of 2 (900 samples)
    for g in range(450):
        for _ in range(2):
            data.append({"instruct": f"prompt-group-{g}", "output": f"response-{g}"})
    # 100 unique singletons
    for i in range(100):
        data.append({"instruct": f"unique-{i}", "output": f"out-{i}"})
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        # Full scan (default sample_n=0)
        rate_full = _estimate_dedupe_rate(path)
        # 900/1000 in dup groups → expect 0.9
        assert 0.85 < rate_full < 0.95, f"full scan rate={rate_full}, expected ~0.9"
        # Sample-based undershoot: small sample misses 2-of-2 collisions
        rate_sample = _estimate_dedupe_rate(path, sample_n=100)
        # Sample undershoots — should be lower than full scan
        assert rate_sample < rate_full, f"sample={rate_sample} should be < full={rate_full}"
    finally:
        os.unlink(path)
    print("test_estimate_dedupe_full_scan_accuracy OK")


def test_estimate_dedupe_dpo_shared_prompt_response():
    # DPO with same prompt prefix AND same chosen prefix (template responses)
    # → high Phase-2-style near_dup. Subsample SHOULD fire here.
    template = "Answer:\n"
    data = []
    # 100 samples with identical (prompt[:80], chosen[:80]) — duplicates
    for i in range(100):
        data.append({
            "prompt": "Same long prompt question content here",
            "chosen": template + "specific1",  # all same first 80
            "rejected": f"reject {i}",
        })
    # 100 unique
    for i in range(100):
        data.append({
            "prompt": f"unique prompt {i} with content",
            "chosen": f"unique answer {i}",
            "rejected": f"reject2 {i}",
        })
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        rate = _estimate_dedupe_rate(path)
        # 100/200 in duplicate group → rate ≈ 0.5
        assert 0.4 < rate < 0.6, f"expected ~0.5, got {rate}"
    finally:
        os.unlink(path)
    print("test_estimate_dedupe_dpo_shared_prompt_response OK")


def test_estimate_dedupe_unique():
    # All unique prompts
    data = [{"instruct": f"prompt {i}", "output": "x"} for i in range(100)]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        rate = _estimate_dedupe_rate(path)
        assert rate < 0.05, rate
    finally:
        os.unlink(path)
    print("test_estimate_dedupe_unique OK")


def test_subsample_fires_on_high_dedupe():
    # 50k samples with 90% dedupe → effective_n ≈ 5000 → target ≈ 15000 (3×)
    # Allow ±5 tolerance for float precision (0.9 has rounding error)
    data = [{"instruct": f"p{i % 5000}", "output": "x"} for i in range(50000)]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        new_path = maybe_subsample_dataset(
            path, n_total=50000, dedupe_rate=0.9,
            threshold=0.8, oversample=3.0, min_n=10000,
        )
        assert new_path is not None
        assert new_path != path
        with open(new_path) as f:
            sampled = json.load(f)
        assert 14990 <= len(sampled) <= 15010, len(sampled)
        os.unlink(new_path)
    finally:
        os.unlink(path)
    print("test_subsample_fires_on_high_dedupe OK")


def test_subsample_skips_low_dedupe():
    new_path = maybe_subsample_dataset(
        "/no/such/path", n_total=50000, dedupe_rate=0.5,
        threshold=0.8,
    )
    assert new_path is None
    print("test_subsample_skips_low_dedupe OK")


def test_subsample_min_n_floor():
    # Heavy dedupe (effective_n × 3 < min_n) → use min_n
    data = [{"instruct": f"p{i % 100}", "output": "x"} for i in range(20000)]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        new_path = maybe_subsample_dataset(
            path, n_total=20000, dedupe_rate=0.99,
            threshold=0.8, oversample=3.0, min_n=15000,
        )
        with open(new_path) as f:
            sampled = json.load(f)
        # effective_n × 3 = 200×3 = 600, so min_n=15000 floor wins
        assert len(sampled) == 15000, len(sampled)
        os.unlink(new_path)
    finally:
        os.unlink(path)
    print("test_subsample_min_n_floor OK")


def test_subsample_disabled_via_env():
    os.environ["TRAINING_PROFILER_SUBSAMPLE_ENABLED"] = "0"
    try:
        new_path = maybe_subsample_dataset(
            "/dummy", n_total=50000, dedupe_rate=0.95
        )
        assert new_path is None
    finally:
        os.environ.pop("TRAINING_PROFILER_SUBSAMPLE_ENABLED", None)
    print("test_subsample_disabled_via_env OK")


def test_plateau_window_short_training():
    # 9347f710-03 case: total=284, both warmup and patience floored at 50
    warmup, patience = grpo_plateau_window(284)
    assert warmup == 50, warmup     # 284×0.15=42 → floored to 50
    assert patience == 50, patience # (284-50)×0.15=35 → floored to 50
    print("test_plateau_window_short_training OK")


def test_plateau_window_medium_training():
    # 1000 steps: warmup=150, patience=(1000-150)×0.15=127
    warmup, patience = grpo_plateau_window(1000)
    assert warmup == 150, warmup
    assert patience == 127, patience
    print("test_plateau_window_medium_training OK")


def test_plateau_window_long_training():
    # 091116b6-style 4378 steps: warmup=656, patience=(4378-656)×0.15=558
    warmup, patience = grpo_plateau_window(4378)
    assert warmup == 656, warmup
    assert patience == 558, patience
    print("test_plateau_window_long_training OK")


def test_plateau_window_env_override():
    # Env var should override scaling
    os.environ["TRAINING_GRPO_PLATEAU_WARMUP_STEPS"] = "200"
    os.environ["TRAINING_GRPO_PLATEAU_PATIENCE_STEPS"] = "300"
    try:
        warmup, patience = grpo_plateau_window(4378)
        assert warmup == 200, warmup
        assert patience == 300, patience
    finally:
        os.environ.pop("TRAINING_GRPO_PLATEAU_WARMUP_STEPS", None)
        os.environ.pop("TRAINING_GRPO_PLATEAU_PATIENCE_STEPS", None)
    print("test_plateau_window_env_override OK")


def test_plateau_window_zero_total_steps():
    # Defensive: total_steps=0 still returns valid floor
    warmup, patience = grpo_plateau_window(0)
    assert warmup == 50, warmup
    assert patience == 50, patience  # (0-50)×0.15 = -7 → max(50, -7) = 50
    print("test_plateau_window_zero_total_steps OK")


def test_plateau_window_partial_env_override():
    # Only warmup env set; patience scales
    os.environ["TRAINING_GRPO_PLATEAU_WARMUP_STEPS"] = "100"
    try:
        warmup, patience = grpo_plateau_window(4378)
        assert warmup == 100, warmup
        # patience = (4378-100)×0.15 = 641
        assert patience == 641, patience
    finally:
        os.environ.pop("TRAINING_GRPO_PLATEAU_WARMUP_STEPS", None)
    print("test_plateau_window_partial_env_override OK")


def test_plateau_stop_pre_warmup_no_fire():
    # current_step < warmup → never fires
    new_best, new_step, stop = maybe_grpo_plateau_stop(
        current_step=100, current_proxy=-1.0,
        best_proxy=-0.5, best_step=50,
        warmup_steps=500, patience_steps=500,
    )
    assert stop is False
    assert (new_best, new_step) == (-0.5, 50)  # unchanged pre-warmup
    print("test_plateau_stop_pre_warmup_no_fire OK")


def test_plateau_stop_seeds_best():
    # Past warmup, no prior best → seeds with current
    new_best, new_step, stop = maybe_grpo_plateau_stop(
        current_step=600, current_proxy=-1.2,
        best_proxy=None, best_step=0,
        warmup_steps=500, patience_steps=500,
    )
    assert (new_best, new_step, stop) == (-1.2, 600, False)
    print("test_plateau_stop_seeds_best OK")


def test_plateau_stop_updates_best_on_improvement():
    new_best, new_step, stop = maybe_grpo_plateau_stop(
        current_step=800, current_proxy=-0.8,  # better than -1.0
        best_proxy=-1.0, best_step=600,
        warmup_steps=500, patience_steps=500,
    )
    assert (new_best, new_step, stop) == (-0.8, 800, False)
    print("test_plateau_stop_updates_best_on_improvement OK")


def test_plateau_stop_fires_after_patience():
    # best at step 600, current at 1101 (gap=501 > patience=500), no improvement
    new_best, new_step, stop = maybe_grpo_plateau_stop(
        current_step=1101, current_proxy=-1.5,  # worse than best
        best_proxy=-1.0, best_step=600,
        warmup_steps=500, patience_steps=500,
    )
    assert stop is True
    # Best preserved (caller uses it for logging)
    assert (new_best, new_step) == (-1.0, 600)
    print("test_plateau_stop_fires_after_patience OK")


def test_plateau_stop_within_patience_no_fire():
    # gap = 1099 - 600 = 499 < patience=500 → no fire yet
    new_best, new_step, stop = maybe_grpo_plateau_stop(
        current_step=1099, current_proxy=-1.5,
        best_proxy=-1.0, best_step=600,
        warmup_steps=500, patience_steps=500,
    )
    assert stop is False
    print("test_plateau_stop_within_patience_no_fire OK")


def test_plateau_stop_disabled_via_env():
    os.environ["TRAINING_GRPO_PLATEAU_ENABLED"] = "0"
    try:
        # Even with patience exceeded, env disable bypasses everything
        new_best, new_step, stop = maybe_grpo_plateau_stop(
            current_step=2000, current_proxy=-1.5,
            best_proxy=-1.0, best_step=500,
            warmup_steps=500, patience_steps=500,
        )
        assert stop is False
        assert (new_best, new_step) == (-1.0, 500)
    finally:
        os.environ.pop("TRAINING_GRPO_PLATEAU_ENABLED", None)
    print("test_plateau_stop_disabled_via_env OK")


def test_plateau_stop_none_proxy_no_fire():
    # Empty rolling window → no proxy → no-op
    new_best, new_step, stop = maybe_grpo_plateau_stop(
        current_step=1500, current_proxy=None,
        best_proxy=-1.0, best_step=500,
        warmup_steps=500, patience_steps=500,
    )
    assert stop is False
    assert (new_best, new_step) == (-1.0, 500)
    print("test_plateau_stop_none_proxy_no_fire OK")


def test_phase1_no_max_length():
    data = [{"instruct": "hi", "output": "yo"}] * 10
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    try:
        profile = compute_profile_phase1(
            raw_path=path,
            fields={"instruct": "instruct", "output": "output"},
            max_length=None,
            task_type="InstructTextTask",
        )
        assert profile["est_truncation_rate"] == 0.0
        assert profile["max_length_at_estimate"] is None
    finally:
        os.unlink(path)
    print("test_phase1_no_max_length OK")


if __name__ == "__main__":
    test_quantiles()
    test_dominant_script_thai()
    test_dominant_script_latin()
    test_dominant_script_cjk()
    test_dominant_script_empty()
    test_gather_field_stats()
    test_gather_field_stats_missing_field()
    test_estimate_truncation_rate()
    test_estimate_truncation_rate_empty()
    test_phase1_thai_dataset()
    test_phase1_disabled()
    test_phase1_missing_file()
    test_phase1_no_max_length()
    test_pretrigger_fires_on_high_truncation()
    test_pretrigger_skips_when_low_truncation()
    test_pretrigger_skips_single_stage()
    test_pretrigger_skips_when_estimate_at_other_length()
    test_pretrigger_skips_empty_profile()
    test_pretrigger_disabled_via_env()
    test_io_jaccard_overlap()
    test_io_jaccard_empty_data()
    test_heuristic_cot()
    test_heuristic_math()
    test_heuristic_code()
    test_heuristic_empty()
    test_near_dup_with_dups()
    test_near_dup_no_dups()
    test_near_dup_empty()
    test_train_dev_jaccard_overlap()
    test_train_dev_jaccard_disjoint()
    test_train_dev_jaccard_empty()
    test_phase2_overlapping_train_dev()
    test_phase2_disabled()
    test_phase2_missing_file()
    test_plateau_override_fires_on_high_dup()
    test_plateau_override_fires_on_high_overlap()
    test_plateau_override_skips_clean_profile()
    test_plateau_override_skips_empty_profile()
    test_plateau_override_disabled_via_env()
    test_plateau_override_uses_base_tolerance_env()
    test_fields_for_task_instruct()
    test_fields_for_task_dpo()
    test_fields_for_task_grpo()
    test_fields_for_task_missing_schema()
    test_per_sample_tokens_instruct()
    test_per_sample_tokens_dpo()
    test_per_sample_tokens_grpo()
    test_per_sample_tokens_empty()
    test_per_sample_tokens_max_length_cap()
    test_batch_adjust_reduces_when_tokens_long()
    test_batch_adjust_no_op_on_healthy_dpo()
    test_batch_adjust_no_change_when_tokens_short()
    test_batch_adjust_preserves_effective_batch()
    test_batch_adjust_fail_soft_empty_profile()
    test_batch_adjust_disabled_via_env()
    test_batch_adjust_min_pd_floor()
    test_plateau_override_skips_dpo()
    test_plateau_override_skips_grpo()
    test_plateau_override_fires_on_instruct()
    test_detect_target_language_korean()
    test_detect_target_language_russian()
    test_detect_target_language_falls_back_to_data()
    test_lr_multiplier_cross_lingual()
    test_lr_multiplier_no_op_for_latin()
    test_lr_multiplier_disabled_via_env()
    test_lr_multiplier_custom_value()
    test_quick_script_detect_thai()
    test_quick_script_detect_latin()
    test_quick_script_detect_missing_file()
    test_lr_multiplier_quick_detect_thai()
    test_estimate_dedupe_instruct_high_dup()
    test_estimate_dedupe_dpo_unique_chosen()
    test_estimate_dedupe_full_scan_accuracy()
    test_estimate_dedupe_dpo_shared_prompt_response()
    test_estimate_dedupe_unique()
    test_subsample_fires_on_high_dedupe()
    test_subsample_skips_low_dedupe()
    test_subsample_min_n_floor()
    test_subsample_disabled_via_env()
    test_plateau_window_short_training()
    test_plateau_window_medium_training()
    test_plateau_window_long_training()
    test_plateau_window_env_override()
    test_plateau_window_zero_total_steps()
    test_plateau_window_partial_env_override()
    test_grpo_proxy_basic()
    test_grpo_proxy_kl_drift_detection()
    test_grpo_proxy_empty()
    test_plateau_stop_pre_warmup_no_fire()
    test_plateau_stop_seeds_best()
    test_plateau_stop_updates_best_on_improvement()
    test_plateau_stop_fires_after_patience()
    test_plateau_stop_within_patience_no_fire()
    test_plateau_stop_disabled_via_env()
    test_plateau_stop_none_proxy_no_fire()
    print("\nAll tests passed.")
