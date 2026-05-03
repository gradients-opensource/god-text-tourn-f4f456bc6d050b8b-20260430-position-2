import os
from model_utility import (
    get_model_architecture,
    get_model_num_params,
    get_use_liger,
    disable_flash_attention,
    get_use_vllm,
    get_gradient_checkpointing,
    get_gpu_count,
    get_data_size,
)
from copy import deepcopy
from lrs_lookup import get_grpo_lr, get_grpo_python_lr
from llm_warmstart import try_llm_warmstart
allow_find_lk_lr = False

GRPO_CONFIG = {
    "0_1_b": {
        "lr": 8e-6,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 40,
        "vllm_gpu_memory_utilization": 0.4,
    },
    "1_2_b": {
        "lr": 8e-6,
        "distributed": "ddp",
        "gpu_count": 1,
        "batch_size": 40,
        "vllm_gpu_memory_utilization": 0.4,
    },
    "2_4_b": {
        "lr": 8e-6,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 42,
        "vllm_gpu_memory_utilization": 0.35,
        "use_lora": True,
    },
    "4_5_b": {
        "lr": 6e-6,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 42,
        "use_lora": True,
        "vllm_gpu_memory_utilization": 0.4,
    },
    "5_6_b": {
        "lr": 6e-6,
        "distributed": "ddp",
        "gpu_count": 2,
        "batch_size": 42,
        "use_lora": True,
        "vllm_gpu_memory_utilization": 0.4,
    },
    "6_9_b": {
        "lr": 6e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "batch_size": 24,
        "use_lora": True,
        "vllm_gpu_memory_utilization": 0.5,
    },
    "9_12_b": {
        "lr": 6e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 16,
        "vllm_gpu_memory_utilization": 0.6,
    },
    "12_15_b": {
        "lr": 5e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 2,
        "vllm_gpu_memory_utilization": 0.8,
    },
    "15_20_b": {
        "lr": 5e-6,
        "distributed": "ddp",
        "gpu_count": 4,
        "use_lora": True,
        "batch_size": 16,
        "vllm_gpu_memory_utilization": 0.6,
        "use_vllm": False,
    },
    "20_40_b": {
        "lr": 4e-6,
        "distributed": "ddp",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 16,
        "vllm_gpu_memory_utilization": 0.6,
        "use_vllm": False,
        "use_4bit": True,
    },
    "40_80_b": {
        "lr": 3e-6,
        "distributed": "ddp",
        "gpu_count": 8,
        "use_lora": True,
        "batch_size": 2,
        "vllm_gpu_memory_utilization": 0.7,
        "use_vllm": False,
        "use_4bit": True,
    },
}

for key in GRPO_CONFIG:
    GRPO_CONFIG[key]["label"] = key


def if_contain_slow_reward_function(dataset_type: dict) -> bool:
    reward_functions = dataset_type["reward_functions"]
    for reward_func in reward_functions:
        func_def = reward_func["reward_func"]
        keywords = [
            "import langcheck",
            "from langcheck",
            "import detoxify",
            "from detoxify",
            "import textstat",
            "from textstat",
        ]
        if any(keyword in func_def for keyword in keywords):
            return True
    return False


def get_grpo_config(param_nums: int) -> dict:
    if param_nums < 1_000_000_000:
        return GRPO_CONFIG["0_1_b"]
    elif param_nums < 2_000_000_000:
        return GRPO_CONFIG["1_2_b"]
    elif param_nums < 4_000_000_000:
        return GRPO_CONFIG["2_4_b"]
    elif param_nums < 5_000_000_000:
        return GRPO_CONFIG["4_5_b"]
    elif param_nums < 6_000_000_000:
        return GRPO_CONFIG["5_6_b"]
    elif param_nums < 9_000_000_000:
        return GRPO_CONFIG["6_9_b"]
    elif param_nums < 12_000_000_000:
        return GRPO_CONFIG["9_12_b"]
    elif param_nums < 15_000_000_000:
        return GRPO_CONFIG["12_15_b"]
    elif param_nums < 20_000_000_000:
        return GRPO_CONFIG["15_20_b"]
    elif param_nums < 40_000_000_000:
        return GRPO_CONFIG["20_40_b"]
    elif param_nums < 80_000_000_000:
        return GRPO_CONFIG["40_80_b"]
    else:
        print(f"Model size {param_nums} is not supported")
        return {
            "lr": 4e-5,
            "distributed": "ds",
            "gpu_count": 8,
            "batch_size": 6,
            "use_lora": True,
        }


def contain_python_execution(dataset_type: dict) -> bool:
    reward_functions = dataset_type["reward_functions"]
    for reward_func in reward_functions:
        func_def = reward_func["reward_func"]
        keywords = ["sat_reward_function", "ded_reward_function", "abd_reward_function"]
        if any(keyword in func_def for keyword in keywords):
            return True
    return False


def get_run_cmd(config: dict, gpu_nums: int):
    required_keys = [
        "epoch_num",
        "batch_size",
        "learning_rate",
        "min_lr_rate",
        "use_liger",
        "optimizer",
        "vllm_gpu_memory_utilization",
        "num_generations",
        "disable_fa",
        "beta",
    ]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Required key {key} not found in config")

    start_cmd = "python"
    run_type = config["distributed"]
    # if gpu_nums > 1 and run_type == "ddp":
    gpu_nums = get_gpu_count()
    start_cmd = f"torchrun --nproc_per_node={gpu_nums}"
    if run_type == "ds":
        start_cmd = f"deepspeed"

    template = (
        start_cmd
        + """ train_grpo.py \
    --request_path {request_path} \
    --bf16 True \
    --report_to wandb \
    --output_dir /workspace/data/trained_model \
    --num_train_epochs {epoch_num} \
    --per_device_train_batch_size {batch_size} \
    --per_device_eval_batch_size {eval_batch_size} \
    --gradient_accumulation_steps {gradient_accumulation_steps} \
    --eval_accumulation_steps 1 \
    --eval_strategy no \
    --save_strategy no \
    --logging_steps 5 \
    --learning_rate {learning_rate} \
    --weight_decay 0. \
    --warmup_steps 35 \
    --lr_scheduler_type cosine_with_min_lr \
    --lr_scheduler_kwargs "{\\"min_lr_rate\\": {min_lr_rate}}" \
    --tf32 True \
    --gradient_checkpointing {gradient_checkpointing} \
    --optim {optimizer} \
    --use_liger {use_liger} --num_generations {num_generations} --vllm_mode colocate --vllm_gpu_memory_utilization {vllm_gpu_memory_utilization} \
    --beta {beta} \
    --disable_fa {disable_fa}"""
    )

    if config.get("use_lora", False):
        template += (
            " --use_peft --lora_r 128 --lora_alpha 256 --lora_target_modules all-linear"
        )

    if config.get("use_vllm", True):
        template += " --use_vllm True"
    else:
        template += " --use_vllm False"

    if run_type == "ds":
        template = template + """ --deepspeed ds_config/zero3.json"""

    for key, value in config.items():
        template = template.replace("{" + key + "}", str(value))

    if config.get("tensor_parallel", False):
        template = template + f" --vllm_tensor_parallel_size {gpu_nums}"

    if config.get("use_4bit", False):
        template = (
            template
            + " --load_in_4bit True --use_bnb_nested_quant True --bnb_4bit_quant_type nf4"
        )
    return template


def get_training_json(train_info: dict) -> dict:
    model_name = train_info["model_name"]
    model_path = train_info["model_path"]
    model_architecture = get_model_architecture(model_path)
    param_nums = get_model_num_params(model_name, model_path)
    config = get_grpo_config(param_nums)
    print(f"config: {config}")
    run_config = {
        "epoch_num": 2,
        "batch_size": config["batch_size"],
        "learning_rate": config["lr"],
        "min_lr_rate": 0.25,
        "use_liger": get_use_liger(model_architecture),
        "optimizer": "paged_adamw_8bit",
        "use_lora": config.get("use_lora", False),
        "disable_fa": disable_flash_attention(model_architecture, model_name),
        "gpu_nums": config["gpu_count"],
        "output_dir": train_info["output_dir"],
        "request_path": train_info["request_path"],
        "distributed": config.get("distributed", "ddp"),
        "gradient_checkpointing": get_gradient_checkpointing(model_name),
        "gradient_accumulation_steps": 4,
        "vllm_gpu_memory_utilization": config.get("vllm_gpu_memory_utilization", 0.4),
        "num_generations": 2,
        "use_vllm": get_use_vllm(model_architecture, model_name),
        "tensor_parallel": config.get("tensor_parallel", False),
        "use_4bit": config.get("use_4bit", False),
        # β = KL coefficient during training. Default 0.04 (TRL default);
        # classifier may override via tier 1.5 for high-drift-risk tasks
        # (reward_hack / imbalanced_conflict → β 0.06-0.10 to reduce eval KL).
        "beta": 0.04,
    }

    if model_name == "OpenAssistant/oasst-sft-4-pythia-12b-epoch-3.5":
        run_config["use_lora"] = True

    if "starcoder" in model_name.lower():
        run_config["batch_size"] = int(run_config["batch_size"] / 1.5)

    train_request = deepcopy(train_info)
    train_request["save_before_remaining_time"] = 3
    train_request["min_steps"] = 100
    train_request["adjust_batch_size"] = False
    train_request["periodic_save_steps"] = -1

    if if_contain_slow_reward_function(train_info["dataset_type"]):
        train_request["save_before_remaining_time"] = 12
        if config["label"] == "0_1_b":
            run_config["batch_size"] = 8
        elif config["label"] == "1_2_b":
            run_config["batch_size"] = 10
        elif config["label"] == "2_4_b":
            run_config["batch_size"] = 16
        elif config["label"] == "4_5_b":
            run_config["batch_size"] = 16
        elif config["label"] == "5_6_b":
            run_config["batch_size"] = 16
        elif config["label"] == "6_9_b":
            run_config["batch_size"] = 16
            if (
                model_name == "unsloth/gemma-2-9b-it"
            ):  # encounter OOM error with batch_size 12
                run_config["batch_size"] = 8
        elif config["label"] == "9_12_b":
            run_config["batch_size"] = 16
        elif config["label"] == "12_15_b":
            run_config["batch_size"] = 2
        elif config["label"] == "15_20_b":
            run_config["batch_size"] = 2
        elif config["label"] == "20_40_b":
            run_config["batch_size"] = 16  # this is high because we use 4bit
        elif config["label"] == "40_80_b":
            run_config["batch_size"] = 2

        elif config["label"] == "13_15_b":
            run_config["batch_size"] = 12

    total_batch_size = run_config["batch_size"] * run_config["gpu_nums"]
    if total_batch_size < 64:
        run_config["gradient_accumulation_steps"] = min(4, int(64 / total_batch_size))

    run_config["eval_batch_size"] = 4
    if run_config["batch_size"] <= 4:
        run_config["eval_batch_size"] = 2

    if not config.get("use_vllm", True):
        run_config["use_vllm"] = False

    if train_info["find_lk_lr"]:
        # TIER 1: empirical lookup (disabled by default via allow_find_lk_lr=False,
        # preserved from winner base code — do not flip without testing).
        lookup_hit = False
        if allow_find_lk_lr:
            has_python_execution = contain_python_execution(train_info["dataset_type"])
            if not has_python_execution:
                lr = get_grpo_lr(model_name)
                print(f"Using lr from lk not python: {lr}", flush=True)
            else:
                lr = get_grpo_python_lr(model_name)
                print(f"Using lr from lk python: {lr}", flush=True)
            if lr is not None:
                print(f"Using lr from lk (tier 1): {lr}", flush=True)
                run_config["learning_rate"] = lr
                lookup_hit = True

        classifier_hit = False
        if not lookup_hit:
            # TIER 1.5: Reward-function classifier (NEW)
            # Static analysis of the GRPO reward mix to suggest both LR and
            # training β from a fingerprint of the reward landscape. All
            # 13 generic reward functions seen across 38 tournament tasks
            # are catalogued — coverage is ~100% for generic tasks.
            # Runs before LLM warmstart because it's deterministic and
            # incorporates reward-structure signal the LLM can't see.
            reward_fns = (train_info.get("dataset_type") or {}).get(
                "reward_functions", []
            )
            if reward_fns and os.getenv(
                "TRAINING_REWARD_CLASSIFIER_ENABLED", "true"
            ).lower() not in ("0", "false", "no"):
                try:
                    from reward_classifier import (
                        classify_reward_mix,
                        describe,
                        suggest_params,
                    )
                    fingerprint = classify_reward_mix(reward_fns)
                    classifier_params = suggest_params(
                        fingerprint,
                        model_size_b=(param_nums / 1e9) if param_nums else None,
                    )
                    if classifier_params is not None:
                        run_config["learning_rate"] = classifier_params["learning_rate"]
                        run_config["beta"] = classifier_params["beta"]
                        print(
                            f"[classifier] tier 1.5 hit: lr="
                            f"{classifier_params['learning_rate']:.2e} "
                            f"beta={classifier_params['beta']:.3f} "
                            f"({describe(fingerprint)})",
                            flush=True,
                        )
                        classifier_hit = True
                    else:
                        print(
                            f"[classifier] deferred to LLM warmstart: "
                            f"{describe(fingerprint)}",
                            flush=True,
                        )
                except Exception as exc:
                    print(
                        f"[classifier] error, falling through to warmstart: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )

        if not lookup_hit and not classifier_hit:
            # TIER 2: LLM warmstart fallback — unknown reward functions or
            # classifier disabled. Queries the decider sidecar for an LR.
            try:
                dataset_size = None
                try:
                    dataset_size = get_data_size(train_info["request_path"])
                except Exception as exc:
                    print(f"[warmstart] data size lookup failed: {exc}", flush=True)
                warmstart_lr = try_llm_warmstart(
                    model_name=model_name,
                    task_type="GrpoTask",
                    param_nums=param_nums,
                    dataset_size=dataset_size,
                    hours_to_complete=train_info.get("hours_to_complete"),
                )
            except Exception as exc:
                print(f"[warmstart] unexpected error, falling back: {exc}", flush=True)
                warmstart_lr = None

            if warmstart_lr is not None:
                print(f"Using lr from llm warmstart (tier 2): {warmstart_lr}", flush=True)
                run_config["learning_rate"] = warmstart_lr
            else:
                # TIER 3: tier-based config default (unchanged fallback)
                print(f"Using lr from config (tier 3): {run_config['learning_rate']}", flush=True)

        # Design 8: Conservative β floor for unknown reward landscape.
        # When reward classifier doesn't hit (unknown rewards or errors), β stays
        # at tier default 0.04 which is too weak vs validator's eval-time penalty
        # (BETA_GRPO=0.5). Bump to 0.06 floor — matches imbalanced_conflict anchor
        # strength. No-op when classifier already set higher β. Env disable:
        # set TRAINING_GRPO_BETA_FLOOR_UNKNOWN=0.04 (or lower) to revert.
        if not classifier_hit:
            _beta_floor = float(os.getenv("TRAINING_GRPO_BETA_FLOOR_UNKNOWN", "0.06"))
            _current_beta = run_config.get("beta", 0.04)
            if _current_beta < _beta_floor:
                run_config["beta"] = _beta_floor
                print(
                    f"[beta-floor] unknown landscape: β {_current_beta:.3f} -> "
                    f"{_beta_floor:.3f} (env TRAINING_GRPO_BETA_FLOOR_UNKNOWN)",
                    flush=True,
                )

    # Profile-driven LR multiplier (cross-lingual penalty etc).
    # Applied AFTER classifier/warmstart so it composes regardless of
    # which tier hit. Returns 1.0 (no-op) for plain Latin tasks.
    try:
        from dataset_profiler import lr_multiplier_for_profile
        from state_manager import get_state as _get_state
        _profile = (_get_state() or {}).get("dataset_profile") or {}
        _mult = lr_multiplier_for_profile(
            model_name, _profile,
            dataset_path=train_info.get("dataset"),
        )
        if _mult != 1.0:
            _old_lr = run_config["learning_rate"]
            run_config["learning_rate"] *= _mult
            print(
                f"[Profile-LR] cross-lingual detected → LR ×{_mult:.2f} "
                f"({_old_lr:.2e} → {run_config['learning_rate']:.2e})",
                flush=True,
            )
    except Exception as _exc:
        print(f"[Profile-LR] skipped (fail-soft): {_exc}", flush=True)

    run_config["learning_rate"] *= train_info["reg_ratio"]

    run_cmd = get_run_cmd(run_config, run_config["gpu_nums"])

    return {"train_request": train_request, "run_cmd": run_cmd}
