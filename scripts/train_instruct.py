from typing import Dict, Optional
import math
import requests
import json
import random

# Disable optional DeepSpeed import BEFORE any HuggingFace imports to prevent
# triton driver detection crash ("0 active drivers") in subprocess.
from transformers_runtime import maybe_disable_optional_deepspeed
maybe_disable_optional_deepspeed()

# Initialize CUDA early to prevent deepspeed/triton driver detection failures
import torch
if torch.cuda.is_available():
    torch.cuda.init()

from utility import log_info, MyDataset, train_with_oom_retry
from transformers.trainer_utils import get_last_checkpoint
from transformers import AutoTokenizer, BitsAndBytesConfig
import transformers
from transformers.trainer_utils import is_main_process
from dataclasses import dataclass, field
from transformers import Trainer
from customized_trainer import resize_if_needed, set_generation_config, CustomEvalSaveCallback, WhenToEvalHandler, init_wandb

# from packing.packed_dataset import PackedDataset
from transformers import (
    Trainer,
    TrainingArguments,
)

import os
import datetime
import shutil
from huggingface_hub import HfApi
from typing import Callable, Optional
import bitsandbytes as bnb
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import yaml
from state_manager import get_state, set_state

LOCAL_RANK = int(os.getenv("LOCAL_RANK", "0"))


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    request_path: Optional[str] = field(default=None)
    packing: Optional[bool] = field(default=False)
    max_packed_size: Optional[int] = field(default=-1)
    use_liger: Optional[bool] = field(default=False)
    use_lora: Optional[bool] = field(default=False)
    disable_fa: Optional[bool] = field(default=False)
    use_attn_implementation: Optional[str] = field(default="")

@dataclass
class LoraArguments:
    lora_r: int = 128
    lora_alpha: int = 512
    lora_dropout: float = 0.1
    lora_target_modules: str = "all"  # all for all linear; "q_proj v_proj"
    lora_weight_path: str = ""
    lora_bias: str = "none"
    q_lora: bool = False
    
    
def find_all_linear_names(model):
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, bnb.nn.Linear4bit) or isinstance(module, torch.nn.Linear):
            names = name.split(".")
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if "lm_head" in lora_module_names:  # needed for 16-bit
        lora_module_names.remove("lm_head")
    return list(lora_module_names)


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    lora_param_count = 0
    all_param = 0
    embedding_lm_head_param_count = 0
    for name, param in model.named_parameters():
        num_params = param.numel()
        # if using DS Zero 3 and the weights are initialized empty
        if num_params == 0 and hasattr(param, "ds_numel"):
            num_params = param.ds_numel

        all_param += num_params
        if param.requires_grad:
            log_info(f"trainable: {name}, num_params: {num_params}")
            if "lm_head" in name or "embed_tokens" in name:
                embedding_lm_head_param_count += num_params
            else:
                lora_param_count += num_params
    trainable_params = embedding_lm_head_param_count + lora_param_count
    log_info(
        f"all params: {all_param:,d} || trainable params: {trainable_params:,d} || trainable%: {100 * trainable_params / all_param}"
    )
    log_info(
        f"embedding_lm_head_param_count: {embedding_lm_head_param_count} = {embedding_lm_head_param_count * 100 / all_param} %"
    )
    log_info(
        f"loara_param: {lora_param_count} = {lora_param_count * 100 / all_param} %"
    )
    

def load_lora_model(training_args: TrainingArguments, model_path: str, lora_args: LoraArguments, token_nums: int, lora_model_path: str = None):
    """Load model with LoRA.

    Args:
        model_path: Base model path (always the original pre-trained model).
        lora_model_path: Optional path to an existing LoRA adapter. If provided,
            resumes from that adapter (used by refinement phases). If None,
            creates a fresh LoRA adapter (normal training from scratch).
    """
    if training_args.use_liger:
        from liger_kernel.transformers import AutoLigerKernelForCausalLM
        model_class = AutoLigerKernelForCausalLM
    else:
        model_class = transformers.AutoModelForCausalLM

    model = model_class.from_pretrained(
        model_path,
        attn_implementation="flash_attention_2" if not training_args.disable_fa else "eager",
        torch_dtype=torch.bfloat16,
        quantization_config=(
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                attn_implementation="flash_attention_2" if not training_args.disable_fa else "eager",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            if lora_args.q_lora
            else None
        ),
    )

    if lora_args.q_lora:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=training_args.gradient_checkpointing
        )

    # Resume from existing adapter OR create fresh one
    if lora_model_path:
        # Refinement path: load pre-trained adapter, continue training on it
        from peft import PeftModelForCausalLM
        log_info(f"Loading existing LoRA adapter from {lora_model_path}")
        model = PeftModelForCausalLM.from_pretrained(
            model, lora_model_path, is_trainable=True
        )
    else:
        # Fresh LoRA adapter
        if lora_args.lora_target_modules == "all":
            target_modules = find_all_linear_names(model)
        else:
            modules = lora_args.lora_target_modules.split(" ")
            target_modules = [mod.strip() for mod in modules if len(mod.strip()) > 0]

        lora_config = LoraConfig(
            r=lora_args.lora_r,
            lora_alpha=lora_args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_args.lora_dropout,
            bias=lora_args.lora_bias,
            task_type="CAUSAL_LM",
            # modules_to_save=["lm_head", "embed_tokens"],  # because we retrain the embedding
        )

        model = get_peft_model(model, lora_config)

    if training_args.gradient_checkpointing:
        model.enable_input_require_grads()

    model.config.use_cache = False
    # Activate computing load balancing loss iin MixtralForCausalLM
    if hasattr(model.config, "output_router_logits"):
        setattr(model.config, "output_router_logits", True)

    print_trainable_parameters(model)
    return model


def load_model(training_args: TrainingArguments, model_path: str, token_nums: int):
    model_class = transformers.AutoModelForCausalLM
    
    if training_args.use_liger:
        from liger_kernel.transformers import AutoLigerKernelForCausalLM

        log_info("---------------using LIGER------------")
        model_class = AutoLigerKernelForCausalLM
    
    attn_implementation="flash_attention_2" if not training_args.disable_fa else "eager"
    if training_args.use_attn_implementation:
        attn_implementation = training_args.use_attn_implementation
        log_info(f"Using {attn_implementation} as the attention implementation")
    log_info(f"Using attn_implementation: {attn_implementation}")
    
    model = model_class.from_pretrained(
        model_path,
        # trust_remote_code=True, remove this because we already filter the model architecture, it will not be used with liger-kernel 
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    )
    # model.resize_token_embeddings(token_nums)
    return model


def get_max_length_config():
    config_path = "test_axolotl.yml"
    with open(config_path, "r") as file:
        config_dict = yaml.safe_load(file)
    return config_dict["sequence_len"]


def main():
    """Format of training requests"""
    argument_parser = transformers.HfArgumentParser((TrainingArguments, LoraArguments))
    (training_args, lora_args) = argument_parser.parse_args_into_dataclasses()
    train_info = json.load(open(training_args.request_path, "r"))
    train_request = train_info["train_request"]
    # log_info(f"Training request: {train_request}", "start")
    task_id = train_request["task_id"]

    tokenizer = AutoTokenizer.from_pretrained(train_request["model_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # wandb_init_success = init_wandb(train_request)
    # if not wandb_init_success:
    #     log_info("WANDB_API_KEY is not set, do not report to wandb")
    #     training_args.report_to = "none"    
    # else:
    #     log_info("WANDB_API_KEY is provided, we will report to wandb")
    #     training_args.report_to = "wandb"
        
    max_length = get_max_length_config()
    if "max_length" in train_request:
        max_length = train_request["max_length"]

    # we already tokenize the data and save it to train_tokenized.json and dev_tokenized.json
    train_ds = MyDataset(
        tokenizer,
       f"datasets/train_tokenized_{task_id}.json",
        max_length
    )

    dev_ds = MyDataset(
        tokenizer,
        f"datasets/dev_tokenized_{task_id}.json",
        max_length
    )
    log_info(f"train_size: {len(train_ds)}; dev_size: {len(dev_ds)}")

    # ── Cross-lingual detection (Instruct only) ──────────────────────────
    # Measures tokenizer fertility (tokens/char) on a small sample of
    # RAW training text. High fertility (>0.5) indicates the base
    # tokenizer encodes this dataset inefficiently → cross-lingual
    # mismatch (e.g. 9478691a: Italian Llama on Thai data, fertility 1.6+).
    #
    # On detection: set a shared-state flag so text_trainer.py's refinement
    # phase can opt-out. Refinement's low-LR polish consistently doesn't
    # help cross-lingual cases (sparse in-language dev set overfit), so
    # skipping it frees budget for main training where adaptation happens.
    #
    # Safe-by-default: any failure in detection path falls back to normal
    # (non-cross-lingual) behavior. Env override
    # TRAINING_CROSS_LINGUAL_DETECTION=false disables entirely.
    if os.getenv("TRAINING_CROSS_LINGUAL_DETECTION", "true").lower() not in (
        "0", "false", "no"
    ):
        try:
            from cross_lingual_detector import detect_cross_lingual

            # Sample raw text from the pre-tokenized dataset file.
            # Concatenate ALL text fields per sample (instruct + output +
            # input) so fertility reflects the full target-language content,
            # not just the (often short, Latin-prefixed) prompt field.
            # Observed 9478691a: instruct="CNN คือโมเดลอะไร" (short) while
            # output is the long Thai explanation — using instruct only
            # gave fertility 0.431, missing the threshold.
            _raw_path = f"datasets/train_{task_id}.json"
            _text_samples: list = []
            try:
                with open(_raw_path, "r", encoding="utf-8") as _f:
                    _raw = json.load(_f)
                for _item in _raw[:30]:
                    if not isinstance(_item, dict):
                        continue
                    _parts = []
                    for _field in ("instruct", "instruction", "input", "output"):
                        _val = _item.get(_field)
                        if isinstance(_val, str) and len(_val) >= 3:
                            _parts.append(_val)
                    if _parts:
                        _text_samples.append(" ".join(_parts))
            except Exception as _e:
                log_info(f"[CrossLingual] raw data sample skipped: {_e}")

            # Prefer model_name (HF ID like "DeepMount00/Llama-3-8b-Ita") over
            # model_path (local cache like "/cache/models/...") for catalog
            # lookup. Model_path falls through to "default" category even for
            # catalogued lang-specific models.
            _model_id_for_detect = (
                train_request.get("model_name") or train_request.get("model_path")
            )
            _fp = detect_cross_lingual(
                tokenizer,
                _text_samples,
                model_name=_model_id_for_detect,
            )
            log_info(f"[CrossLingual] detection: {_fp['reason']}")

            if _fp.get("is_cross_lingual"):
                # Signal to text_trainer.py via Redis state. Using a
                # namespaced key so we don't stomp on other state.
                # (get_state / set_state imported at module scope — don't
                # re-import locally or Python shadows the name function-wide.)
                try:
                    _s = get_state() or {}
                    _s["cross_lingual_detected"] = True
                    _s["cross_lingual_fertility"] = round(
                        float(_fp.get("fertility", 0.0)), 3
                    )
                    set_state(_s)
                    log_info(
                        f"[CrossLingual] flag set — refinement will be skipped "
                        f"(fertility={_fp.get('fertility'):.3f})"
                    )
                except Exception as _e:
                    log_info(f"[CrossLingual] state write failed: {_e}")
        except Exception as _e:
            log_info(f"[CrossLingual] detection bypassed (safe fallback): {_e}")

    donot_pack = False
    original_train_size = len(train_ds)
    original_steps = original_train_size // (
        training_args.per_device_train_batch_size
        * training_args.gradient_accumulation_steps
        * training_args.world_size
    )  # number of steps in the original training
    # min_steps here is per epoch
    if original_steps < train_request["min_steps"]:
        donot_pack = True
        log_info(f"original_steps: {original_steps} < min_steps: {train_request['min_steps']}, do not pack the dataset")

    min_data_size_num = (
        train_request["min_steps"]
        * training_args.per_device_train_batch_size
        * training_args.gradient_accumulation_steps
        * training_args.world_size
    )
    
        
    log_info(f"min_data_size_num: {min_data_size_num}; max_length: {max_length}")
    if training_args.packing and not donot_pack:
        from monkeypatch import monkey_patch_packing_for_model, PackedDataset
        log_info("Patching packing for model")

        monkey_patch_packing_for_model(train_request["model_path"])
        t1 = datetime.datetime.now()
        train_ds = PackedDataset(
            train_ds,
            tokenizer,
            max_input_length=max_length,
            max_packed_size=training_args.max_packed_size,
            min_item_num=min_data_size_num,
        )
        t2 = datetime.datetime.now()
        log_info(f"time for packing train_ds: {(t2 - t1).total_seconds()}")
        # Evaluate dev under packing first; guard against dev-collapse below.
        t1 = datetime.datetime.now()
        dev_ds_unpacked = dev_ds
        dev_ds_packed = PackedDataset(
            dev_ds,
            tokenizer,
            max_input_length=max_length,
            max_packed_size=training_args.max_packed_size,
        )
        t2 = datetime.datetime.now()
        log_info(f"time for packing dev_ds: {(t2 - t1).total_seconds()}")
        log_info(f"train_ds: {train_ds.stat()}")
        log_info(f"dev_ds: {dev_ds_packed.stat()}")

        # ── Dev-packing collapse guard ──
        # When dev samples are short and max_packed_size is large (high
        # compression ratio), the dev set collapses into very few groups
        # (seen 200 samples → 5 groups on b2e1d8c7). A 5-point eval signal
        # is statistical noise; best-checkpoint selection becomes unreliable.
        # Validator never packs at eval anyway (test_axolotl.yml
        # `eval_sample_packing: false`), so using unpacked dev here is
        # purely an internal training-time improvement with no compat risk.
        try:
            _min_dev_groups = int(os.getenv("TRAINING_MIN_DEV_PACKED_GROUPS", "20"))
        except (TypeError, ValueError):
            _min_dev_groups = 20
        if len(dev_ds_packed) < _min_dev_groups:
            log_info(
                f"[Dev Packing Guard] dev packed to {len(dev_ds_packed)} groups "
                f"(< {_min_dev_groups} threshold) — keeping unpacked "
                f"{len(dev_ds_unpacked)} samples for reliable eval signal"
            )
            dev_ds = dev_ds_unpacked
        else:
            dev_ds = dev_ds_packed

    log_info(f"world_size: {training_args.world_size}")
    # Use CEIL so our steps_per_epoch matches HF Trainer's len(dataloader) under the
    # default drop_last=False.  Floor division produced off-by-one (e.g., 97//2=48
    # while DataLoader yields 49 batches), which caused the WhenToEvalHandler epoch
    # trigger to fire 1 step BEFORE the real epoch boundary (48/96/144 instead of
    # 49/98/147) and made effective_epochs miscount on the 3x schedule.
    _batch_total = (
        training_args.per_device_train_batch_size
        * training_args.gradient_accumulation_steps
        * training_args.world_size
    )
    total_steps_per_epoch = math.ceil(len(train_ds) / _batch_total) if _batch_total > 0 else 0
    log_info(f"total_steps_per_epoch: {total_steps_per_epoch}")
    # consider reducing the batch_size if it is quite big
    # num_steps = len(train_ds) * training_args.num_train_epochs / (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * training_args.world_size)
    # num_steps > min_step ->
    # Floor on batch reduction — avoid pathological batch=1 SGD noise on
    # extremely small datasets. Below 4 the gradient variance per step is
    # high enough that training becomes unstable / slow to converge despite
    # having many steps. 4 is a conservative but effective floor.
    MIN_BATCH_FLOOR = 4

    # ── Dataset-aware min_steps cap ──
    # The raw min_steps from config (e.g., 140 = hours × checking_step) is a
    # TARGET for normal-sized datasets where `checking_step`-based exploration
    # makes sense. For small datasets where demanding that many steps would
    # require batch < MIN_BATCH_FLOOR, we cap min_steps by physical reality:
    #
    #   effective_min_steps = min(raw_min_steps, dataset_size / MIN_BATCH_FLOOR)
    #
    # This keeps the formula's intent (enable exploration headroom) when the
    # dataset supports it, but gracefully degrades for tiny datasets instead
    # of forcing an unachievable target.
    raw_min_steps = train_request["min_steps"]
    max_practical_steps = max(1, len(train_ds) // MIN_BATCH_FLOOR)
    effective_min_steps = min(raw_min_steps, max_practical_steps)

    if effective_min_steps != raw_min_steps:
        log_info(
            f"min_steps capped: raw={raw_min_steps} (config target), "
            f"max_practical={max_practical_steps} (= dataset_size // {MIN_BATCH_FLOOR}), "
            f"effective={effective_min_steps}"
        )

    max_batch_size_theory = len(train_ds) / (
        training_args.gradient_accumulation_steps
        * training_args.world_size
        * effective_min_steps
    )
    max_batch_size_theory = int(max_batch_size_theory)
    if max_batch_size_theory == 0:
        max_batch_size_theory = 1

    original_batch_size = training_args.per_device_train_batch_size
    if training_args.per_device_train_batch_size > max_batch_size_theory:
        # if batch_size is quite big set it to this value to make sure that we have at least min_steps
        if train_request.get("adjust_batch_size", True):
            # Safety floor — with dataset-aware min_steps cap above, this
            # should rarely kick in. Kept as belt-and-braces against extreme
            # edge cases (e.g., dataset with only a handful of samples).
            adjusted_batch = max(MIN_BATCH_FLOOR, max_batch_size_theory)
            # But never increase above current (we only REDUCE here).
            adjusted_batch = min(adjusted_batch, training_args.per_device_train_batch_size)

            _floor_note = ""
            if adjusted_batch > max_batch_size_theory:
                _floor_note = f" (floored from {max_batch_size_theory} to avoid batch < {MIN_BATCH_FLOOR})"
            log_info(
                f"batch_size ({training_args.per_device_train_batch_size}) is quite big, "
                f"reducing it to {adjusted_batch}{_floor_note}"
            )
            training_args.per_device_train_batch_size = adjusted_batch
            # need to update total_steps_per_epoch (ceil — see note at first computation)
            _batch_total = (
                training_args.per_device_train_batch_size
                * training_args.gradient_accumulation_steps
                * training_args.world_size
            )
            total_steps_per_epoch = math.ceil(len(train_ds) / _batch_total) if _batch_total > 0 else 0
            log_info(f"updated total_steps_per_epoch: {total_steps_per_epoch}")

    # Strategy 1' — token-aware batch sizing. Trades per_device_batch for
    # grad_accum based on profile.est_token_p99 so per-step token compute
    # is bounded. Effective batch invariant. Reduce-only, fail-soft.
    try:
        from dataset_profiler import maybe_adjust_batch_for_tokens
        _profile = (get_state() or {}).get("dataset_profile") or {}
        if _profile:
            _old_pd = training_args.per_device_train_batch_size
            _old_ga = training_args.gradient_accumulation_steps
            _new_pd, _new_ga = maybe_adjust_batch_for_tokens(
                per_device_batch=_old_pd,
                grad_accum=_old_ga,
                profile=_profile,
                task_type="InstructTextTask",
                max_length=train_request.get("max_length"),
            )
            if (_new_pd, _new_ga) != (_old_pd, _old_ga):
                training_args.per_device_train_batch_size = _new_pd
                training_args.gradient_accumulation_steps = _new_ga
                _batch_total = _new_pd * _new_ga * training_args.world_size
                total_steps_per_epoch = (
                    math.ceil(len(train_ds) / _batch_total) if _batch_total > 0 else 0
                )
                log_info(
                    f"[token-aware-batch] pd={_old_pd}->{_new_pd}, "
                    f"ga={_old_ga}->{_new_ga} (effective {_old_pd * _old_ga} -> "
                    f"{_new_pd * _new_ga}); total_steps_per_epoch={total_steps_per_epoch}"
                )
    except Exception as _exc:
        log_info(f"[token-aware-batch] skipped (fail-soft): {_exc}")

    if training_args.use_lora:
        # Pass lora_model_path if refinement wants to resume from existing adapter
        lora_model_path = train_request.get("lora_model")
        model = load_lora_model(training_args, train_request["model_path"], lora_args, len(tokenizer), lora_model_path=lora_model_path)
    else:
        model = load_model(training_args, train_request["model_path"], len(tokenizer))
        # some model need to resize the token embeddings or encounter the size mismatch error; only for full-weight models
        resize_if_needed(train_request["model_name"], model, len(tokenizer))
    
    try:
        model.config.use_cache = False
    except:
        pass
    
    # some model need to set the generation config or encounter the invalid generation config error
    set_generation_config(train_request["model_name"], model)

    # Check if this is the main process and create the output directory
    if is_main_process(LOCAL_RANK):  # Only create directory on main process
        os.makedirs(training_args.output_dir, exist_ok=True)
        log_info(f"Created output directory: {training_args.output_dir}")
    
    periodic_save_steps = train_request.get("periodic_save_steps", -1)
    log_info(f"periodic_save_steps: {periodic_save_steps}")
    training_args.save_only_model = True  # only save the model, not the optimizer
    
    max_steps = train_request.get("max_steps", -1)
    log_info(f"max_steps: {max_steps}")
    
    start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    state = get_state()
    state["train"]["start_train_time"] = start_time
    if is_main_process(LOCAL_RANK):
        set_state(state)
        
    # Recompute with ceil to stay consistent with HF Trainer's len(dataloader).
    # total_steps_all_epochs should equal state.max_steps (= num_epochs * ceil(N/batch))
    # so time estimates and callback schedules line up with actual training length.
    _batch_total = (
                training_args.per_device_train_batch_size
                * training_args.gradient_accumulation_steps
                * training_args.world_size
            )
    total_steps_per_epoch = math.ceil(len(train_ds) / _batch_total) if _batch_total > 0 else 0

    total_steps_all_epochs = total_steps_per_epoch * training_args.num_train_epochs
    log_info(f"total_steps_per_epoch: {total_steps_per_epoch}; total_steps_all_epochs: {total_steps_all_epochs}")
    
    success_file = os.path.join(training_args.output_dir, "success.txt")
    # remove the success file if it exists
    if is_main_process(LOCAL_RANK) and os.path.exists(success_file):
        os.remove(success_file)
    
    checking_step = train_request["checking_step"]
    if checking_step >= total_steps_per_epoch:
        checking_step = total_steps_per_epoch - 2
    # Safety: if dataset is so small that clamped checking_step <= 0, the
    # callback's `state.global_step == checking_step` condition never fires
    # (global_step starts at 1), causing the orchestrator to loop forever
    # since state["mode"] never transitions from "initial". Force checking
    # mode to "none" so this run behaves as a plain final run.
    if checking_step <= 0:
        log_info(f"checking_step clamped to {checking_step} (dataset too small) "
                 f"→ forcing checking_mode='none' to prevent orchestrator loop")
        train_request["checking_mode"] = "none"
        checking_step = max(1, total_steps_per_epoch)  # safe sentinel value

    # Early-stop patience — default 3 for main runs (rides out mid-epoch
    # spikes), but refinement passes 1 in train_request so any regression
    # after the polished starting point bails immediately.
    early_stop_patience = int(train_request.get("early_stop_patience", 3))
    log_info(f"early_stop_patience: {early_stop_patience}")

    # When True (refinement only), evals fire just once per epoch at the end,
    # so the model is judged after a full dataset pass.  Defaults False → main
    # run keeps its 3×/epoch schedule.
    eval_only_at_epoch_end = bool(train_request.get("eval_only_at_epoch_end", False))
    log_info(f"eval_only_at_epoch_end: {eval_only_at_epoch_end}")

    # Guard 9 adaptive epoch extension: when set, trainer stops past base
    # epoch on first epoch-boundary eval that doesn't improve. Default None
    # (disabled). Set by text_trainer.py final-run overrides when extending.
    adaptive_base_epochs = train_request.get("adaptive_base_epochs")
    if adaptive_base_epochs is not None:
        adaptive_base_epochs = int(adaptive_base_epochs)
    log_info(f"adaptive_base_epochs: {adaptive_base_epochs}")

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        callbacks=[
            CustomEvalSaveCallback(
                WhenToEvalHandler(train_request["end_time"], train_request["save_before_remaining_time"], periodic_save_steps=periodic_save_steps, steps_per_epoch=total_steps_per_epoch, max_steps=max_steps),
                train_request["submission_dir"],
                training_args.output_dir,
                train_request["model_name"],
                max_steps,
                checking_step=checking_step,
                total_steps_all_epochs=total_steps_all_epochs,
                end_time=train_request["end_time"],
                checking_mode=train_request.get("checking_mode", "none"),
                steps_per_epoch=total_steps_per_epoch,
                early_stop_patience=early_stop_patience,
                eval_only_at_epoch_end=eval_only_at_epoch_end,
                adaptive_base_epochs=adaptive_base_epochs,
                task_type="InstructTextTask",
            )
        ],
    )

    trainer.tokenizer = tokenizer
    # last_checkpoint = get_last_checkpoint(training_args.output_dir)
    # log_info(f"last_checkpoint: {last_checkpoint}")
    train_with_oom_retry(trainer)
    
    if is_main_process(LOCAL_RANK):
        success_file = os.path.join(training_args.output_dir, "success.txt")
        with open(success_file, "w") as f:
            f.write("Success")
    log_info("Training successfully done", "finish")

if __name__ == "__main__":
    main()
