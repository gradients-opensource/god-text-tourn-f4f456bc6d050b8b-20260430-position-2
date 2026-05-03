DPO = "dpo"
GRPO = "grpo"
INSTRUCT = "instruct"
import re
from huggingface_hub import HfApi
from transformers import AutoConfig
import glob
from safetensors.torch import load_file
from pathlib import Path
import torch
import os
import json
import torch

MODEL_CONFIG = {
    "facebook/opt-1.3b": {"model_size": 1_300_000_000},
    "facebook/opt-3b": {"model_size": 3_000_000_000},
    "facebook/opt-6.7b": {"model_size": 6_700_000_000},
    "facebook/opt-13b": {"model_size": 13_000_000_000},
    "EleutherAI/gpt-neo-1.3B": {"model_size": 1_300_000_000},
    "EleutherAI/gpt-neo-125m": {"model_size": 125_000_000},
    "bigscience/bloom-560m": {"model_size": 560_000_000},
    "TinyLlama/TinyLlama_v1.1": {"model_size": 1_100_000_000},
}

hf_api = HfApi()


def get_model_architecture(model_path: str) -> str:
    try:
        config = AutoConfig.from_pretrained(model_path)
        architectures = config.architectures
        if len(architectures) > 1:
            return "Multiple architectures"
        return architectures[0].strip().lower()
    except:
        return "Unknown"


def get_model_native_context(model_path: str, fallback: int = 2048) -> int:
    """Return the model's native trained context length.

    Reads `max_position_embeddings` (or equivalent) from the model's
    config.json. This is the sequence length the model was trained on —
    tokenizing / training beyond this causes position embedding
    extrapolation which degrades quality (esp. for absolute position
    encodings; RoPE-based models handle it better but still suboptimal).

    Returns `fallback` if the config can't be read.
    """
    try:
        config = AutoConfig.from_pretrained(model_path)
        # Try common attribute names across model families
        for attr in ("max_position_embeddings", "n_positions",
                     "seq_length", "max_seq_len"):
            val = getattr(config, attr, None)
            if val is not None and int(val) > 0:
                return int(val)
        return fallback
    except Exception:
        return fallback


def get_use_liger(architecture: str) -> str:
    if architecture.lower() in [
        "qwen2forcausallm",
        "llamaforcausallm",
        "gemma2forcausallm",
        "mixtralforcausallm",
        "mistralforcausallm",
        "qwen3forcausallm",
        "phi3forcausallm",
        "gemmaforcausallm",
    ]:
        return "True"
    else:
        return "False"


def count_params_from_safetensors(model_dir):
    total_params = 0
    shards = glob.glob(os.path.join(model_dir, "*.safetensors"))
    if not shards:
        return None

    for shard_path in shards:
        print(f"Loading shard: {shard_path}")
        tensors = load_file(shard_path)
        total_params += sum(v.numel() for v in tensors.values())

    return total_params


def count_params_from_bin(model_dir):
    total_params = 0
    shards = glob.glob(os.path.join(model_dir, "*.bin"))
    if not shards:
        return None

    for shard_path in shards:
        print(f"Loading shard: {shard_path}")
        try:
            state_dict = torch.load(shard_path, map_location="cpu")
            total_params += sum(v.numel() for v in state_dict.values())
        except Exception as e:
            print(f"cannot load {shard_path}: {e}")
            continue

    return total_params


def get_model_size_from_local_path(model_path: str) -> int:
    size = count_params_from_safetensors(model_path)
    if size is not None and size > 1000:
        print(f"Model size from safetensors: {size}")
        return size
    size = count_params_from_bin(model_path)
    if size is not None and size > 1000:
        print(f"Model size from bin: {size}")
        return size
    return None


def get_gpu_count():
    """Return number of visible GPUs, defensive against NVML init failures.

    Order of preference:
    1. `torch.cuda.device_count()` — fastest, normal path.
    2. `nvidia-smi -L` line count — fallback when PyTorch's NVML init
       fails (observed on .196 post-rebuild: nvidia-smi works at host
       level but PyTorch can't initialize NVML library, so torch returns
       0 even on a 4-GPU host). Without this fallback, `gpu_nums=0`
       propagates to `torchrun --nproc_per_node=0` and crashes with
       `AssertionError: local_world_size > 0`.
    3. `CUDA_VISIBLE_DEVICES` env var — last-resort parse.
    4. Hard floor at 1 — never return 0 to avoid generating invalid
       torchrun commands. Caller can override via `TRAINING_GPU_COUNT`
       env if needed.
    """
    # Allow explicit env override (debugging or non-CUDA runs)
    _override = os.environ.get("TRAINING_GPU_COUNT")
    if _override:
        try:
            return max(1, int(_override))
        except (TypeError, ValueError):
            pass

    try:
        n = int(torch.cuda.device_count())
        if n > 0:
            return n
    except Exception as exc:
        print(f"[gpu-count] torch.cuda.device_count failed: {exc}", flush=True)

    # Fallback 1: nvidia-smi
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            n = sum(1 for line in result.stdout.splitlines() if line.startswith("GPU "))
            if n > 0:
                print(
                    f"[gpu-count] torch.cuda returned 0 but nvidia-smi sees {n} GPUs "
                    f"— using nvidia-smi count (NVML init likely broken in this image)",
                    flush=True,
                )
                return n
    except Exception as exc:
        print(f"[gpu-count] nvidia-smi fallback failed: {exc}", flush=True)

    # Fallback 2: CUDA_VISIBLE_DEVICES
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        n = sum(1 for tok in cvd.split(",") if tok.strip())
        if n > 0:
            print(
                f"[gpu-count] using CUDA_VISIBLE_DEVICES count={n}",
                flush=True,
            )
            return n

    # Final floor — never return 0 (would crash torchrun)
    print(
        "[gpu-count] all detection paths failed — defaulting to 1 to avoid "
        "torchrun --nproc_per_node=0 crash. Set TRAINING_GPU_COUNT env to override.",
        flush=True,
    )
    return 1


def get_model_num_params(model_id: str, model_path: str) -> int:
    if model_id in MODEL_CONFIG:
        return MODEL_CONFIG[model_id]["model_size"]
    try:
        size = get_model_size_from_local_path(model_path)
        if size is not None:
            return size
        raise Exception(f"Cannot get model size from {model_path}")

    except Exception as e:
        print(f"Error getting model size from safetensors: {e}")
        try:
            model_size = re.search(r"(\d+)(?=[bB])", model_id)
            model_size = (
                int(model_size.group(1)) * 1_000_000_000 if model_size else None
            )
            print(f"Model size from regex: {model_size}")
            return model_size
        except Exception as e:
            print(f"Error getting model size from regex: {e}")
            return None


def disable_flash_attention(architecture: str, model: str) -> str:
    if model == "microsoft/phi-2":  
        return "True"
    if "falcon-rw" in model.lower():  # ex, tiiuae/falcon-rw-1b
        return "True"
    # if model == "databricks/dolly-v2-3b":
    #    return "True"
    if architecture.strip().lower() in ["gptneoforcausallm", "bloomforcausallm", "gptossforcausallm"]:
        return "True"
    else:
        return "False"


def get_use_vllm(architecture: str, model: str) -> str:
    if model in [
        "Eurdem/Defne_llama3_2x8B",
        "heegyu/WizardVicuna-open-llama-3b-v2",
        "openlm-research/open_llama_3b",
        "TitanML/tiny-mixtral",
        "dunzhang/stella_en_1.5B_v5",
        "oopsung/llama2-7b-n-ox-test-v1",
        "microsoft/phi-2",
        "databricks/dolly-v2-3b",
    ]:
        return False
    if "falcon-rw" in model.lower():
        return False

    if architecture in ["gptneoforcausallm", "bloomforcausallm"]:
        return False
    else:
        return True


def get_gradient_checkpointing(model: str) -> str:
    if "falcon-rw" in model.lower():
        return "False"
    return "True"


def get_data_size(data_path: str) -> int:
    with open(data_path, "r") as f:
        data = json.load(f)
    return len(data)
