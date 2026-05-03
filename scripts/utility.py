from typing import Dict, Any
import yaml
from torch.utils.data import Dataset
from pathlib import Path
from transformers import AutoTokenizer
from typing import Callable
import torch
import logging
from datetime import datetime
import sys
import wandb
import random
import json
import requests
import os
import shutil
from transformers.trainer_utils import is_main_process

logger = logging.getLogger()
logger.setLevel(logging.INFO)
 # Create console handler
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
 # Create formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)
LOCAL_RANK = int(os.getenv("LOCAL_RANK", "0"))



def log_info(message: str, event_name: str = "print"):
    if is_main_process(LOCAL_RANK):
        logger.info(f"{event_name}: {message}")
    # wandb.log({"event": event_name, "message": message})


def train_with_oom_retry(trainer, max_retries: int = 5, min_batch_size: int = 1):
    """Run trainer.train() with adaptive OOM recovery.

    On torch.cuda.OutOfMemoryError, halve per_device_train_batch_size + double
    gradient_accumulation_steps to preserve effective batch, then retry. Up to
    `max_retries` halvings before giving up.

    Adopts text-jagger's OOM resilience pattern. Pure insurance — if no OOM
    happens, this is identical to plain trainer.train().

    Env flag:
      TRAINING_ADAPTIVE_OOM_RETRY  - "0"/"false" to disable (default: enabled)

    Args:
        trainer: HF Trainer (or subclass like DPOTrainer, GRPOTrainer)
        max_retries: max halving attempts before re-raising OOM
        min_batch_size: floor below which we won't halve further (default 1)

    Returns: trainer.train() result on success.
    Raises: torch.cuda.OutOfMemoryError if all retries exhausted.
    """
    if os.getenv("TRAINING_ADAPTIVE_OOM_RETRY", "true").lower() in {"0", "false"}:
        return trainer.train()

    for attempt in range(max_retries + 1):
        try:
            return trainer.train()
        except torch.cuda.OutOfMemoryError as e:
            current_bs = trainer.args.per_device_train_batch_size
            current_ga = trainer.args.gradient_accumulation_steps
            if current_bs <= min_batch_size or attempt == max_retries:
                log_info(
                    f"OOM at attempt {attempt + 1}/{max_retries + 1}, batch={current_bs} "
                    f"already at floor or retries exhausted — re-raising",
                    "oom_retry_failed",
                )
                raise
            new_bs = max(min_batch_size, current_bs // 2)
            new_ga = current_ga * (current_bs // new_bs)
            log_info(
                f"OOM caught attempt {attempt + 1}/{max_retries}: "
                f"batch {current_bs}->{new_bs}, grad_accum {current_ga}->{new_ga} "
                f"(effective batch preserved)",
                "oom_retry",
            )
            trainer.args.per_device_train_batch_size = new_bs
            trainer.args.gradient_accumulation_steps = new_ga
            torch.cuda.empty_cache()


def pad_sequence(sequence: list[int], pad_value: int, max_length: int, padding_side: str) -> list[int]:
    if padding_side == "left":
        return [pad_value] * (max_length - len(sequence)) + sequence
    else:
        return sequence + [pad_value] * (max_length - len(sequence))


def pad_inputs(tokenizer: AutoTokenizer, input_dict: dict, max_length: int, padding_side: str) -> dict:
    assert padding_side in ["left", "right"]
    result = {
        "input_ids": pad_sequence(input_dict["input_ids"], tokenizer.pad_token_id, max_length, padding_side),
        "attention_mask": pad_sequence(input_dict["attention_mask"], 0, max_length, padding_side),
        "labels": pad_sequence(input_dict["labels"], -100, max_length, padding_side),
    }
    return result


class MyDataset(Dataset):
    def __init__(self, tokenizer: AutoTokenizer, data_path: str, max_length: int) -> None:
        super().__init__()
        with open(data_path, 'r') as file:
            self.eval_dataset = json.load(file)
            
        self.tokenizer = tokenizer
        self.max_length = max_length
        print("padding_side: ", self.tokenizer.padding_side)
        
    def __len__(self):
        return len(self.eval_dataset)
    
    def __getitem__(self, idx):
        dp = self.eval_dataset[idx]
        input_dict = pad_inputs(self.tokenizer, dp, self.max_length, self.tokenizer.padding_side)
        for key in input_dict:
            input_dict[key] = torch.tensor(input_dict[key])
        return input_dict