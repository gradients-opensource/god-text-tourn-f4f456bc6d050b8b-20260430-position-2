import os
import sys


def maybe_disable_optional_deepspeed() -> bool:
    """Disable optional DeepSpeed imports when the current run is not a DeepSpeed run.

    Transformers 4.51 imports `deepspeed` eagerly from `modeling_utils` whenever the
    package is installed. On DDP / single-GPU runs this can crash inside Triton
    driver detection ("0 active drivers") before training even starts — typically
    seen in refinement subprocess after the main training run has consumed Triton
    state.

    We only keep the DeepSpeed integration enabled when the current process is
    explicitly launched with a DeepSpeed config (--deepspeed arg or
    ACCELERATE_USE_DEEPSPEED=true env var).

    Call this at the very top of training scripts, BEFORE any HuggingFace imports.
    """

    force_disable = os.getenv("FORCE_DISABLE_OPTIONAL_DEEPSPEED", "0").lower() in {
        "1",
        "true",
        "yes",
    }
    using_deepspeed = "--deepspeed" in sys.argv or os.getenv(
        "ACCELERATE_USE_DEEPSPEED", "false"
    ).lower() == "true"

    if using_deepspeed and not force_disable:
        return False

    import transformers.integrations.deepspeed as hf_deepspeed

    hf_deepspeed.is_deepspeed_available = lambda: False
    print(
        "[Runtime] Disabled optional DeepSpeed import for non-DeepSpeed run",
        flush=True,
    )
    return True
