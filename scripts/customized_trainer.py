from transformers import GenerationConfig
import collections
import datetime
from datetime import timezone
from transformers import (
    TrainerCallback,
    TrainerState,
    TrainerControl,
)
import os
from typing import Callable, Optional, Dict
import shutil
import json
from transformers.trainer_utils import is_main_process
import wandb
import torch
from state_manager import get_state, set_state
MAX_TRIES = 9


MIS_MATCH_VOCAB_SIZE_MODELS = [
    'NousResearch/Nous-Capybara-7B-V1',
    'berkeley-nest/Starling-LM-7B-alpha',
    'NousResearch/Hermes-2-Theta-Llama-3-8B',
    'MNC-Jihun/Mistral-7B-AO-u0.5-b2-ver0.4'
]

ERROR_GENERATION_CONFIG_MODELS = [
    "lmsys/vicuna-7b-v1.5", 
    "lmsys/vicuna-13b-v1.5",
    "NousResearch/Nous-Hermes-llama-2-7b", 
    "defog/llama-3-sqlcoder-8b"
]

LOCAL_RANK = int(os.getenv("LOCAL_RANK", "0"))

print(f"LOCAL_RANK: {LOCAL_RANK} in customized_trainer.py", flush=True)
    
class CustomEvalSaveCallback(TrainerCallback):
    def __init__(
        self,
        function_when_to_evaluate: Callable,
        submission_dir: str,
        output_dir: str,
        original_model_name: str,
        max_steps: int = -1,
        checking_step: int = 100,
        total_steps_all_epochs: int = -1,
        end_time: str = "",
        checking_mode: str = "none",
        steps_per_epoch: int = -1,
        early_stop_patience: int = 3,
        eval_only_at_epoch_end: bool = False,
        adaptive_base_epochs: Optional[int] = None,
        task_type: Optional[str] = None,
    ):
        self.function_when_to_evaluate = function_when_to_evaluate
        self.submission_dir = submission_dir
        self.current_best_loss = None
        self.best_checkpoint_info = None
        self.update_best_checkpoint = False
        self.output_dir = output_dir
        self.original_model_name = original_model_name
        self.max_steps = max_steps
        self.has_checkpoint = False
        self.save_only = False
        self.checking_step = checking_step
        self.total_steps_all_epochs = total_steps_all_epochs
        self.checking_mode = checking_mode
        self.end_time = end_time
        self.steps_per_epoch = steps_per_epoch

        # Plateau guard: when best_checkpoint is updated but the improvement
        # over recent history is below `plateau_tolerance`, keep the EARLIER
        # checkpoint. Prevents late over-trained checkpoints from being
        # selected when eval_loss has essentially stopped improving.
        #
        # Active only for `checking_mode == "none"` — i.e. the FINAL run and
        # refinement phases (not short exploration runs). Refinement is
        # auto-safe because it evaluates only at epoch-end (1-2 eval points
        # total, below `plateau_window + 1 = 3` needed to trigger).
        #
        # Scope: guards submission_dir selection during final run; refinement
        # then resumes from that plateau-guarded checkpoint (existing
        # behavior via lora_model/model_path <- backup_dir path).
        #
        # Motivating case: c989b095 GRPO where step 179 had marginally lower
        # dev loss than step 134 but much worse test reward due to length-
        # penalty over-training.
        self.enable_plateau_guard = (checking_mode == "none")
        try:
            self.plateau_tolerance = float(
                os.getenv("TRAINING_PLATEAU_TOLERANCE", "0.02")
            )
        except (TypeError, ValueError):
            self.plateau_tolerance = 0.02  # safe default if env misconfigured
        # ── Hook 2: profile-driven plateau tightening ──
        # When dataset has near-dup or train-dev overlap, eval signal is
        # less reliable; tighten plateau threshold so earlier checkpoints
        # are kept over marginally-better late ones.
        try:
            from dataset_profiler import maybe_get_plateau_override
            _profile = (get_state() or {}).get("dataset_profile") or {}
            _override = maybe_get_plateau_override(_profile, task_type=task_type)
            if _override is not None:
                print(
                    f"[Plateau Guard] tightening tolerance "
                    f"{self.plateau_tolerance:.4f} -> {_override:.4f} "
                    f"(near_dup={_profile.get('near_dup_ratio', 0):.3f}, "
                    f"train_dev_jaccard={_profile.get('train_dev_jaccard', 0):.3f})",
                    flush=True,
                )
                self.plateau_tolerance = _override
        except Exception as _hook_exc:
            print(
                f"[Plateau Guard] Hook 2 skipped: {_hook_exc}", flush=True
            )
        self.plateau_window = 2  # require 2+ prior evals for comparison
        self.eval_history = []  # list of {"step": int, "loss": float}

        # Exploration eval schedule: single eval at checking_step.
        # ARCHIVED 2026-04-26 (Strategy A follow-up): multi-eval (3 intra-run
        # points) was originally for LLM trajectory context. Without LLM, only
        # the final eval at checking_step matters for LR ranking. Saves ~5s
        # per exploration run (×6 runs = ~30s/task) and reduces log noise.
        # Side-effects analyzed:
        #   - Plateau Guard: unaffected (only active in final run)
        #   - text_trainer.py min_lr_rate adjust block: becomes dead branch
        #     (also archived there)
        #
        # Revert recipe (uncomment block below, comment the single-eval line):
        # if checking_mode in ("first_time", "second_time"):
        #     if checking_step >= 20:
        #         n_evals = 3
        #     elif checking_step >= 10:
        #         n_evals = 2
        #     else:
        #         n_evals = 0
        #     for i in range(1, n_evals + 1):
        #         step = max(2, round(checking_step * i / n_evals))
        #         self.exploration_eval_steps.add(step)
        #     self.exploration_eval_steps.add(checking_step)
        self.exploration_eval_steps = set()
        if checking_mode in ("first_time", "second_time"):
            self.exploration_eval_steps.add(checking_step)

        # Placeholder — actual schedule is computed in on_train_begin once we have
        # the trainer's authoritative state.max_steps (accounts for ceil of partial
        # batches that our floor-division steps_per_epoch estimate misses).
        self.final_run_eval_steps = set()

        # Early stopping for final run.  Patience is configurable so refinement
        # runs (where any regression should bail immediately) can pass 1, while
        # final runs keep the default 3 to ride out mid-epoch spikes before the
        # end-of-epoch recovery.
        self.final_run_no_improve_count = 0
        self.final_run_early_stop_patience = max(1, int(early_stop_patience))

        # When True, eval fires ONLY at end of each epoch (fracs=(1.0,))
        # instead of the default 3×/epoch (1/3, 2/3, 1.0).  Used by refinement
        # to judge the model only AFTER it has completed a full dataset pass,
        # avoiding noisy mid-epoch spikes (end-of-warmup, early-epoch
        # fluctuation) from triggering early stop or being picked as "best".
        self.eval_only_at_epoch_end = eval_only_at_epoch_end

        # Skip first N steps when computing time_for_one_step at checking_step
        # probe.  Excludes CUDA kernel compile + NCCL init + cache allocator
        # warmup from the average — those costs are paid ONCE per run, not
        # repeated in steady-state nor in subsequent exploration slots.
        # Captured timestamp at step N is used as the start of the averaging
        # window: time_per_step = (now - ts_at_step_N) / (checking_step - N).
        self._warmup_skip_steps = int(os.getenv("TRAINING_WARMUP_SKIP_STEPS", "20"))
        self._warmup_end_ts = None

        # ── Guard 9 adaptive epoch extension stop ──
        # When set, training extends past `adaptive_base_epochs` (typically 3)
        # only as long as each new epoch's eval still improves over previous
        # epoch's eval. First epoch boundary (>= base) without improvement
        # triggers training stop. Default existing patience-based early-stop
        # is bypassed when this is active (set patience=9999 from caller).
        self.adaptive_base_epochs = (
            int(adaptive_base_epochs) if adaptive_base_epochs is not None else None
        )
        self._adaptive_epoch_evals = []  # list of {"epoch", "step", "eval_loss"}

        # Pre-deadline forced eval+save+stop. When `adaptive_base_epochs` is
        # active (Guard 9 extension mode) and end_time approaches within
        # buffer seconds, force an eval and save BEFORE watchdog kills us —
        # ensures best-ckpt-info reflects most recent state even if killed
        # mid-epoch (eval_only_at_epoch_end means gaps between scheduled
        # evals are large — full epoch worth of steps).
        # Fires once per run (idempotent flag).
        self._predeadline_eval_fired = False
        # Default 180s = 60s eval + 30s save + 90s margin (CUDA sync, model
        # copy, log flush). Tuneable via env if eval/save take longer.
        self._predeadline_buffer_s = float(
            os.getenv("TRAINING_PREDEADLINE_BUFFER_SECONDS", "180")
        )

    def compute_loss(self, state: TrainerState, metrics):
        return metrics.get("eval_loss", None)

    def on_train_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """Compute the 3×/epoch final-run eval schedule using the trainer's
        authoritative ``state.max_steps``.  This runs for both final-run and
        refinement training, aligning evals with the dataset's real epoch boundary.

        Two run shapes:
          • Final run:  max_steps = epochs × steps_per_epoch, num_train_epochs = 2|3
          • Refinement: max_steps = 2 × steps_per_epoch, num_train_epochs = 1
                        (refinement uses max_steps to cap by time, so num_train_epochs
                         doesn't reflect how many dataset passes actually happen)

        We pick _spe in this priority:
          1. ``self.steps_per_epoch`` (passed from train_instruct/train_dpo — the real
             dataset size), upgraded by +1 if trainer implies ceil rounding
          2. Fall back to ``max_steps / num_train_epochs`` if steps_per_epoch missing

        Rationale for 3 evals per epoch (1/3, 2/3, end):
          • Small datasets show an eval_loss spike at epoch-start and recovery by
            epoch-end.  Intra-epoch points capture that trajectory.
          • The end-of-epoch point is a strong candidate for best-checkpoint.
          • Early stopping patience then judges across full epoch cycles rather than
            firing on a mid-epoch spike before the end-of-epoch recovery.
        """
        if self.checking_mode != "none":
            return
        if state.max_steps is None or state.max_steps <= 0:
            return

        effective_total = int(state.max_steps)
        num_epochs_hint = max(1, int(round(float(args.num_train_epochs or 1))))

        # Capture raw inputs BEFORE any upgrade so we can diagnose mismatches after the fact.
        _raw_spe = self.steps_per_epoch
        _raw_num_epochs = args.num_train_epochs

        if self.steps_per_epoch and self.steps_per_epoch > 0:
            # Prefer the dataset-derived value.  This handles refinement correctly,
            # where num_train_epochs=1 but max_steps may span multiple real passes.
            _spe = int(self.steps_per_epoch)
            # If trainer's implied _spe is larger by ≤1, we lost a step to floor
            # division in train_instruct/train_dpo.  Upgrade to ceil.  (Only check
            # when num_epochs_hint reflects real epoch count — i.e. final run, not
            # refinement where max_steps is a time cap rather than epoch count.)
            if num_epochs_hint >= 2:
                implied_spe = effective_total / num_epochs_hint
                if implied_spe > _spe and (implied_spe - _spe) < 1.5:
                    _spe = _spe + 1
        else:
            _spe = max(1, round(effective_total / num_epochs_hint))

        # Actual epoch passes within the run (may differ from num_train_epochs when
        # max_steps governs, as it does for refinement).
        # Take the MAX of (derived from _spe) and num_epochs_hint: num_train_epochs is
        # what HF Trainer will actually iterate, so never schedule fewer than that.
        # This prevents "epoch 3 has no evals" when floor-division makes round()
        # undercount (e.g., _spe=48, effective_total=147 would normally give round(3.06)=3
        # which is fine — but if effective_total is somehow smaller or _spe is overestimated,
        # the num_epochs_hint floor protects epoch 3).
        _derived_epochs = max(1, round(effective_total / _spe))
        effective_epochs = max(num_epochs_hint, _derived_epochs)

        # Default: 3 evals/epoch (1/3, 2/3, end) — captures intra-epoch trajectory.
        # Refinement mode: 1 eval/epoch (end only) — judges the model only after
        # it has completed a full pass over the dataset.
        _fracs = (1.0,) if self.eval_only_at_epoch_end else (1 / 3, 2 / 3, 1.0)
        self.final_run_eval_steps = set()
        for epoch_idx in range(1, effective_epochs + 1):
            epoch_start = (epoch_idx - 1) * _spe
            for frac in _fracs:
                step = round(epoch_start + _spe * frac)
                if 2 <= step <= effective_total:
                    self.final_run_eval_steps.add(step)
        # Always include the real final step so we never miss the last observation.
        self.final_run_eval_steps.add(effective_total)
        _upgrade_note = f"upgraded from {_raw_spe}" if _spe != _raw_spe else "no upgrade"
        _mode_note = "1x per epoch (epoch-end only)" if self.eval_only_at_epoch_end else "3x per epoch"
        print(
            f"[Final Run] on_train_begin inputs: state.max_steps={state.max_steps}, "
            f"args.num_train_epochs={_raw_num_epochs}, callback.steps_per_epoch={_raw_spe} "
            f"-> num_epochs_hint={num_epochs_hint}, _spe={_spe} ({_upgrade_note})",
            flush=True,
        )
        print(
            f"[Final Run] eval scheduled at steps: {sorted(self.final_run_eval_steps)} "
            f"({_mode_note}, steps_per_epoch={_spe}, total_steps={effective_total}, "
            f"effective_epochs={effective_epochs} "
            f"[derived={_derived_epochs}, hint={num_epochs_hint}])",
            flush=True,
        )

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        # Capture timestamp at warmup boundary for post-warmup step-time avg.
        if (self.checking_mode == "first_time"
                and self._warmup_end_ts is None
                and state.global_step >= self._warmup_skip_steps):
            self._warmup_end_ts = datetime.datetime.now()

        # Trigger eval at adaptive intermediate steps during exploration
        if (state.global_step in self.exploration_eval_steps
                and state.global_step < self.checking_step
                and self.checking_mode in ("first_time", "second_time")):
            control.should_evaluate = True

        # Trigger eval + save at scheduled steps during final run
        if (self.checking_mode == "none"
                and state.global_step in self.final_run_eval_steps):
            print(f"[Final Run] triggering eval+save at step {state.global_step}", flush=True)
            control.should_evaluate = True
            control.should_save = True

        # ── Guard 9 pre-deadline forced eval ──
        # When in adaptive extension mode (eval only at epoch boundaries),
        # gaps between evals can be large — a watchdog kill mid-epoch may
        # leave us with a stale best_ckpt_info from the last epoch boundary.
        # Force eval+save+stop when within `_predeadline_buffer_s` of end_time
        # so the latest training state is captured before kill.
        if (
            self.checking_mode == "none"
            and self.adaptive_base_epochs is not None
            and not self._predeadline_eval_fired
            and self.end_time
        ):
            try:
                _end_dt = datetime.datetime.strptime(
                    self.end_time, "%Y-%m-%d %H:%M:%S"
                ).replace(tzinfo=timezone.utc)
                _now_utc = datetime.datetime.now(timezone.utc)
                _remaining = (_end_dt - _now_utc).total_seconds()
                if _remaining < self._predeadline_buffer_s:
                    print(
                        f"[Guard 9 Pre-deadline] Forcing eval+save+stop at step "
                        f"{state.global_step} (remaining={_remaining:.0f}s < "
                        f"buffer={self._predeadline_buffer_s:.0f}s). Captures latest "
                        f"state before watchdog kill.",
                        flush=True,
                    )
                    control.should_evaluate = True
                    control.should_save = True
                    control.should_training_stop = True
                    self._predeadline_eval_fired = True
            except Exception as exc:
                print(
                    f"[Guard 9 Pre-deadline] time check failed (non-fatal): {exc}",
                    flush=True,
                )

        if state.global_step == self.checking_step and self.checking_mode == "first_time":
            # print(f"Checking the model at step: {state.global_step}", flush=True)
            # check the time so far to estimate the training time in total 
            my_state = get_state()
            start_time_obj = datetime.datetime.strptime(my_state["train"]["start_time"], "%Y-%m-%d %H:%M:%S")
            start_train_time_obj = datetime.datetime.strptime(my_state["train"]["start_train_time"], "%Y-%m-%d %H:%M:%S")
            
            log_content = f"Checking the model at step: {state.global_step}"
            now = datetime.datetime.now()
            preparation_time = (start_train_time_obj - start_time_obj).total_seconds()
            log_content += f"\nPreparation time: {preparation_time}"
            time_so_far = (now - start_time_obj).total_seconds()
            log_content += f"\nTime so far: {time_so_far}"
            # Post-warmup average: skip first N steps (CUDA kernel compile,
            # NCCL init, cache allocator warmup) — those are one-time costs
            # paid ONCE per run, not repeated in steady-state. Falls back to
            # naive whole-run avg if warmup boundary wasn't captured (e.g.,
            # checking_step <= warmup_skip_steps).
            if (self._warmup_end_ts is not None
                    and self.checking_step > self._warmup_skip_steps):
                _post_warmup_elapsed = (now - self._warmup_end_ts).total_seconds()
                _post_warmup_steps = self.checking_step - self._warmup_skip_steps
                time_for_one_step = _post_warmup_elapsed / _post_warmup_steps
                log_content += (
                    f"\nTime for one step (post-warmup avg, skip first "
                    f"{self._warmup_skip_steps} steps): {time_for_one_step:.4f}"
                )
            else:
                time_for_one_step = (now - start_train_time_obj).total_seconds() / self.checking_step
                log_content += (
                    f"\nTime for one step (naive whole-run avg, fallback): "
                    f"{time_for_one_step:.4f}"
                )
            # Now estimate the total training time for this training
            log_content += f"\nTotal steps all epochs: {self.total_steps_all_epochs}"
            _steps_per_epoch = round(self.total_steps_all_epochs / max(1, args.num_train_epochs))
            end_time_obj = datetime.datetime.strptime(self.end_time, "%Y-%m-%d %H:%M:%S")
            total_remaining_time = (end_time_obj - now).total_seconds()
            log_content += f"\nTotal remaining time: {total_remaining_time}"

            # ── Component-based slot cost (2026-04-27 evening, post-discussion) ──
            # Decompose slot cost into explicit components for accuracy +
            # debuggability. Per-slot only includes train + eval (prep is a
            # one-time cost amortized at job level, not per-slot).
            #
            # Components:
            #   prep_cost       = model load + tokenize (one-time, line 275)
            #   train_per_slot  = time_for_one_step × checking_step (post-warmup)
            #   eval_cost       = constant 60s (covers ~10s actual + spike tolerance)
            #   slot_buffer     = constant 30s variance margin (CUDA/GC/IO spikes)
            #
            # time_for_one_step uses POST-WARMUP avg (skip first N steps) —
            # excludes one-time CUDA kernel compile + NCCL init that won't
            # repeat in steady-state. More accurate for forward projection.
            total_budget = total_remaining_time + time_so_far  # full job duration
            prep_cost = preparation_time
            # train_full_epochs uses BASE num_train_epochs (typically 3), NOT
            # Guard 9's MAX_EPOCHS extension. Rationale: slot calc must reserve
            # only base-epoch training time to maximize exploration count.
            # Guard 9 extension to MAX=6 happens later in the FINAL RUN — any
            # over-budget there is handled by adaptive stop (epoch-boundary
            # improvement check) + pre-deadline forced eval. So slot budget
            # stays optimistic / aggressive on purpose.
            train_full_epochs = time_for_one_step * self.total_steps_all_epochs
            train_per_slot = time_for_one_step * self.checking_step
            eval_cost = float(os.getenv("TRAINING_EVAL_COST_SECONDS", "60"))
            slot_buffer = float(os.getenv("TRAINING_SLOT_BUFFER_SECONDS", "30"))
            slot_cost = train_per_slot + eval_cost + slot_buffer
            safety = 12 * 60

            log_content += (
                f"\nBudget breakdown: total={total_budget:.0f}s, prep={prep_cost:.0f}s, "
                f"train_full_epochs={train_full_epochs:.0f}s, safety={safety:.0f}s"
            )
            log_content += (
                f"\nSlot cost: train_per_slot={train_per_slot:.0f}s + "
                f"eval={eval_cost:.0f}s + buffer={slot_buffer:.0f}s = {slot_cost:.0f}s"
            )

            # Natural calculation (assumes full args.num_train_epochs).
            _natural_n_raw = (total_budget - prep_cost - train_full_epochs - safety) / slot_cost
            _natural_n = max(0, int(_natural_n_raw) - 1)

            # ── Guard 7: epoch-protection layer + bounded exploration ──
            # POLICY 2026-04-27 (v2): preserve full args.num_train_epochs FIRST,
            # add exploration only if it fits cleanly. Empirical lesson from
            # DPO 96421f46: 10 GP slots produced ZERO improvement over Tier 1
            # baseline. So when budget is tight, prefer epoch completion over
            # speculative exploration — drop MIN_SLOTS floor instead of forcing
            # deadline overrun.
            #
            # Layered decision:
            # 1. Natural budget fits MIN_SLOTS → apply [MIN, MAX] clamp normally
            # 2. Natural budget tight (n_raw < MIN_SLOTS) → skip floor, use n_raw
            #    (may be 0). 3 epochs preserved, no overrun.
            MIN_EXPLORATION_SLOTS = int(os.getenv("TRAINING_MIN_EXPLORE_SLOTS", "3"))
            MAX_EXPLORATION_SLOTS = int(os.getenv("TRAINING_MAX_EXPLORE_SLOTS", "10"))

            # No epoch cap — natural num_train_epochs preserved.
            effective_num_epochs = None
            effective_max_steps = None
            total_remaining_training_time = train_full_epochs

            log_content += f"\nTotal remaining training time: {total_remaining_training_time:.0f}"

            n_raw = _natural_n_raw
            n_after_gap = max(0, int(n_raw) - 1)

            # Epoch-protection layer: only enforce MIN_SLOTS when natural budget
            # can support it without forcing deadline overrun.
            if n_after_gap >= MIN_EXPLORATION_SLOTS:
                n = n_after_gap
                guard7_decision = (
                    f"fits_min_slots (full {int(args.num_train_epochs)} epochs "
                    f"+ {n} slots, no overrun)"
                )
            else:
                # Tight — protect full epochs, accept fewer (or zero) slots.
                n = n_after_gap
                guard7_decision = (
                    f"tight_protect_epochs (full {int(args.num_train_epochs)} "
                    f"epochs preserved, {n} slots < MIN_SLOTS={MIN_EXPLORATION_SLOTS} "
                    f"floor dropped to avoid overrun)"
                )

            _n_pre_cap = n
            n = min(n, MAX_EXPLORATION_SLOTS)
            _cap_note = f" → capped at {MAX_EXPLORATION_SLOTS}" if _n_pre_cap > MAX_EXPLORATION_SLOTS else ""

            log_content += (
                f"\nGuard 7 (epoch-protection + bounded explore): "
                f"natural_n={_natural_n}, MIN_SLOTS={MIN_EXPLORATION_SLOTS}, "
                f"MAX_SLOTS={MAX_EXPLORATION_SLOTS}, decision={guard7_decision}"
            )
            log_content += (
                f"\nExploration slots: raw={n_raw:.2f} → n={n} "
                f"(after -1 spare-time gap{_cap_note})"
            )

            # ── Guard 9: adaptive epoch extension ──
            # Empirical evidence (2026-04-28 tournament 72871bf73ef78976):
            # - Refinement count NOT correlated with win/loss.
            # - Wins came from PLATEAU DEPTH, not refinement breadth.
            # - 556992ae (WIN) won via SINGLE LONG RUN at GP-found LR.
            # - WSM (2507.17634): merge duration > merge count.
            #
            # Policy (revised 2026-04-28): when fits_min_slots branch hit
            # (Guard 7 v2 says base epochs fit), extend up to MAX_EPOCHS=6.
            # DON'T compute budget-based extra_epochs — let the runtime safety
            # net handle it:
            #   1. Adaptive stop (on_evaluate): halts if epoch K eval doesn't
            #      improve over epoch K-1. Triggers earlier than watchdog.
            #   2. Pre-deadline forced eval (on_step_end): if watchdog
            #      approaches, force eval+save+stop to capture latest best
            #      ckpt even mid-epoch.
            #
            # CAVEAT: DPO has DAA overoptimization risk (NeurIPS 2024 — best
            # perf in first 25%). Extension may HARM DPO. Disable via
            # TRAINING_ADAPTIVE_EPOCHS=0 per task type.
            # GRPO is suppressed at text_trainer.py layer (negated reward
            # semantics + KL drift incompatible with adaptive stop).
            ADAPTIVE_EPOCHS_ENABLED = (
                os.getenv("TRAINING_ADAPTIVE_EPOCHS", "1").lower() in ("1", "true", "yes")
            )
            MAX_EPOCHS_TOTAL = int(os.getenv("TRAINING_MAX_EPOCHS", "6"))
            base_epochs = int(args.num_train_epochs)

            if (
                ADAPTIVE_EPOCHS_ENABLED
                and n_after_gap >= MIN_EXPLORATION_SLOTS  # fits_min_slots branch
                and base_epochs < MAX_EPOCHS_TOTAL
            ):
                effective_num_epochs = MAX_EPOCHS_TOTAL
                log_content += (
                    f"\nGuard 9 (adaptive epoch extension): "
                    f"base={base_epochs} → max={MAX_EPOCHS_TOTAL} epochs "
                    f"(adaptive stop halts on first epoch >= base without "
                    f"improvement; pre-deadline forced eval guards watchdog)"
                )
            elif not ADAPTIVE_EPOCHS_ENABLED:
                log_content += "\nGuard 9: disabled via TRAINING_ADAPTIVE_EPOCHS=0"
            my_state["check_details"] = {
                "now": str(now.strftime("%Y-%m-%d %H:%M:%S")),
                "start_time": str(start_time_obj.strftime("%Y-%m-%d %H:%M:%S")),
                "start_train_time": str(start_train_time_obj.strftime("%Y-%m-%d %H:%M:%S")),
                "checking_step": self.checking_step,
                "checking_mode": self.checking_mode,
                "estimation_of_steps": n,
                "preparation_time": preparation_time,
                "time_so_far": time_so_far,
                "time_for_one_step": time_for_one_step,
                "total_remaining_training_time": total_remaining_training_time,
                "total_remaining_time": total_remaining_time,
                "end_time": self.end_time,
                "total_steps_per_epoch": _steps_per_epoch,
                "num_train_epochs": int(args.num_train_epochs),
                "effective_num_epochs": effective_num_epochs,
                "effective_max_steps": effective_max_steps,
                "guard7_decision": guard7_decision,
                "natural_n": _natural_n,
            }
            if n > 0: # we should try more 
                log_content += f"\nEstimated number of steps to complete the training: {n}"
                control.should_training_stop = True
                control.should_save = False
                args.save_strategy = "no"
                # save the current loss of this step to the state;
                last_log = state.log_history[-1]
                my_state["train"]["current_loss"] = last_log["loss"]
                # Collect loss trajectory for LLM decision engine
                loss_trajectory = []
                for entry in state.log_history:
                    if "loss" in entry and "step" in entry:
                        loss_trajectory.append({
                            "step": entry["step"],
                            "loss": round(entry["loss"], 4)
                        })
                my_state["train"]["loss_trajectory"] = loss_trajectory
                my_state["mode"] = "continue"
                if n > MAX_TRIES:
                    n = MAX_TRIES
                log_content += f"\nFinal number: {n + 1}"
                my_state["next_runs"] = n + 1 # including the current run
            else:
                print(f"Time is not enough so we will finish the training", flush=True)
                my_state["mode"] = "finish"

                # ── Transition to final-run mode (same as second_time path) ──
                # Without this, checking_mode stays "first_time" and final_run_eval_steps
                # never populates → no eval at training-end step (only periodic + HF auto-epoch
                # which fires at start-of-next-epoch, missing the LAST step).
                self.checking_mode = "none"
                self.final_run_no_improve_count = 0

                _ft_effective_total = int(state.max_steps) if state.max_steps and state.max_steps > 0 else self.total_steps_all_epochs
                _ft_num_epochs_hint = max(1, int(round(float(args.num_train_epochs or 1))))
                if self.steps_per_epoch and self.steps_per_epoch > 0:
                    _ft_spe = int(self.steps_per_epoch)
                    if _ft_num_epochs_hint >= 2:
                        _ft_implied = _ft_effective_total / _ft_num_epochs_hint
                        if _ft_implied > _ft_spe and (_ft_implied - _ft_spe) < 1.5:
                            _ft_spe = _ft_spe + 1
                else:
                    _ft_spe = max(1, round(_ft_effective_total / _ft_num_epochs_hint))
                _ft_derived_epochs = max(1, round(_ft_effective_total / _ft_spe))
                _ft_effective_epochs = max(_ft_num_epochs_hint, _ft_derived_epochs)
                _ft_fracs = (1 / 3, 2 / 3, 1.0)
                self.final_run_eval_steps = set()
                for _epoch_idx in range(1, _ft_effective_epochs + 1):
                    _epoch_start = (_epoch_idx - 1) * _ft_spe
                    for _frac in _ft_fracs:
                        _step = round(_epoch_start + _ft_spe * _frac)
                        if 2 <= _step <= _ft_effective_total:
                            self.final_run_eval_steps.add(_step)
                self.final_run_eval_steps.add(_ft_effective_total)
                # Exclude steps already passed
                self.final_run_eval_steps = {
                    s for s in self.final_run_eval_steps
                    if s > state.global_step
                }
                print(
                    f"[Final Run] (from first_time finish path) eval scheduled at steps: "
                    f"{sorted(self.final_run_eval_steps)} (3x per epoch, "
                    f"steps_per_epoch={_ft_spe}, total_steps={_ft_effective_total}, "
                    f"effective_epochs={_ft_effective_epochs})",
                    flush=True,
                )

            if is_main_process(LOCAL_RANK):
                set_state(my_state)
                print(log_content, flush=True)
            control.should_evaluate = True
            return control
    
        elif state.global_step == self.checking_step and self.checking_mode == "second_time": # at second time, we don't estimate the training time again, just save the current_loss
            log_content = f"Checking the model at step: {state.global_step} where check_mode=second_time"            
            my_state = get_state()
            current_loss = state.log_history[-1]["loss"]
            my_state["train"]["current_loss"] = current_loss
            # Collect loss trajectory for LLM decision engine
            loss_trajectory = []
            for entry in state.log_history:
                if "loss" in entry and "step" in entry:
                    loss_trajectory.append({
                        "step": entry["step"],
                        "loss": round(entry["loss"], 4)
                    })
            my_state["train"]["loss_trajectory"] = loss_trajectory

            control.should_training_stop = True
            control.should_evaluate = True

            # Check if current_loss > current min_loss --> do not save to save time and space
            # 
            # if my_state["train"]["current_loss"] > current_min_loss:
            #     print(f"Current loss: {my_state['train']['current_loss']} is greater than the current min_loss: {current_min_loss}, do not save the checkpoint", flush=True)
            #     control.should_save = False
            # check if this is the last run and the current_loss is the lowest --> keep running the training
            current_is_the_best = False
            current_min_loss = min([run["current_loss"] for run in my_state["runs"]])
            if current_loss <= current_min_loss:
                if len(my_state["runs"]) + 1 == my_state["next_runs"]:
                    print(f"Current loss: {my_state['train']['current_loss']} is greater than: {current_min_loss}", flush=True)
                    current_is_the_best = True
                    
            if current_is_the_best:
                # ── Guard 9 bypass: yield to orchestrator if extension wanted ──
                # Skenario B in-place final-run path bypasses
                # text_trainer.py:_compute_final_run_overrides() — the only
                # place that applies Guard 9's full extension policy
                # (num_epochs, eval_only_at_epoch_end, adaptive_base_epochs,
                # early_stop_patience). When probe set effective_num_epochs
                # > base_num_epochs, we MUST stop this run cleanly so the
                # orchestrator's iter picks Run 10 as best in state["runs"]
                # and launches a fresh final-run process with overrides.
                eff_num = my_state.get("check_details", {}).get("effective_num_epochs")
                base_num = int(args.num_train_epochs or 0)
                guard9_extension_wanted = (
                    eff_num is not None and eff_num > base_num
                )
            if current_is_the_best and not guard9_extension_wanted:
                control.should_training_stop = False
                my_state["mode"] = "finish"

                # ── Transition to final-run mode ──
                # Without this, checking_mode stays "second_time" and the
                # callback runs blind: no 3×/epoch eval schedule, no early
                # stopping.  Switching to "none" activates both.
                self.checking_mode = "none"
                self.final_run_no_improve_count = 0

                # Compute final_run_eval_steps (same logic as on_train_begin)
                effective_total = int(state.max_steps) if state.max_steps and state.max_steps > 0 else self.total_steps_all_epochs
                num_epochs_hint = max(1, int(round(float(args.num_train_epochs or 1))))

                if self.steps_per_epoch and self.steps_per_epoch > 0:
                    _spe = int(self.steps_per_epoch)
                    if num_epochs_hint >= 2:
                        implied_spe = effective_total / num_epochs_hint
                        if implied_spe > _spe and (implied_spe - _spe) < 1.5:
                            _spe = _spe + 1
                else:
                    _spe = max(1, round(effective_total / num_epochs_hint))

                _derived_epochs = max(1, round(effective_total / _spe))
                effective_epochs = max(num_epochs_hint, _derived_epochs)

                _fracs = (1 / 3, 2 / 3, 1.0)
                self.final_run_eval_steps = set()
                for epoch_idx in range(1, effective_epochs + 1):
                    epoch_start = (epoch_idx - 1) * _spe
                    for frac in _fracs:
                        step = round(epoch_start + _spe * frac)
                        if 2 <= step <= effective_total:
                            self.final_run_eval_steps.add(step)
                self.final_run_eval_steps.add(effective_total)

                # Exclude steps already passed (exploration phase)
                self.final_run_eval_steps = {
                    s for s in self.final_run_eval_steps
                    if s > state.global_step
                }

                print(
                    f"[Skenario B] transitioned to final-run mode at step {state.global_step}. "
                    f"Eval schedule: {sorted(self.final_run_eval_steps)} "
                    f"(3x/epoch, spe={_spe}, total={effective_total}, "
                    f"epochs={effective_epochs})",
                    flush=True,
                )
            elif current_is_the_best and guard9_extension_wanted:
                # Yield to orchestrator: stop run cleanly, drop checkpoint.
                # control.should_training_stop is already True from line 615.
                # my_state["mode"] stays "continue" so orchestrator's next
                # iter appends this run to state["runs"], picks it as best
                # (lowest current_loss), and enters the final-run branch
                # which calls _compute_final_run_overrides → Guard 9 applies.
                control.should_save = False
                args.save_strategy = "no"
                print(
                    f"[Skenario B Bypass] Run is best but Guard 9 wants "
                    f"extension (eff_num={eff_num} > base={base_num}). "
                    f"Yielding to orchestrator final-run branch so "
                    f"_compute_final_run_overrides applies.",
                    flush=True,
                )
            else:
                control.should_save = False
                args.save_strategy = "no"
            
            if is_main_process(LOCAL_RANK):
                set_state(my_state)
                # print(log_content, flush=True)
        
            
        when_to_eval = self.function_when_to_evaluate(state.global_step)
        if when_to_eval["eval"]:
            # do not allow the pod to be stopped by any reason 
                # first check if there is at least one checkpoint or not 
            print(f"Evaluating the model at step: {state.global_step} the reason: {when_to_eval['reason']}", flush=True)
            control.should_evaluate = True
            control.should_save = True
            if when_to_eval["reason"] == "end_time":
                if not self.has_checkpoint: # if there is no checkpoint, we just save the model, do not evaluate
                    print(f"No checkpoint found, just save the model at step: {state.global_step}", flush=True)
                    control.should_evaluate = False
                    self.save_only = True
        return control


    def on_evaluate(
        self, args, state: TrainerState, control: TrainerControl, metrics, **kwargs
    ):
        self.save_only = False
        # Append eval_loss to file
        eval_loss = self.compute_loss(state, metrics)
        if state.global_step < 2:
            return
        print(f"GO INTO CUSTOMIZED EVALUATE AT STEP: {state.global_step}", flush=True)

        # Save eval_loss trajectory to state for LLM decision engine
        if is_main_process(LOCAL_RANK) and eval_loss is not None:
            my_state = get_state()
            if "train" in my_state:
                eval_trajectory = my_state["train"].get("eval_trajectory", [])
                eval_trajectory.append({
                    "step": state.global_step,
                    "eval_loss": round(float(eval_loss), 4)
                })
                my_state["train"]["eval_trajectory"] = eval_trajectory
                my_state["train"]["eval_loss"] = round(float(eval_loss), 4)
                set_state(my_state)
        was_improvement = False
        if eval_loss is not None:
            self.eval_history.append({
                "step": state.global_step,
                "loss": float(eval_loss),
            })
        if self.best_checkpoint_info is None or eval_loss < self.best_checkpoint_info["loss"]:
            # Plateau guard: if enabled and improvement over the last N
            # evals is below `plateau_tolerance`, keep the earlier best.
            # Prevents late over-trained checkpoints from being selected.
            plateau_skip = False
            if (
                self.enable_plateau_guard
                and self.best_checkpoint_info is not None
                and len(self.eval_history) > self.plateau_window
            ):
                window_start = self.eval_history[-(self.plateau_window + 1)]
                start_loss = window_start["loss"]
                if start_loss != 0:
                    improvement = (start_loss - float(eval_loss)) / abs(start_loss)
                    if 0 < improvement < self.plateau_tolerance:
                        plateau_skip = True
                        print(
                            f"[Plateau Guard] step {state.global_step} eval_loss="
                            f"{eval_loss:.4f} improved only {improvement*100:.2f}% "
                            f"over step {window_start['step']} (loss={start_loss:.4f}) — "
                            f"below {self.plateau_tolerance*100:.0f}% threshold; "
                            f"keeping earlier best at step "
                            f"{self.best_checkpoint_info['step']} "
                            f"(loss={self.best_checkpoint_info['loss']:.4f})",
                            flush=True,
                        )

            if not plateau_skip:
                was_improvement = True
                print(f"Updating the best checkpoint info at step: {state.global_step} with eval_loss: {eval_loss}", flush=True)
                self.best_checkpoint_info = {
                    "loss": eval_loss,
                    "step": state.global_step
                }
                self.update_best_checkpoint = True
        else:
            if self.best_checkpoint_info is not None:
                print(f" At step: {state.global_step} The eval_loss: {eval_loss} is not smaller than the current best eval_loss: {self.best_checkpoint_info['loss']}, update_best_checkpoint={self.update_best_checkpoint}", flush=True)

        # ── Early stopping for final run ──
        # When adaptive_base_epochs is set (Guard 9 extension active), the
        # existing patience-based early stop is BYPASSED — adaptive logic
        # below handles stop decision at epoch boundaries instead.
        if (
            self.checking_mode == "none"
            and eval_loss is not None
            and self.adaptive_base_epochs is None
        ):
            if was_improvement:
                self.final_run_no_improve_count = 0
            else:
                self.final_run_no_improve_count += 1
                print(f"[Final Run] no improvement for {self.final_run_no_improve_count}/"
                      f"{self.final_run_early_stop_patience} consecutive evals", flush=True)
                if self.final_run_no_improve_count >= self.final_run_early_stop_patience:
                    print(f"[Final Run] EARLY STOPPING at step {state.global_step} "
                          f"- best={self.best_checkpoint_info['loss']:.4f} at step "
                          f"{self.best_checkpoint_info['step']}", flush=True)
                    control.should_training_stop = True
                    if is_main_process(LOCAL_RANK):
                        my_state = get_state()
                        my_state["final_run_early_stopped"] = True
                        my_state["final_run_best_eval_loss"] = float(self.best_checkpoint_info["loss"])
                        my_state["final_run_best_step"] = self.best_checkpoint_info["step"]
                        set_state(my_state)

        # ── Guard 9 adaptive epoch-boundary stop ──
        # Active when adaptive_base_epochs is set (extension mode). At each
        # epoch-end eval >= base_epochs, compare to previous epoch's eval. If
        # current_eval >= prev_eval (no improvement), stop training. Best
        # ckpt selection logic above already preserves the best epoch.
        if (
            self.checking_mode == "none"
            and eval_loss is not None
            and self.adaptive_base_epochs is not None
            and self.steps_per_epoch
            and self.steps_per_epoch > 0
        ):
            spe = int(self.steps_per_epoch)
            # Epoch boundary = step is multiple of spe OR is the final step.
            is_epoch_end = (
                state.global_step % spe == 0
                or (self.max_steps and state.global_step == self.max_steps)
            )
            if is_epoch_end:
                current_epoch = (state.global_step + spe - 1) // spe  # ceil division
                self._adaptive_epoch_evals.append({
                    "epoch": int(current_epoch),
                    "step": int(state.global_step),
                    "eval_loss": float(eval_loss),
                })
                print(
                    f"[Guard 9 Adaptive] Epoch {current_epoch} end (step {state.global_step}) "
                    f"eval_loss={eval_loss:.6f}",
                    flush=True,
                )
                # Stop check: at base_epochs and beyond, require improvement
                # over previous epoch's eval. If not, stop extension.
                if (
                    current_epoch >= self.adaptive_base_epochs
                    and len(self._adaptive_epoch_evals) >= 2
                ):
                    prev = self._adaptive_epoch_evals[-2]
                    curr = self._adaptive_epoch_evals[-1]
                    if curr["eval_loss"] >= prev["eval_loss"]:
                        print(
                            f"[Guard 9 Adaptive] Epoch {curr['epoch']} eval_loss="
                            f"{curr['eval_loss']:.6f} did NOT improve over epoch "
                            f"{prev['epoch']} eval_loss={prev['eval_loss']:.6f}. "
                            f"Stopping extended training.",
                            flush=True,
                        )
                        control.should_training_stop = True
                        if (
                            self.best_checkpoint_info is not None
                            and is_main_process(LOCAL_RANK)
                        ):
                            my_state = get_state()
                            my_state["final_run_early_stopped"] = True
                            my_state["final_run_best_eval_loss"] = float(
                                self.best_checkpoint_info["loss"]
                            )
                            my_state["final_run_best_step"] = self.best_checkpoint_info["step"]
                            my_state["adaptive_stop_at_epoch"] = int(curr["epoch"])
                            set_state(my_state)
                    else:
                        delta = prev["eval_loss"] - curr["eval_loss"]
                        print(
                            f"[Guard 9 Adaptive] Epoch {curr['epoch']} improved "
                            f"(Δ={delta:.6f} vs epoch {prev['epoch']}). Continuing.",
                            flush=True,
                        )

        # Ensure checkpoint save at final run eval points
        if self.checking_mode == "none" and state.global_step in self.final_run_eval_steps:
            control.should_save = True
            

    def on_save(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        
        if state.global_step == self.max_steps and self.max_steps != -1:
            print(f"Stop training because of max steps: {self.max_steps}", flush=True)
            control.should_training_stop = True
        
        self.has_checkpoint = True
        
        if not is_main_process(LOCAL_RANK): # if not main process, skip this
            return 
            
        if self.save_only: # if only save, do not evaluate 
            print(f"Only save the model at step: {state.global_step}, no evaluation", flush=True)
            current_step = state.global_step
            # Remove existing directory if it exists
            if os.path.exists(self.submission_dir):
                shutil.rmtree(self.submission_dir)
                
            shutil.copytree(
                os.path.join(self.output_dir, f"checkpoint-{current_step}"),
                self.submission_dir
            )
            self.update_best_checkpoint = False
            # add a loss.txt file to the submission directory
            with open(os.path.join(self.submission_dir, "loss.txt"), "w") as f:
                f.write(f"{current_step},no_eval")
            
            # release the flag
            self.save_only = False
            return 
            
        # Custom logic after model is saved
        # You can trigger external services, logs, or backups here
        if (
            self.update_best_checkpoint
            and is_main_process(LOCAL_RANK)
        ):
            print(f"Copy the best checkpoint to the submission directory at step: {state.global_step}", flush=True)
            # Remove existing directory if it exists
            if os.path.exists(self.submission_dir):
                shutil.rmtree(self.submission_dir)
            best_eval_loss = self.best_checkpoint_info["loss"]
            shutil.copytree(
                os.path.join(self.output_dir, f"checkpoint-{self.best_checkpoint_info['step']}"),
                self.submission_dir
            )
            self.update_best_checkpoint = False
            # add a loss.txt file to the submission directory
            with open(os.path.join(self.submission_dir, "loss.txt"), "w") as f:
                f.write(f"{self.best_checkpoint_info['step']},{best_eval_loss}")


class GRPOCustomEvalSaveCallback(CustomEvalSaveCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # ── Hook 3 state — GRPO reward-plateau early stop ──
        try:
            _w = int(os.environ.get("TRAINING_GRPO_PLATEAU_WINDOW_LOGS", "50"))
        except (TypeError, ValueError):
            _w = 50
        self._h3_rewards = collections.deque(maxlen=max(1, _w))
        self._h3_kls = collections.deque(maxlen=max(1, _w))
        self._h3_best_proxy: Optional[float] = None
        self._h3_best_step: int = 0
        self._h3_fired: bool = False

    def compute_loss(self, state: TrainerState, metrics):
        eval_loss = None
        if state.log_history:
            last_log_entry = state.log_history[-1]
            eval_loss = last_log_entry.get("eval_reward", None)
            print(f"choose eval_loss ({eval_loss}) as eval_reward from: last_log_entry: {last_log_entry}; \n metrics: {metrics}", flush=True)
        else:
            print(f"state.log_history is empty", flush=True)

        if eval_loss is not None:
            eval_loss = - eval_loss

        return eval_loss

    def penalize_eval_loss(self, eval_loss: float):
        if eval_loss < 0:
            return eval_loss / 3
        else:
            return eval_loss * 3

    def on_log(self, args, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        """Hook 3: GRPO reward-based plateau early stop.

        Tracks rolling `reward` and `kl` from training metrics; computes
        proxy `mean(reward) − 0.5×mean(kl)` (mirror of validator's
        eval_loss formula). When proxy fails to improve for
        `TRAINING_GRPO_PLATEAU_PATIENCE_STEPS` after warmup, triggers
        eval+save+stop. Existing best-checkpoint selection (parent class)
        picks which saved ckpt gets uploaded.
        """
        if self._h3_fired or not logs:
            return
        reward = logs.get("reward")
        kl = logs.get("kl")
        if reward is None or kl is None:
            return
        try:
            self._h3_rewards.append(float(reward))
            self._h3_kls.append(float(kl))
        except (TypeError, ValueError):
            return

        try:
            from dataset_profiler import (
                grpo_proxy_score,
                grpo_plateau_window,
                maybe_grpo_plateau_stop,
            )
            proxy = grpo_proxy_score(list(self._h3_rewards), list(self._h3_kls))
            # Scale warmup/patience to total training steps (Option α).
            # Fixed 500/500 default missed short-training tasks like
            # 9347f710-03 (total_steps=284). state.max_steps holds the
            # authoritative total for the current training run.
            _total = max(1, int(getattr(state, "max_steps", 0) or 0))
            _warmup, _patience = grpo_plateau_window(_total)
            new_best, new_best_step, should_stop = maybe_grpo_plateau_stop(
                current_step=state.global_step,
                current_proxy=proxy,
                best_proxy=self._h3_best_proxy,
                best_step=self._h3_best_step,
                warmup_steps=_warmup,
                patience_steps=_patience,
            )
            self._h3_best_proxy = new_best
            self._h3_best_step = new_best_step
            if should_stop:
                self._h3_fired = True
                print(
                    f"[Hook 3 GRPO Plateau] proxy stagnated; best_proxy="
                    f"{self._h3_best_proxy:.4f} @ step={self._h3_best_step}, "
                    f"current_proxy={proxy:.4f} @ step={state.global_step} — "
                    f"triggering eval+save+stop",
                    flush=True,
                )
                control.should_evaluate = True
                control.should_save = True
                control.should_training_stop = True
        except Exception as exc:
            # Fail-soft — Hook 3 must never break training.
            print(f"[Hook 3] skipped (fail-soft): {exc}", flush=True)


def check_remaining_time_less_than_minutes(end_time: str, minutes: int) -> bool: 
    end_time = datetime.datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")
    end_time = end_time.replace(tzinfo=timezone.utc)  # Make end_time timezone-aware in UTC
    now = datetime.datetime.now(timezone.utc)
    time_diff = end_time - now
    result =  time_diff.total_seconds() < minutes * 60
    if result:
        print(f"*** current time: {now} end_time: {end_time} time_diff: {time_diff}", flush=True)
    return result


class WhenToEvalHandler:
    def __init__(self, end_time: str, save_before_remaining_time: int = 3, periodic_save_steps: int = -1, steps_per_epoch: int = -1, max_steps: int = -1):
        self.save_before_remaining_time = save_before_remaining_time
        self.run_eval = False
        self.end_time = end_time
        self.periodic_save_steps = periodic_save_steps
        self.steps_per_epoch = steps_per_epoch
        self.max_steps = max_steps

    def __call__(self, global_step: int) -> dict:
        
        if self.steps_per_epoch != -1 and global_step % self.steps_per_epoch == 0 and global_step > 1:
            return {"eval": True, "reason": "epoch"}
        
        if self.periodic_save_steps != -1 and global_step % self.periodic_save_steps == 0 and global_step > 1:
            return {"eval": True, "reason": "periodic"}
        
        if self.save_before_remaining_time > 0 and not self.run_eval:
            if check_remaining_time_less_than_minutes(self.end_time, self.save_before_remaining_time):
                print(f"***ALERT: The time is about to run out need to eval & save the model", flush=True)
                # the eval time might be higher than the end_time, so we need to let the pod not stop by setting a flag for this
                self.run_eval = True
                return {"eval": True, "reason": "end_time"}
        
        if self.max_steps != -1 and global_step == self.max_steps:
            print(f"Stop training because of max steps: {self.max_steps}", flush=True)
            return {"eval": True, "reason": "max_step"}

        return {"eval": False, "reason": "none"}


def set_generation_config(model_name, model):
    try:
        if model_name in ERROR_GENERATION_CONFIG_MODELS:
            model.generation_config = GenerationConfig(temperature=None, top_p=None)
    except:
        print(f"Error setting generation config for model {model_name}")
        pass


def resize_if_needed(model_name, model, token_nums):
    try:
        if model_name in MIS_MATCH_VOCAB_SIZE_MODELS:
            model.resize_token_embeddings(token_nums)
    except:
        print(f"Error resizing token embeddings for model {model_name}")
        pass


def init_wandb(train_request: Dict):
    # set wandb_mode=offline; do not upload the data to wandb export WANDB_MODE=offline
    return True
    task_id = train_request["task_id"]
    expected_repo_name = train_request["expected_repo_name"]
    os.environ["WANDB_MODE"] = "offline"
    os.environ["WANDB_DIR"] = train_request["wandb_log_dir"]
    os.environ["WANDB_RUN_ID"] = f"{task_id}_{expected_repo_name}"
    os.environ["WANDB_NAME"] = f"{task_id}_{expected_repo_name}"
    if is_main_process(LOCAL_RANK):
        os.makedirs(train_request["wandb_log_dir"], exist_ok=True)
    return True