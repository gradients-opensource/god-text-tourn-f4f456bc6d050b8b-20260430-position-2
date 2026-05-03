"""GP-based Bayesian Optimization augmentation for LR search (Phase 4).

Adds a Gaussian Process (GP) surrogate as tier-2 fallback inside
suggest_next_lr(). When the LLM fails to produce a valid suggestion,
this module fits a GP to past (lr, eval_loss) observations and returns
the LR that maximizes Expected Improvement (EI).

Design properties:
  - Log-space LR (spans 1e-7 to 1e-2 typically) via Optuna FloatDistribution(log=True)
  - Matern 5/2 kernel (Optuna GPSampler default, best-fit for HPO)
  - Cold start bail: return None if < 3 observations (GP posterior too flat)
  - Graceful degradation: return None on any error — never breaks caller
  - Absolute safety via allowed_lower/upper clamp

Tiered architecture (matches warmstart pattern):
  Tier 1: LLM semantic reasoning                 (suggest_next_lr primary)
  Tier 2: GP Expected Improvement                (this module)
  Tier 3: Pre-generated default_next_lr          (existing fallback)

Environment flags:
  TRAINING_BO_AUGMENT            - "1"/"true" to enable (default: true)
  TRAINING_BO_MIN_OBSERVATIONS   - cold start threshold (default: 3)
  TRAINING_BO_SEED               - deterministic for testing (default: 42)
"""

from __future__ import annotations

import math
import os
from typing import Any, Optional

# Optional dependency — graceful import
_OPTUNA_AVAILABLE = False
_OPTUNA_IMPORT_ERROR: Optional[str] = None
try:
    import optuna
    from optuna.samplers import GPSampler
    from optuna.distributions import FloatDistribution
    _OPTUNA_AVAILABLE = True
    # Suppress Optuna's verbose logging (we log our own)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError as exc:
    _OPTUNA_IMPORT_ERROR = str(exc)


def _parse_bool(value: Optional[str], default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: Any, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def is_available() -> bool:
    """Return True if GP augmentation is usable (library installed + flag on)."""
    if not _OPTUNA_AVAILABLE:
        return False
    return _parse_bool(os.getenv("TRAINING_BO_AUGMENT"), default=True)


def get_import_error() -> Optional[str]:
    """Return the ImportError message if Optuna failed to load, else None."""
    return _OPTUNA_IMPORT_ERROR


_ABS_LOWER_DEFAULT = 1e-7
_ABS_UPPER_DEFAULT = 1e-1


def derive_bounds(
    *,
    base_lr: Optional[float],
    observations: Optional[list[tuple[float, float]]] = None,
    abs_lower: float = _ABS_LOWER_DEFAULT,
    abs_upper: float = _ABS_UPPER_DEFAULT,
    expansion: Optional[float] = None,
) -> tuple[float, float]:
    """Derive sensible GP search bounds anchored on base_lr (or observation
    range). Prevents boundary-oscillation in GP-EI when bounds span too many
    orders of magnitude with few observations.

    Strategy (in priority order):
      1. base_lr valid → bounds = base_lr × [1/expansion, expansion]
      2. observations available → use min/max LR × [1/expansion, expansion]
      3. fallback → [abs_lower, abs_upper]

    All bounds clamped to [abs_lower, abs_upper] for absolute safety.

    Default expansion=10 → 2 orders of magnitude total range. Tunable via
    TRAINING_BO_BOUNDS_EXPANSION env var.
    """
    if expansion is None:
        try:
            expansion = float(os.getenv("TRAINING_BO_BOUNDS_EXPANSION", "10"))
        except (TypeError, ValueError):
            expansion = 10.0
    if not math.isfinite(expansion) or expansion <= 1:
        expansion = 10.0

    if (
        base_lr is not None
        and isinstance(base_lr, (int, float))
        and math.isfinite(base_lr)
        and base_lr > 0
    ):
        lower = max(abs_lower, base_lr / expansion)
        upper = min(abs_upper, base_lr * expansion)
        if lower < upper:
            return lower, upper

    if observations:
        valid_lrs = [
            lr for lr, _ in observations
            if isinstance(lr, (int, float)) and math.isfinite(lr) and lr > 0
        ]
        if valid_lrs:
            lower = max(abs_lower, min(valid_lrs) / expansion)
            upper = min(abs_upper, max(valid_lrs) * expansion)
            if lower < upper:
                return lower, upper

    return abs_lower, abs_upper


def fit_gp_suggest(
    *,
    observations: list[tuple[float, float]],
    allowed_lower: float,
    allowed_upper: float,
    min_observations: Optional[int] = None,
    seed: Optional[int] = None,
) -> Optional[float]:
    """Fit GP to (lr, eval_loss) observations, suggest next LR via Expected Improvement.

    Returns None (caller should fall back to tier 3) when:
      - Optuna not installed / not available
      - TRAINING_BO_AUGMENT disabled
      - Fewer than min_observations valid points (cold start)
      - Invalid bounds (allowed_lower >= allowed_upper, non-positive)
      - Optuna raises any exception

    Parameters
    ----------
    observations : list of (lr, eval_loss)
        Past training results. LR in linear scale, loss any scale.
        NaN/non-positive LRs are filtered out.
    allowed_lower, allowed_upper : float
        LR trust region (same as LLM's allowed range).
    min_observations : int, optional
        Cold start threshold. Defaults to env var or 3.
    seed : int, optional
        Deterministic seed. Defaults to env var or 42.

    Returns
    -------
    Optional[float]
        Suggested LR in [allowed_lower, allowed_upper], or None.
    """
    if not is_available():
        if not _OPTUNA_AVAILABLE:
            print(
                f"[bo] skipped: optuna not available ({_OPTUNA_IMPORT_ERROR})",
                flush=True,
            )
        return None

    min_obs = min_observations if min_observations is not None else _parse_int(
        os.getenv("TRAINING_BO_MIN_OBSERVATIONS"), 3
    )
    rng_seed = seed if seed is not None else _parse_int(
        os.getenv("TRAINING_BO_SEED"), 42
    )

    # Filter invalid observations
    valid = [
        (lr, loss) for lr, loss in observations
        if isinstance(lr, (int, float))
        and isinstance(loss, (int, float))
        and math.isfinite(lr) and lr > 0
        and math.isfinite(loss)
    ]

    if len(valid) < min_obs:
        print(
            f"[bo] skipped: only {len(valid)} valid obs (need {min_obs})",
            flush=True,
        )
        return None

    # Bounds sanity
    if not (math.isfinite(allowed_lower) and math.isfinite(allowed_upper)):
        print("[bo] skipped: non-finite bounds", flush=True)
        return None
    if allowed_lower <= 0 or allowed_upper <= allowed_lower:
        print(
            f"[bo] skipped: invalid bounds [{allowed_lower}, {allowed_upper}]",
            flush=True,
        )
        return None

    try:
        # n_startup_trials=0 — we already pre-load `valid` observations via
        # add_trial() below. Without this, Optuna's default startup count (10)
        # forces RandomSampler fallback for the first 10 calls, which (with
        # fixed seed) returns the SAME deterministic LR every iteration.
        # Bug observed in 2026-04-26 GP run: every exploration suggestion was
        # 1.7670e-05 because we were stuck in seeded random sampling.
        study = optuna.create_study(
            direction="minimize",
            sampler=GPSampler(seed=rng_seed, n_startup_trials=0),
        )

        distribution = FloatDistribution(allowed_lower, allowed_upper, log=True)
        for lr, loss in valid:
            # Clamp observations into bounds (GP can't seed with out-of-range values)
            clamped_lr = max(allowed_lower, min(allowed_upper, lr))
            trial = optuna.trial.create_trial(
                params={"lr": clamped_lr},
                distributions={"lr": distribution},
                value=float(loss),
            )
            study.add_trial(trial)

        # Ask next LR via EI
        asked = study.ask({"lr": distribution})
        suggested = float(asked.params["lr"])

        # Defensive validation
        if not math.isfinite(suggested) or suggested <= 0:
            print(f"[bo] rejected GP output: {suggested}", flush=True)
            return None

        # Defensive clamp
        suggested = max(allowed_lower, min(allowed_upper, suggested))

        print(
            f"[bo] GP EI suggestion: {suggested:.4e} "
            f"(from {len(valid)} obs, range=[{allowed_lower:.2e}, {allowed_upper:.2e}])",
            flush=True,
        )
        return suggested

    except Exception as exc:
        print(f"[bo] GP suggest failed: {type(exc).__name__}: {exc}", flush=True)
        return None
