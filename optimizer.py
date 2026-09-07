"""Risk Parity position sizing (Step 6)."""

import numpy as np
from scipy.optimize import minimize

# Volatility floor: any asset with annualised volatility below this is
# treated as if it had exactly this volatility, everywhere it's used. This
# guards the risk-contribution maths against division-by-zero / NaN blowups
# from a degenerate (near-constant) return series.
MIN_ANNUALISED_VOL = 0.0001

# No single sector should end up dominating the allocation. This isn't an
# optimiser constraint (the optimiser only knows about individual assets,
# not sectors) — it's a post-hoc sanity check the caller runs after the
# fact and flags to the user if breached.
SECTOR_CAP = 0.40

# If the per-asset caps are so tight that they can't even sum to 1 (so no
# feasible portfolio exists), relax every cap by this multiplier and retry,
# up to this many times, before giving up and falling back to equal weight.
CAP_RELAXATION_STEP = 0.10
MAX_RELAXATIONS = 3


def _risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    marginal = cov @ weights
    return weights * marginal


def _objective(weights: np.ndarray, cov: np.ndarray) -> float:
    rc = _risk_contributions(weights, cov)
    avg_rc = rc.mean()
    return float(np.sum((rc - avg_rc) ** 2))


def _build_covariance(returns_df) -> np.ndarray:
    """Annualised covariance matrix, with every asset's volatility floored
    at MIN_ANNUALISED_VOL before it's used anywhere — including inside the
    correlation matrix, where a truly constant (zero-variance) column would
    otherwise produce NaN correlations and silently poison every weight."""
    raw_vols = returns_df.std().values * np.sqrt(252)
    vols = np.maximum(raw_vols, MIN_ANNUALISED_VOL)

    corr = returns_df.corr().values
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)

    return np.outer(vols, vols) * corr, vols


def risk_parity_weights(returns_df, user_risk: float):
    """returns_df: DataFrame of daily returns, one column per selected asset,
    in the same order the caller wants weights back. user_risk in [0, 1].

    Returns (weights, diagnostics). diagnostics['equal_weight_fallback'] is
    True if the constraints were infeasible even after relaxation and the
    result is a plain equal-weight split instead of an optimised one."""
    diagnostics = {"equal_weight_fallback": False, "relaxations_applied": 0, "insufficient_data": False}

    n = returns_df.shape[1] if returns_df is not None else 0

    # Not enough data to compute a covariance matrix at all — nothing to
    # optimise. Equal weight is the only sane fallback.
    if returns_df is None or returns_df.empty or n == 0 or len(returns_df) < 2:
        diagnostics["insufficient_data"] = True
        diagnostics["equal_weight_fallback"] = True
        return np.ones(max(n, 1)) / max(n, 1), diagnostics

    cov, vols = _build_covariance(returns_df)
    max_vol = vols.max()
    risk_scores = vols / max_vol

    weights = None
    for attempt in range(MAX_RELAXATIONS + 1):
        relax_factor = 1.0 + attempt * CAP_RELAXATION_STEP
        max_weights = np.clip(0.25 * (1 - 0.5 * risk_scores) * (1 + 0.4 * user_risk) * relax_factor, 1e-4, 1.0)

        if max_weights.sum() < 1.0:
            # Mathematically infeasible before even calling the optimiser —
            # the caps can't sum to 1, so no point trying to solve.
            diagnostics["relaxations_applied"] = attempt
            continue

        bounds = [(0.0, float(mw)) for mw in max_weights]
        w0 = np.minimum(np.ones(n) / n, max_weights)
        w0 = w0 / w0.sum()
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        result = minimize(
            _objective, w0, args=(cov,), method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-14},
        )

        if result.success and abs(np.sum(result.x) - 1.0) < 0.01:
            weights = result.x
            diagnostics["relaxations_applied"] = attempt
            break
        diagnostics["relaxations_applied"] = attempt

    if weights is None:
        weights = np.ones(n) / n
        diagnostics["equal_weight_fallback"] = True

    # --- Maths safety net, applied unconditionally before the weights are
    # ever displayed or used elsewhere. ---
    weights = np.asarray(weights, dtype=float)

    if (weights < 0).any():
        weights = np.clip(weights, 0, None)
        total = weights.sum()
        weights = weights / total if total > 0 else np.ones(n) / n

    total = weights.sum()
    if not (0.999 <= total <= 1.001):
        weights = weights / total if total > 0 else np.ones(n) / n

    return weights, diagnostics
