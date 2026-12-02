import numpy as np
import pandas as pd


def _affine_to_baseline(
    seg: pd.Series, mu_base: float, std_base: float
) -> pd.Series:
    s = seg.astype(float)
    mu_seg = s.mean()
    std_seg = s.std(ddof=1)
    if pd.isna(std_seg) or std_seg == 0 or pd.isna(std_base) or std_base == 0:
        return s - (mu_seg - mu_base)
    return ((s - mu_seg) / std_seg) * std_base + mu_base


def _find_best_jump_split(
    values: np.ndarray,
    min_seg_size: int = 5,
) -> tuple[int | None, float]:
    """Return `(best_split_idx, best_reduction)` maximizing SSE reduction in O(n)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)

    if n < 2 * min_seg_size:
        return None, 0.0

    prefix_sum = np.concatenate(([0.0], np.cumsum(arr)))
    prefix_sq = np.concatenate(([0.0], np.cumsum(arr * arr)))

    total_sum = prefix_sum[-1]
    total_sq = prefix_sq[-1]
    total_sse = total_sq - (total_sum * total_sum) / n
    if total_sse <= 0.0:
        return None, 0.0

    ks = np.arange(min_seg_size, n - min_seg_size + 1)
    left_n = ks.astype(float)
    right_n = (n - ks).astype(float)

    left_sum = prefix_sum[ks]
    left_sq = prefix_sq[ks]
    right_sum = total_sum - left_sum
    right_sq = total_sq - left_sq

    sse_left = left_sq - (left_sum * left_sum) / left_n
    sse_right = right_sq - (right_sum * right_sum) / right_n

    # Clamp tiny floating-point roundoff below zero
    sse_left = np.maximum(sse_left, 0.0)
    sse_right = np.maximum(sse_right, 0.0)

    reductions = total_sse - (sse_left + sse_right)
    best_idx = int(np.argmax(reductions))
    best_reduction = float(reductions[best_idx])

    if best_reduction <= 0.0:
        return None, 0.0

    return int(ks[best_idx]), best_reduction


def _find_recursive_splits(
    values: pd.Series | np.ndarray,
    min_seg_size: int = 5,
    min_reduction_ratio: float = 0.005,
    max_splits: int = 10,
) -> list[int]:
    """Recursively find jump split indices whose SSE reduction meets the threshold."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)

    if n < 2 * min_seg_size or max_splits <= 0:
        return []

    full_sse = float(np.sum((arr - arr.mean()) ** 2))
    if full_sse <= 0.0:
        return []

    split_indices: list[int] = []

    def resplit(start: int, end: int) -> None:
        if len(split_indices) >= max_splits or (end - start) < 2 * min_seg_size:
            return
        k_local, reduction = _find_best_jump_split(
            arr[start:end], min_seg_size=min_seg_size
        )
        if k_local is not None and (reduction / full_sse) >= min_reduction_ratio:
            k_global = start + k_local
            split_indices.append(k_global)
            resplit(start, k_global)
            resplit(k_global, end)

    resplit(0, n)
    return sorted(split_indices)


def _calibrate_group(
    group_df: pd.DataFrame,
    col: str,
    mu_base: float,
    std_base: float,
    min_seg_size: int = 5,
    min_reduction_ratio: float = 0.005,
    max_splits: int = 10,
) -> pd.DataFrame:
    out = group_df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.sort_values("timestamp").reset_index(drop=True)

    s = out[col].astype(float)
    valid = s.dropna()

    split_valid_pos = _find_recursive_splits(
        valid.to_numpy(),
        min_seg_size=min_seg_size,
        min_reduction_ratio=min_reduction_ratio,
        max_splits=max_splits,
    )

    valid_positions = valid.index.to_numpy()
    split_row_positions = sorted(int(valid_positions[p]) for p in split_valid_pos)

    calibrated = pd.Series(np.nan, index=out.index, dtype=float)
    segment_id = pd.Series(-1, index=out.index, dtype=int)
    jump_flag = pd.Series(False, index=out.index, dtype=bool)

    boundaries = [0] + split_row_positions + [len(out)]
    for seg_idx, (seg_start, seg_end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        seg_valid = s.iloc[seg_start:seg_end].dropna()
        if not seg_valid.empty:
            calibrated.loc[seg_valid.index] = _affine_to_baseline(
                seg_valid, mu_base, std_base
            )
            segment_id.iloc[seg_start:seg_end] = seg_idx

    for pos in split_row_positions:
        if 0 <= pos < len(jump_flag):
            jump_flag.iloc[pos] = True

    out[f"{col}_corrected"] = calibrated
    out["drift_segment"] = segment_id
    out["jump_flag"] = jump_flag
    out["split_count"] = len(split_row_positions)
    return out


def _resolve_baseline(
    group_df: pd.DataFrame,
    machine_id: str | None,
    col: str,
    baseline_start: pd.Timestamp,
    baseline_end: pd.Timestamp,
    baseline_values: dict | None,
) -> tuple[float, float]:
    if baseline_values and machine_id in baseline_values:
        entry = baseline_values[machine_id]
        return float(entry["baseline_mean"]), float(entry["baseline_std"])

    ts = pd.to_datetime(group_df["timestamp"])
    mask = (ts >= pd.Timestamp(baseline_start)) & (ts < pd.Timestamp(baseline_end))
    base_vals = group_df.loc[mask, col].astype(float).dropna()
    if base_vals.empty:
        raise ValueError(
            f"No baseline values for machine={machine_id!r} between "
            f"{baseline_start} and {baseline_end}."
        )
    return float(base_vals.mean()), float(base_vals.std(ddof=1))