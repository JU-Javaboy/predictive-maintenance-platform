from pathlib import Path

import pandas as pd

from .constants import (
    BASELINE_END,
    BASELINE_START,
    MINIMUM_REDUCTION_RATIO,
    OUTPUT_PATH,
    PER_MACHINE_VALUES,
)
from .sse_correction import _calibrate_group, _resolve_baseline

"""
Detects and corrects sensor drift in time series data using a baseline period for reference.
The module provides functions to identify drift, compute correction factors, and apply corrections to the sensor readings.
The main function, `correct_sensor_drift`, takes a DataFrame containing sensor readings and timestamps
It then applies the correction factors to the sensor readings, adding a new column with the corrected values, and adding the
appropriate flags.
"""


def correct_sensor_drift(
    df: pd.DataFrame,
    baseline_start: pd.Timestamp = BASELINE_START,
    baseline_end: pd.Timestamp = BASELINE_END,
    baseline_values: dict = PER_MACHINE_VALUES,
    column_name: str = "rpm",
    min_seg_size: int = 5,
    min_reduction_ratio: float = MINIMUM_REDUCTION_RATIO,
    max_splits: int = 10,
    output_csv: str | Path | None = OUTPUT_PATH,
) -> pd.DataFrame:
    """
    Entry point for the sensor drift correction module. Takes a DataFrame
    containing sensor readings and timestamps, applies recursive jump-split
    segment calibration, and returns a DataFrame with corrected values and flags.
    """
    if df.empty:
        return df.copy()

    if "machine_id" in df.columns:
        parts = []
        for machine_id, g_df in df.groupby("machine_id", sort=False):
            mu_base, std_base = _resolve_baseline(
                g_df,
                machine_id=str(machine_id),
                col=column_name,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                baseline_values=baseline_values,
            )
            parts.append(
                _calibrate_group(
                    g_df,
                    col=column_name,
                    mu_base=mu_base,
                    std_base=std_base,
                    min_seg_size=min_seg_size,
                    min_reduction_ratio=min_reduction_ratio,
                    max_splits=max_splits,
                )
            )
        result = pd.concat(parts, ignore_index=True)
    else:
        mu_base, std_base = _resolve_baseline(
            df,
            machine_id=None,
            col=column_name,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            baseline_values=baseline_values,
        )
        result = _calibrate_group(
            df,
            col=column_name,
            mu_base=mu_base,
            std_base=std_base,
            min_seg_size=min_seg_size,
            min_reduction_ratio=min_reduction_ratio,
            max_splits=max_splits,
        )

    print(f"Sensor drift correction completed. Output DataFrame shape: {result.shape}")
    if output_csv is not None:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned = result.drop(columns=["Unnamed: 0"], errors="ignore")
        cleaned.to_csv(out_path, index=False)
        print(f"Wrote CSV to {out_path}", flush=True)

    return result


if __name__ == "__main__":
    csv_path = (
        Path(__file__).resolve().parents[5]
        / "data/processed/cleaned_predictive_maintenance_data.csv"
    )
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    correct_sensor_drift(df)
