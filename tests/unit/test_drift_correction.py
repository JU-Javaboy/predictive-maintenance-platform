import numpy as np
import pandas as pd
import importlib
import pytest

module = importlib.import_module("c1_sensor_quality.sensor-drift-correction.sse_correction")
main = importlib.import_module("c1_sensor_quality.sensor-drift-correction.main")

def test_find_best_jump_split_detects_step():
    rng = np.random.default_rng(123123)
    seg1 = rng.normal(loc=1000.0, scale=2.0, size=30)
    seg2 = rng.normal(loc=1250.0, scale=2.0, size=30)
    values = np.concatenate([seg1, seg2])

    split_idx, reduction = module._find_best_jump_split(values, min_seg_size=5)

    assert split_idx == 30
    assert reduction > 0


def test_affine_to_baseline_zero_std_fallback():
    flat = pd.Series([500.0, 500.0, 500.0, 500.0])
    out = module._affine_to_baseline(flat, mu_base=600.0, std_base=15.0)

    np.testing.assert_allclose(out.to_numpy(), np.full(4, 600.0))


def test_resolve_baseline_raises_when_empty():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-10", periods=5, freq="h"),
            "rpm": [100.0, 101.0, 99.0, 100.5, 99.5],
        }
    )

    with pytest.raises(ValueError, match="No baseline values"):
        module._resolve_baseline(
            df,
            machine_id="M1",
            col="rpm",
            baseline_start=pd.Timestamp("2026-01-01"),
            baseline_end=pd.Timestamp("2026-01-02"),
            baseline_values=None,
        )


def test_correct_sensor_drift_per_machine_and_csv(tmp_path):
    rng = np.random.default_rng(123123)
    ts = pd.date_range("2026-01-01", periods=40, freq="h")

    # Machine A: baseline ~1000 in first 20h, drifts/jumps to ~1100 in last 20h
    m1_rpm = np.concatenate([rng.normal(1000.0, 5.0, 20), rng.normal(1100.0, 5.0, 20)])
    # Machine B: steady ~2000 across all 40h
    m2_rpm = rng.normal(2000.0, 10.0, 40)

    df = pd.DataFrame(
        {
            "Unnamed: 0": range(80),
            "machine_id": ["M1"] * 40 + ["M2"] * 40,
            "timestamp": list(ts) + list(ts),
            "rpm": np.concatenate([m1_rpm, m2_rpm]),
        }
    )
    # Shuffle rows to ensure timestamp sorting works
    df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    out_file = tmp_path / "corrected.csv"
    result = main.correct_sensor_drift(
        df,
        baseline_start=pd.Timestamp("2026-01-01 00:00:00"),
        baseline_end=pd.Timestamp("2026-01-01 20:00:00"),
        baseline_values={},
        column_name="rpm",
        min_seg_size=5,
        min_reduction_ratio=0.05,
        output_csv=out_file,
    )

    assert "rpm_corrected" in result.columns
    assert len(result) == 80
    assert out_file.exists()

    written = pd.read_csv(out_file)
    assert "Unnamed: 0" not in written.columns