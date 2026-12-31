"""Constants shared by the C1 anomaly detector.

``FEATURES`` is frozen: it is the exact column order the saved RandomForest was
trained on. The evidence columns computed for the quality report must never be
added to it.

The per-mode medians are not here: they live in ``imputation_params.json``, next
to ``quality.py``, so data cleaning and anomaly detection read the same values.
Everything the detector needs that the cleaning settings do not contain (the
z-score scales fitted on the training slice, the guardrail thresholds, the
sensor resolutions and the fleet share lookup) is a constant below.
"""

import pandas as pd

#: Hugging Face repository that holds the deployed model artifact.
DEFAULT_MODEL_REPO_ID = "ragjunior/maintenance-sensor-anomaly-predictor"

#: Tag the service loads by default. Promotion moves it; rollback moves it back.
DEFAULT_MODEL_REVISION = "champion"

#: File name inside the model repository.
MODEL_FILENAME = "anomaly_detector_rf.pkl"

OPERATING_MODES = ["NORMAL", "HIGH_LOAD", "IDLE", "OVERLOAD"]
SENSORS = ["pressure", "rpm_corrected", "temperature", "vibration", "power"]

OPERATING_MODE_CLASSES = {mode: index for index, mode in enumerate(OPERATING_MODES)}

#: Labels produced by the trained classifier.
ANOMALY_TYPES = ["normal", "sensor_frozen", "sensor_spike"]

#: Exact output columns of ``AnomalyDetector.predict``.
PREDICTION_COLUMNS = [
    "anomaly_type",
    "anomaly_confidence",
    *[f"probability_{label}" for label in ANOMALY_TYPES],
]

#: Model confidence at or below which the deterministic guardrails may replace
#: the model's verdict.
PREDICTION_CONFIDENCE_THRESHOLD = 0.5

#: Confidence reported when a guardrail rule fires. It must stay above
#: ``PREDICTION_CONFIDENCE_THRESHOLD`` so a guarded row is not sent through the
#: fallback twice.
GUARDRAIL_CONFIDENCE = 0.8

#: Exact model input, in the order expected by the saved classifier.
FEATURES = [
    *[f"z_score_{sensor}" for sensor in SENSORS],
    "repeated_recently_any",
    "operating_mode_class",
    "resolution_gap_max",
]

#: Per-mode scale used with the medians from ``imputation_params.json`` to build
#: the z-scores the classifier was trained on. Fit on the training slice.
MODE_SENSOR_SCALES = {
    "NORMAL": {
        "pressure": 2.396497499590686,
        "rpm_corrected": 25.186262879783143,
        "temperature": 11.068097286475194,
        "vibration": 2.413352730897005,
        "power": 15.766554474168501,
    },
    "HIGH_LOAD": {
        "pressure": 2.404953763971218,
        "rpm_corrected": 24.891443614401403,
        "temperature": 11.098892456082067,
        "vibration": 2.4163267382199516,
        "power": 15.800736615145281,
    },
    "IDLE": {
        "pressure": 2.3997126655362018,
        "rpm_corrected": 24.998563979466475,
        "temperature": 10.98101959960603,
        "vibration": 2.408662675919117,
        "power": 15.724157162087536,
    },
    "OVERLOAD": {
        "pressure": 2.3938877934387155,
        "rpm_corrected": 24.771198161615423,
        "temperature": 10.961150237244917,
        "vibration": 2.4167123624928104,
        "power": 15.746947681326466,
    },
}

#: Exclusive z-score band ``(low, high)`` per sensor. A reading is a spike when
#: its z-score is below ``low`` or above ``high``. One band covers every
#: operating mode because the z-score is already computed against that mode's
#: median and scale.
ZSCORE_BANDS = {
    "pressure": (-3.0, 2.25),
    "rpm_corrected": (-5.0, 5.0),
    "temperature": (-10.0, 10.0),
    "vibration": (-2.0, 2.5),
    "power": (-3.0, 2.5),
}

#: Decimals normally exposed by each sensor. A reading with fewer decimals is
#: on a coarser grid, which is the frozen-sensor signal.
RESOLUTION_BASELINE = {
    "pressure": 12,
    "rpm_corrected": 11,
    "temperature": 13,
    "vibration": 14,
    "power": 12,
}

#: A reading with fewer decimals than this is too coarse to be a normal
#: reading. The training generator freezes ``vibration`` at ``5.0`` (one
#: decimal) while normal readings expose at least eight.
FROZEN_MAX_DECIMALS = 2

#: Number of training machines that emitted the same value. Report evidence
#: only: a value absent from the lookup is assumed to come from one machine.
SHARE_LOOKUP = {"vibration": {5.0: 20}}
SHARE_DEFAULT = 1

REPEAT_WINDOW = pd.Timedelta(days=7)
