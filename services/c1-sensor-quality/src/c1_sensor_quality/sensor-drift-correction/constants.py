import pandas as pd

"""
Defines the constants used in the sensor drift correction module.
The per machine baseline mean and standard deviation values are used to compute correction factors for sensor readings.
The baseline start timestamp is used to identify the baseline period for reference, or to compute the baseline statistics 
if it changes.
"""

#: Hugging Face dataset repo and the revision that holds the cleaned data.
HF_REPO_ID = "ragjunior/predictive-maintenance-platform-dataset"
HF_CLEANED_CONFIG = "cleaned"
HF_CLEANED_TAG = "cleaned"

PER_MACHINE_VALUES = {
    "M001": {"baseline_mean": 1628.7352829881409, "baseline_std": 518.989},
    "M002": {"baseline_mean": 1633.574343685775, "baseline_std": 514.395},
    "M003": {"baseline_mean": 1627.6505592773688, "baseline_std": 515.910},
    "M004": {"baseline_mean": 1626.1091742734982, "baseline_std": 522.866},
    "M005": {"baseline_mean": 1627.5746730850976, "baseline_std": 519.369},
    "M006": {"baseline_mean": 1635.3468155761907, "baseline_std": 520.625},
    "M007": {"baseline_mean": 1630.164381321774, "baseline_std": 514.505},
    "M008": {"baseline_mean": 1633.988410125964, "baseline_std": 511.152},
    "M009": {"baseline_mean": 1633.8192181639804, "baseline_std": 513.878},
    "M010": {"baseline_mean": 1632.608375491306, "baseline_std": 519.438},
    "M011": {"baseline_mean": 1634.7457150970226, "baseline_std": 509.718},
    "M012": {"baseline_mean": 1630.4616167856414, "baseline_std": 516.254},
    "M013": {"baseline_mean": 1630.72371946864, "baseline_std": 520.163},
    "M014": {"baseline_mean": 1632.679322010723, "baseline_std": 518.007},
    "M015": {"baseline_mean": 1632.003958005983, "baseline_std": 516.709},
    "M016": {"baseline_mean": 1627.5225439489325, "baseline_std": 514.162},
    "M017": {"baseline_mean": 1626.2261597226197, "baseline_std": 520.838},
    "M018": {"baseline_mean": 1621.5248717427025, "baseline_std": 519.491},
    "M019": {"baseline_mean": 1626.8543458325482, "baseline_std": 514.789},
    "M020": {"baseline_mean": 1631.2980385123633, "baseline_std": 520.025},
}
BASELINE_START = pd.Timestamp("2013-01-14 00:00:00")
BASELINE_END = pd.Timestamp("2013-07-14 23:00:00")
MINIMUM_REDUCTION_RATIO = 0.05  # How much the SEE must be reduced to consider the correction valid.
# If the reduction ratio is less than this value, the correction is not applied.
