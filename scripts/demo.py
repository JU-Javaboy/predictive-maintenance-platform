"""Short live demo of the C1 sensor quality service (about 3 minutes).

Start the service first, then run this from the project root:

    uv run --directory services/c1-sensor-quality uvicorn c1_sensor_quality.main:app
    uv run python scripts/demo.py --pause

Use a freshly started service: the anomaly detector keeps a 7-day history and
only accepts batches in chronological order.

The demo sends real rows from the held-out test year (2014-01-15). The
ground-truth columns (anomaly labels, failure targets, drift flag) are removed
before sending, because live sensors do not report them. The script keeps them
locally to show the true label next to the model's prediction. It then injects
a few faults so every cleaning rule and the fallback are visible.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from c1_sensor_quality.parser import read_csv_rows

LOCAL_RAW_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data/raw/predictive_maintenance_data.csv"
)


def raw_data_path() -> Path:
    """The raw CSV: a local copy if present, otherwise the dataset's ``raw`` tag on Hugging Face."""
    if LOCAL_RAW_DATA_PATH.is_file():
        return LOCAL_RAW_DATA_PATH
    from clean_raw_data import download_raw_csv  # sibling script; imported lazily

    return download_raw_csv()


SENSOR_COLUMNS = ["temperature", "vibration", "pressure", "rpm", "power"]
LIVE_COLUMNS = ["timestamp", "machine_id", "operating_mode", *SENSOR_COLUMNS]

# Two consecutive windows from the test year. The first holds real frozen and
# spike anomalies; the second is used to show a rejected batch.
MAIN_WINDOW = ("2014-01-15 10:00:00", "2014-01-15 19:00:00")
REJECT_WINDOW = ("2014-01-15 20:00:00", "2014-01-16 01:00:00")

BOLD, DIM, RED, GREEN, YELLOW, CYAN, RESET = (
    "\033[1m",
    "\033[2m",
    "\033[31m",
    "\033[32m",
    "\033[33m",
    "\033[36m",
    "\033[0m",
)
DISPOSITION_COLOR = {
    "valid": GREEN,
    "repaired": CYAN,
    "quarantined": RED,
    "duplicate_excluded": YELLOW,
}


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def step(title: str, pause: bool) -> None:
    if pause:
        input(f"\n{DIM}[Enter] {title}{RESET}")
    print(f"\n{BOLD}== {title} {'=' * max(0, 70 - len(title))}{RESET}")


def call(base_url: str, method: str, path: str, body: dict | None = None) -> str:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        base_url + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read().decode()
    except urllib.error.HTTPError as error:
        sys.exit(f"{RED}{method} {path} failed ({error.code}): {error.read().decode()}{RESET}")
    except urllib.error.URLError as error:
        sys.exit(f"{RED}Cannot reach {base_url}: {error.reason}. Is the service running?{RESET}")


def load_window(start: str, end: str) -> list[dict]:
    """Real rows with start <= timestamp <= end, sorted by timestamp.

    The whole file is scanned: the published dataset is grouped by machine, so
    rows are not in time order and the window cannot stop early.
    """
    rows = []
    with open(raw_data_path(), encoding="utf-8") as raw_file:
        for _, row in read_csv_rows(raw_file):
            timestamp = row["timestamp"] or ""
            if start <= timestamp <= end:
                rows.append(row)
    rows.sort(key=lambda row: (row["timestamp"], row["machine_id"]))
    return rows


def to_live(row: dict) -> dict:
    """Keep only what a live sensor sends."""
    return {column: row[column] for column in LIVE_COLUMNS}


def build_main_batch(rows: list[dict]) -> tuple[dict, dict]:
    """Real rows plus a handful of injected faults. Returns (batch, truth)."""
    truth = {(row["machine_id"], row["timestamp"]): row["anomaly_type"] or "normal" for row in rows}
    records = [to_live(row) for row in rows]
    by_key = {(r["machine_id"], r["timestamp"]): r for r in records}

    def pick(machine: str, timestamp: str) -> dict:
        return by_key[(machine, f"2014-01-15 {timestamp}")]

    # 1. A dropped reading -> repaired with the per-mode median
    pick("M002", "11:00:00")["temperature"] = None
    # 2. Messy formatting -> normalised, still valid
    record = pick("M003", "12:00:00")
    record["machine_id"], record["operating_mode"] = " m003 ", record["operating_mode"].lower()
    # 3. Physically impossible value -> quarantined
    pick("M005", "14:00:00")["rpm"] = "-250"
    # 4. Live stream reports drift for one machine -> model answer withheld
    pick("M006", "15:00:00")["concept_drift_active"] = True

    injected = [
        # 5. Unknown machine ID
        {**pick("M001", "10:00:00"), "machine_id": "MX-7"},
        # 6. Timestamp in the future
        {**pick("M008", "18:00:00"), "timestamp": "2031-06-01 08:00:00"},
        # 7. Exact duplicate (sent twice)
        dict(pick("M009", "16:00:00")),
        # 8. Conflicting duplicate: same machine and hour, different temperature
        {**pick("M011", "17:00:00"), "temperature": "71.5"},
    ]
    records.extend(injected)
    return {"batch_id": "demo-2014-01-15-day", "records": records}, truth


def build_reject_batch(rows: list[dict]) -> dict:
    """Over 100 rows with more than 10% missing vibration -> whole batch rejected."""
    records = [to_live(row) for row in rows]
    for record in records[::6]:
        record["vibration"] = None
    return {"batch_id": "demo-2014-01-15-night", "records": records}


def describe(item: dict, truth: dict) -> str:
    record = item["record"]
    disposition = item["disposition"]
    color = DISPOSITION_COLOR.get(disposition, "")
    line = (
        f"{record['machine_id'] or '?':>7}  {record['timestamp'] or '?':19}  "
        f"{color}{disposition:18}{RESET}"
    )
    if item.get("quarantine_reason"):
        return line + f" {DIM}{item['quarantine_reason']}{RESET}"

    true_label = truth.get((record["machine_id"], record["timestamp"]), "?")
    predicted = item.get("predicted_anomaly_type")
    confidence = item.get("anomaly_confidence") or 0.0
    if item.get("fallback") == "conservative":
        model = f"{YELLOW}withheld ({', '.join(item['model_warnings'])}){RESET}"
    elif disposition == "repaired":
        model = f"{predicted} {confidence:.2f} {DIM}(imputed row, not graded){RESET}"
    else:
        mark = GREEN + "✓" if predicted == true_label else RED + "✗"
        model = f"{predicted} {confidence:.2f} {mark}{RESET}"
    flags = [f for f in item["flags"] if f != "suspect_sensor_spike"] + (
        ["spike_flag"] if "suspect_sensor_spike" in item["flags"] else []
    )
    return (
        line
        + f" model={model}  truth={true_label}"
        + (f"  {DIM}flags={','.join(flags)}{RESET}" if flags else "")
    )


def print_summary(summary: dict) -> None:
    print(
        f"  status={BOLD}{summary['status']}{RESET}  received={summary['received']}  "
        f"accepted={summary['accepted']}  repaired={summary['repaired']}  "
        f"quarantined={summary['quarantined']}  duplicates={summary['duplicates_excluded']}"
    )


# ------------------------------------------------------------------------------
# The demo
# ------------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000", help="C1 base URL")
    parser.add_argument("--pause", action="store_true", help="wait for Enter between steps")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    step("1. Service is up and the deployed model is identified", args.pause)
    for path in ("/health", "/ready"):
        print(f"  GET {path:9} -> {call(base, 'GET', path)}")
    model = json.loads(call(base, "GET", "/v1/model"))
    print(f"  GET /v1/model -> {BOLD}{model['model_name']} @ {model['model_version'][:12]}{RESET}")
    print(f"     source {model['source']}: {model['repository']} (revision {model['revision']})")
    print(f"     scikit-learn {model['sklearn_version']}")
    print(f"     labels {model['labels']}")

    main_rows = load_window(*MAIN_WINDOW)
    batch, truth = build_main_batch(main_rows)
    step(f"2. Send {len(batch['records'])} real test-year readings + injected faults", args.pause)
    response = json.loads(call(base, "POST", "/v1/quality/batches", batch))
    print_summary(response["summary"])

    items = response["records"]
    noteworthy = [
        item
        for item in items
        if item["disposition"] != "valid"
        or item["flags"]
        or item["fallback"] != "none"
        or item["predicted_anomaly_type"] not in (None, "normal")
        or truth.get((item["record"]["machine_id"], item["record"]["timestamp"])) != "normal"
    ]
    print(
        f"\n  {len(noteworthy)} of {len(items)} rows worth a look (the rest are clean + normal):\n"
    )
    for item in noteworthy:
        print("  " + describe(item, truth))

    scored = [
        i
        for i in items
        if i["disposition"] == "valid" and i["predicted_anomaly_type"] and i["fallback"] == "none"
    ]
    correct = sum(
        i["predicted_anomaly_type"]
        == truth.get((i["record"]["machine_id"], i["record"]["timestamp"]))
        for i in scored
    )
    print(f"\n  Model agrees with ground truth on {correct}/{len(scored)} complete rows it scored.")

    reject_batch = build_reject_batch(load_window(*REJECT_WINDOW))
    missing = sum(r["vibration"] is None for r in reject_batch["records"])
    step(
        f"3. Send a batch where {missing}/{len(reject_batch['records'])} rows lost vibration",
        args.pause,
    )
    response = json.loads(call(base, "POST", "/v1/quality/batches", reject_batch))
    print_summary(response["summary"])
    print(f"  reason: {response['summary']['reasons'][0]}")

    step("4. Monitoring counters (Prometheus /metrics)", args.pause)
    for line in call(base, "GET", "/metrics").splitlines():
        if line.startswith("c1_"):
            print(f"  {line}")
    print(f"\n  GET /ready -> {call(base, 'GET', '/ready')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
