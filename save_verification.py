from pathlib import Path
from datetime import datetime
import csv
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "fyp-results"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = RESULTS / f"verification_{STAMP}"
OUT.mkdir(parents=True, exist_ok=True)

print(f"Running Tests A-G. Saving evidence to:\n{OUT}", flush=True)

command = [str(ROOT / "ns3"), "run", "test-asm-env-v2-bridge"]
result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)

log = result.stdout + "\n" + result.stderr
(OUT / "verification.log").write_text(log)

if result.returncode != 0:
    print(log)
    print("Verification failed. Log saved.")
    sys.exit(result.returncode)

fields = [
    "step", "time_ms", "sbs", "mode", "localQ", "mbsQ",
    "totalQ", "qMax", "arrivals", "servedBySbs",
    "servedByMbs", "throughput_Mbps", "overflowDrop",
    "delayDrop", "power_W", "meanDelay_ms", "reward",
    "switch"
]

pattern = re.compile(
    r"SBS(\d+) mode=(\w+) localQ=(\d+) mbsQ=(\d+) "
    r"totalQ=(\d+)/(\d+) arrivals=(\d+) "
    r"servedBySbs=(\d+) servedByMbs=(\d+) "
    r"throughput=([\d.]+) Mbps overflowDrop=(\d+) "
    r"delayDrop=(\d+).*?power=([\d.]+) W "
    r"meanDelay=([\d.]+) ms reward=([-\d.]+) "
    r"switch=(\d+)"
)

rows = {"A": [], "B": [], "C": [], "D": []}
current_test = None
step = None
time_ms = None

for line in result.stdout.splitlines():
    heading = re.search(r"TEST ([ABCD]):", line)
    if heading:
        current_test = heading.group(1)

    step_match = re.search(r"^Step (\d+) time=([\d.]+) ms", line)
    if step_match:
        step = int(step_match.group(1))
        time_ms = float(step_match.group(2))

    match = pattern.search(line)
    if match and current_test is not None:
        values = match.groups()
        rows[current_test].append([
            step, time_ms, int(values[0]), values[1],
            *[int(v) for v in values[2:9]],
            float(values[9]),
            int(values[10]), int(values[11]),
            float(values[12]), float(values[13]),
            float(values[14]), int(values[15])
        ])

for test, data in rows.items():
    filename = OUT / f"test_{test}.csv"
    with filename.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(data)
    print(f"Test {test}: {len(data)} rows -> {filename.name}")

# Tests E-G currently print summary results rather than per-step rows.
# Save those real results as one-row summary CSV files.
summary_patterns = {
    "E": (
        r"TEST E PASSED: (\d+) invariant checks across (\d+) steps\.",
        ["invariant_checks", "steps"],
    ),
    "F": (
        r"TEST F PASSED: (\d+) packet conservation checks across (\d+) steps\.",
        ["conservation_checks", "steps"],
    ),
    "G": (
        r"TEST G PASSED: (\d+) SBS FIFO records, "
        r"(\d+) MBS FIFO records, (\d+) Round-Robin checks\.",
        ["sbs_fifo_records", "mbs_fifo_records", "round_robin_checks"],
    ),
}

summary_results = {}

for test, (regex, metric_names) in summary_patterns.items():
    match = re.search(regex, log)

    if not match:
        print(f"ERROR: Test {test} PASS message not found.")
        sys.exit(1)

    metrics = dict(zip(metric_names, map(int, match.groups())))
    summary_results[test] = metrics

    filename = OUT / f"test_{test}.csv"

    with filename.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test", "status", *metric_names])
        writer.writerow([test, "PASSED", *metrics.values()])

    print(f"Test {test}: summary -> {filename.name}")

# Create one overall verification summary covering Tests A-G.
summary_file = OUT / "verification_summary.csv"

with summary_file.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "test", "status", "evidence_file",
        "data_rows", "details"
    ])

    for test in "ABCD":
        writer.writerow([
            test,
            "PASSED" if rows[test] else "NO_DATA",
            f"test_{test}.csv",
            len(rows[test]),
            "Per-step simulation measurements",
        ])

    for test in "EFG":
        metrics = summary_results[test]
        details = "; ".join(
            f"{name}={value}"
            for name, value in metrics.items()
        )

        writer.writerow([
            test,
            "PASSED",
            f"test_{test}.csv",
            1,
            details,
        ])

print("Overall summary -> verification_summary.csv")

print("\nEvidence saved successfully.")