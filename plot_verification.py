from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "fyp-results"

folders = sorted(RESULTS.glob("verification_*"))

if not folders:
    raise RuntimeError("No verification results found.")

OUT = folders[-1]
print(f"Reading CSV files from: {OUT}")


def load(test, sbs=0):
    path = OUT / f"test_{test}.csv"

    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    return [
        row for row in rows
        if int(row["sbs"]) == sbs
    ]


def numbers(rows, field):
    return [float(row[field]) for row in rows]


def save(filename):
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=200)
    plt.close()
    print(f"Saved: {filename}")


# TEST A: SBS and MBS packet service
a = load("A")

plt.figure(figsize=(9, 5))
plt.plot(numbers(a, "step"), numbers(a, "servedBySbs"),
         marker="o", label="Served by SBS0")
plt.plot(numbers(a, "step"), numbers(a, "servedByMbs"),
         marker="s", label="Served by MBS")
plt.xlabel("Simulation step")
plt.ylabel("Packets served per step")
plt.title("Test A: Traffic Service During Sleep-Wake Changes")
plt.grid(alpha=0.3)
plt.legend()
save("test_A_service.png")


# TEST B: Queue occupancy
b0 = load("B", 0)
b1 = load("B", 1)

plt.figure(figsize=(9, 5))
plt.plot(numbers(b0, "step"), numbers(b0, "totalQ"),
         marker="o", label="SBS0 total backlog")
plt.plot(numbers(b1, "step"), numbers(b1, "totalQ"),
         marker="s", label="SBS1 total backlog")
plt.axhline(float(b0[0]["qMax"]), linestyle="--",
            label="Queue limit (qMax)")
plt.xlabel("Simulation step")
plt.ylabel("Outstanding packets")
plt.title("Test B: Queue Occupancy Under Congestion")
plt.grid(alpha=0.3)
plt.legend()
save("test_B_queues.png")


# TEST B: Packet drops
steps = numbers(b0, "step")
overflow = [
    float(x["overflowDrop"]) + float(y["overflowDrop"])
    for x, y in zip(b0, b1)
]
delay = [
    float(x["delayDrop"]) + float(y["delayDrop"])
    for x, y in zip(b0, b1)
]

plt.figure(figsize=(9, 5))
plt.bar(steps, overflow, label="Overflow drops")
plt.bar(steps, delay, bottom=overflow, label="Delay drops")
plt.xlabel("Simulation step")
plt.ylabel("Dropped packets per step")
plt.title("Test B: Packet Drops Under Congestion")
plt.grid(axis="y", alpha=0.3)
plt.legend()
save("test_B_drops.png")


# TEST C: Actual SBS0 mode
c = load("C")
mode_values = {
    "ACTIVE": 0,
    "SM1": 1,
    "SM2": 2,
    "SM3": 3
}

plt.figure(figsize=(9, 5))
plt.step(
    numbers(c, "step"),
    [mode_values[row["mode"]] for row in c],
    where="post",
    label="SBS0 actual mode"
)
plt.yticks(list(mode_values.values()), list(mode_values.keys()))
plt.xlabel("Simulation step")
plt.ylabel("SBS0 mode")
plt.title("Test C: SM3 Sleep-Wake Mode Timeline")
plt.grid(alpha=0.3)
plt.legend()
save("test_C_timeline.png")

# TEST D: Full sleep-to-wake queue ownership timeline
d = load("D")

steps = numbers(d, "step")
local_queue = numbers(d, "localQ")
mbs_queue = numbers(d, "mbsQ")

plt.figure(figsize=(9, 5))
plt.plot(steps, local_queue, marker="o",
         label="SBS0 local queue")
plt.plot(steps, mbs_queue, marker="s",
         label="SBS0 MBS-owned queue")

plt.xlabel("Simulation step")
plt.ylabel("Outstanding packets")
plt.title("Test D: Sticky Offloading Across Sleep-Wake Cycle")
plt.grid(alpha=0.3)
plt.legend()
save("test_D_sticky_offload.png")

# ---------------------------------------------------------
# TESTS E-G: Summary-level verification graphs
# These CSV files contain real test summary counts,
# not per-step measurements.
# ---------------------------------------------------------

def load_summary(test):
    path = OUT / f"test_{test}.csv"

    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one summary row for Test {test}"
        )

    row = rows[0]

    if row["status"] != "PASSED":
        raise RuntimeError(
            f"Test {test} is not marked PASSED"
        )

    return row


def plot_check_summary(test, labels, values, filename, title):
    plt.figure(figsize=(9, 5))

    bars = plt.bar(labels, values)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom"
        )

    plt.ylabel("Verified checks / records")
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)

    # Leave room above bars for the count labels.
    plt.ylim(0, max(values) * 1.2)

    save(filename)


# TEST E: Queue invariant verification
e = load_summary("E")

plot_check_summary(
    "E",
    ["Queue invariant checks"],
    [int(e["invariant_checks"])],
    "test_E_invariants.png",
    f"Test E: {e['steps']} Steps — PASSED"
)


# TEST F: Packet conservation verification
f = load_summary("F")

plot_check_summary(
    "F",
    ["Conservation checks"],
    [int(f["conservation_checks"])],
    "test_F_conservation.png",
    f"Test F: {f['steps']} Steps — PASSED"
)


# TEST G: FIFO and Round-Robin verification
g = load_summary("G")

plot_check_summary(
    "G",
    [
        "SBS FIFO records",
        "MBS FIFO records",
        "Round-Robin checks"
    ],
    [
        int(g["sbs_fifo_records"]),
        int(g["mbs_fifo_records"]),
        int(g["round_robin_checks"])
    ],
    "test_G_fifo_rr.png",
    "Test G: FIFO and Round-Robin Verification — PASSED"
)

print("\nAll eight graphs generated successfully.")