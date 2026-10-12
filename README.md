# Energy-Efficient SBS Sleep/Wake Scheduling Using Federated Multi-Agent DDQN

Development checkpoint, 12 October 2026. This version is **not fully validated**.

Architecture: 5G-LENA observations → C++ CP2 state/reward calculations → DDQN sleep/wake actions → optional FedAvg of online network parameters. See `METHODOLOGY_FORMULA_AUDIT.md` and `overnight/rl-environment-audit-20261012/REPORT.md` for exact formula coverage, assumptions and missing inputs.

## Current status

The NR and logical runners, seven-agent trainer, optional FedAvg, formula tests and passive diagnostics are included. `StartingMcsDl=1` is configured before device installation; adaptive MCS remains enabled. Actions are ACTIVE=0, SM1=1, SM2=2, SM3=3. The 50-record limit and 50 ms deadline are unchanged. Existing `@FYP` JSON remains the training interface.

**Known defect:** application-send gating and reduced gNB TxPower do not fully suppress queued NR radio transmissions during modeled sleep. Packets already submitted to the NR stack can start new PHY transmissions and be decoded while the SBS is modeled unavailable. Completed pre-sleep transmissions must be distinguished from these new transmissions. Modeled energy savings do not demonstrate physical radio shutdown. See `overnight/sleep-service-20261012/REPORT.md`. No sleep-service fix is included.

Actual NR MBS offloading and measured MBS available capacity remain incomplete. Logical offloading is not equivalent to NR offloading. Seven-agent training and FedAvg exist, but full end-to-end NR validation is pending. The proposed offloading design is documentation only.

## Installation and build

Use a separate development installation of ns-3.40 with the dependency revisions in `docs/DEPENDENCIES.md`. Place this repository at `scratch/fyp-gym-bridge`. Never apply these instructions to the preserved original installation. From the development ns-3 root:

```bash
git apply --check scratch/fyp-gym-bridge/patches/0001-fyp-only-scratch.patch
git apply --check scratch/fyp-gym-bridge/patches/0002-nr-diagnostic-traces.patch
git apply scratch/fyp-gym-bridge/patches/0001-fyp-only-scratch.patch
git apply scratch/fyp-gym-bridge/patches/0002-nr-diagnostic-traces.patch
./ns3 configure --disable-examples --disable-tests --out=build --build-profile=optimized -- -DFYP_ONLY_SCRATCH=ON -DNS3_CCACHE=OFF
./ns3 build fyp-nr-train fyp-logical-train test-methodology-environment -j 4
```

The patches are already applied in the current codex workspace; do not apply them twice. They add isolated scratch selection and passive NR traces, without scheduler decision changes.

## Focused checks and bounded runs

Install NumPy and PyTorch into your own Python environment. From the development ns-3 root:

```bash
mkdir -p scratch/fyp-gym-bridge/outputs
g++ -std=c++17 scratch/fyp-gym-bridge/test-methodology-formulas.cc -o scratch/fyp-gym-bridge/outputs/test-methodology-formulas
scratch/fyp-gym-bridge/outputs/test-methodology-formulas
./ns3 run test-methodology-environment --no-build --cwd scratch/fyp-gym-bridge/outputs
python3 scratch/fyp-gym-bridge/test-ddqn-methodology.py
python3 -c 'print("0\n" * 10, end="")' | ./ns3 run 'fyp-nr-train --numSbs=1 --uesPerSbs=20 --steps=10 --seed=13 --load=1' --no-build --cwd scratch/fyp-gym-bridge/outputs
```

A bounded logical seven-agent FedAvg smoke test (not NR validation):

```bash
python3 scratch/fyp-gym-bridge/train-ddqn.py --backend logical --transport pipe --agents 7 --sbs 7 --ues-per-sbs 2 --steps 20 --episodes 1 --seed 13 --load 0.1 --fedavg-interval 10 --output scratch/fyp-gym-bridge/outputs/logical-smoke
```

Choose a new output directory for each trainer run. These examples are reproduction instructions; the checkpoint preparation itself does not run training.

## Reproduce sleep-service diagnostics

The saved harness runs bounded one-SBS/20-UE tests and a queue-stressing SM3 sequence:

```bash
python3 scratch/fyp-gym-bridge/overnight/sleep-service-20261012/run.py
python3 scratch/fyp-gym-bridge/overnight/sleep-service-20261012/analyze.py
```

The harness intentionally asserts the workspace path `/home/saman/ns-allinone-3.40/ns-3.40-codex` and expects the optimized binary. It is not portable unchanged and regenerates its case outputs. Review the harness before rerunning. Raw traces/logs are excluded from Git; compact summaries and packet evidence are included. Other dated reports preserve the MCS startup and load diagnostics. Some older scripts and reports reference local paths and excluded raw outputs.

## Repository contents

C++ sources and tests remain at the repository root. `train-ddqn.py` implements live interaction and optional FedAvg; `ddqn-agent.py` implements Double DQN. `patches/` contains only necessary external integration changes. `overnight/` contains explicitly selected reports, harnesses and compact evidence. Historical tracked verification evidence is preserved. Build outputs, virtual environments, raw logs/traces, PCAPs and checkpoints are excluded.
