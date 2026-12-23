"""The ns-3 5G network, used as the RL environment.

One episode is one run of the ns-3 program network-simulation (environment/main.cc). Every 1 ms step the simulator prints one line
'@FYP {json}' with, for every SBS, its state, action mask, the five reward terms and its metrics; Python answers with
one action per SBS on stdin. Each observation is checked before use: states and reward terms lie in 0-1, and every
generated packet is delivered, dropped or still waiting.
"""
import json
import os
import select
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import NS3_ROOT, NetworkConfig

STATE_DIM = 10              # traffic, buffer, SINR, mode one-hot (4), dwell, transition, free MBS capacity
ACTION_DIM = 4              # 0 ACTIVE, 1 SM1, 2 SM2, 3 SM3
ACTIONS = ('ACTIVE', 'SM1', 'SM2', 'SM3')
TERMS = ('energy', 'throughput', 'loss', 'delay', 'switching')


# =====================================================================================================================
# 1. One observation of all SBSs
# =====================================================================================================================

@dataclass
class Observation:
    states: np.ndarray      # (SBSs, 10), every value 0-1
    masks: np.ndarray       # (SBSs, 4), 1 = feasible action
    terms: np.ndarray       # (SBSs, 5) reward terms, every value 0-1 (absent in the first observation)
    metrics: list           # per SBS: power_w, delivered_packets, drops, arrivals, served_sinr_db, ...
    done: bool
    raw: dict               # the full line, kept for the logs

    @classmethod
    def parse(cls, raw, n_sbs, first=False):
        states = np.asarray(raw['state']).reshape(n_sbs, STATE_DIM)
        masks = np.asarray(raw['mask']).reshape(n_sbs, ACTION_DIM)
        if not np.isfinite(states).all() or np.any(states < 0) or np.any(states > 1):
            raise ValueError('state bounds')
        terms = None
        if not first:
            totals = raw['totals']
            if totals['generated'] != totals['delivered'] + totals['dropped'] + totals['waiting']:
                raise ValueError('packet accounting mismatch')
            terms = np.asarray(raw['components']).reshape(n_sbs, len(TERMS))
            if not np.isfinite(terms).all() or np.any(terms < 0) or np.any(terms > 1):
                raise ValueError('reward component bounds')
        return cls(states, masks, terms, raw.get('metrics', []), bool(raw.get('done', False)), raw)


# =====================================================================================================================
# 2. The simulator process
# =====================================================================================================================

class Ns3Simulator:
    """Starts one simulator run per episode and exchanges observations and actions with it over stdio."""

    def __init__(self, network: NetworkConfig, timeout_s=120.0):
        self.network = network
        self.timeout_s = timeout_s
        self.proc = None
        self._buffer = b''
        self._log = None
        self._err = None

    @staticmethod
    def binary():
        path = NS3_ROOT / 'build/scratch/fyp-gym-bridge/ns3.40-network-simulation-optimized'
        if path.exists():
            return path
        matches = list(path.parent.glob('ns3.40-network-simulation-*'))
        if len(matches) != 1:
            raise FileNotFoundError(path)
        return matches[0]

    def start(self, seed, load, log_dir: Path, episode, sbs_loads=None):
        """Start one episode; returns the first observation."""
        command = [str(self.binary())] + self.network.simulator_flags(seed, load, sbs_loads)
        env = os.environ.copy()
        env['LD_LIBRARY_PATH'] = str(NS3_ROOT / 'build/lib')
        self._log = (log_dir / f'simulator-{episode}.log').open('w')
        self._err = (log_dir / f'simulator-{episode}.stderr').open('w')
        self._buffer = b''
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
                                     text=True, bufsize=1, cwd=log_dir, env=env)
        return Observation.parse(self._read_line(), self.network.sbs, first=True)

    def step(self, actions):
        """Send one action per SBS, return the next observation."""
        self.proc.stdin.write(' '.join(map(str, actions)) + '\n')
        self.proc.stdin.flush()
        return Observation.parse(self._read_line(), self.network.sbs)

    def finish(self):
        """Wait for the simulator to end after the last step; a non-zero exit code is an error."""
        self.proc.wait(timeout=30)
        code = self.proc.returncode
        self._close_files()
        self.proc = None
        if code:
            raise RuntimeError(f'simulator exit {code}')

    def kill(self):
        """Stop a running simulator (after an error)."""
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._close_files()
        self.proc = None

    # ---- reading '@FYP' lines with a time limit ----

    def _read_line(self):
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            if b'\n' in self._buffer:
                raw, self._buffer = self._buffer.split(b'\n', 1)
                line = raw.decode() + '\n'
                self._log.write(line)
                self._log.flush()
                if line.startswith('@FYP '):
                    return json.loads(line[5:])
                continue
            ready, _, _ = select.select([self.proc.stdout], [], [], max(0, deadline - time.monotonic()))
            if not ready:
                break
            data = os.read(self.proc.stdout.fileno(), 65536)
            if not data:
                raise RuntimeError(f'simulator exited {self.proc.poll()}')
            self._buffer += data
        raise TimeoutError('bounded simulator observation timeout')

    def _close_files(self):
        for f in (self._log, self._err):
            if f and not f.closed:
                f.close()
