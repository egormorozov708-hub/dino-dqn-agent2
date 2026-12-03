"""Tabular core: state discretization + the Q table.

This is the tabular counterpart of the DQN build's ``dino_model.py``. Instead
of a neural network approximating Q(s, a), the agent keeps a plain lookup
table. The continuous 16-dim feature vector from the page is compressed into a
compact discrete state with a fixed binning scheme, so the table is small
enough to fill inside a one-minute budget.

The *same* binning runs in Python (for the batch learning update) and in
JavaScript (for the in-page rollout). ``test_env.py`` / ``check_all.py`` assert
the two agree on random states, so a mismatch cannot silently corrupt the
table.

State layout (1152 states):

    time-to-contact  12 bins   (F[1], when no obstacle -> last bin)
    obstacle type     6 bins   0 none / 1 cactus-S / 2 cactus-L
                               / 4 bird-low (duck) / 5 bird-high (ignore)
    dino pose        4 bins    0 run / 1 jump-up / 2 jump-down / 3 duck
    game speed       4 bins   (F[6])

"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Discretization
# ---------------------------------------------------------------------------
TT_BINS = 12        # time-to-contact bins
TYPE_BINS = 6       # obstacle-type bins
DINO_BINS = 4       # dino-pose bins
SPEED_BINS = 4      # game-speed bins
NUM_STATES = TT_BINS * TYPE_BINS * DINO_BINS * SPEED_BINS  # 1152

NUM_ACTIONS = 3
STATE_DIM = 16


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def bin_index(state) -> int:
    """Single-state binning. Mirrors ``__binIndex`` in ``dino_env.py``."""
    s = [float(v) for v in state]

    t = int(_clamp01(s[1]) * TT_BINS)
    if t >= TT_BINS:
        t = TT_BINS - 1

    if s[0] < 0.5:
        typ = 0
    elif s[4] >= 0.5:
        typ = 4 if s[5] <= 0.55 else 5
    else:
        typ = 2 if s[2] >= 0.28 else 1

    if s[8] >= 0.5:
        dino = 3
    elif s[7] >= 0.5:
        dino = 1 if s[15] >= 0.5 else 2
    else:
        dino = 0

    sp = int(_clamp01(s[6]) * SPEED_BINS)
    if sp >= SPEED_BINS:
        sp = SPEED_BINS - 1

    return ((t * TYPE_BINS + typ) * DINO_BINS + dino) * SPEED_BINS + sp


def bin_indices(states: np.ndarray) -> np.ndarray:
    """Vectorized binning of an ``(n, 16)`` feature array."""
    s = np.asarray(states, dtype=np.float64)

    t = (np.clip(s[:, 1], 0.0, 1.0) * TT_BINS).astype(np.int64)
    np.clip(t, 0, TT_BINS - 1, out=t)

    present = s[:, 0] >= 0.5
    bird = s[:, 4] >= 0.5
    cactus = present & ~bird
    typ = np.zeros(len(s), dtype=np.int64)
    typ[cactus & (s[:, 2] >= 0.28)] = 2
    typ[cactus & (s[:, 2] < 0.28)] = 1
    typ[present & bird & (s[:, 5] <= 0.55)] = 4
    typ[present & bird & (s[:, 5] > 0.55)] = 5

    jumping = s[:, 7] >= 0.5
    rising = s[:, 15] >= 0.5
    dino = np.zeros(len(s), dtype=np.int64)
    dino[jumping & rising] = 1
    dino[jumping & ~rising] = 2
    dino[s[:, 8] >= 0.5] = 3

    sp = (np.clip(s[:, 6], 0.0, 1.0) * SPEED_BINS).astype(np.int64)
    np.clip(sp, 0, SPEED_BINS - 1, out=sp)

    return ((t * TYPE_BINS + typ) * DINO_BINS + dino) * SPEED_BINS + sp


# ---------------------------------------------------------------------------
# Q table
# ---------------------------------------------------------------------------
class QTable:
    """A ``(NUM_STATES, NUM_ACTIONS)`` float32 Q table."""

    def __init__(self, num_states: int = NUM_STATES,
                 num_actions: int = NUM_ACTIONS) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.q = np.zeros((num_states, num_actions), dtype=np.float32)
        self.learn_steps = 0

    def flat(self) -> list[float]:
        """Row-major flattening, ready to hand to the page."""
        return self.q.reshape(-1).tolist()

    def argmax(self, state) -> int:
        return int(np.argmax(self.q[bin_index(state)]))

    def row(self, state) -> np.ndarray:
        return self.q[bin_index(state)]

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "q": torch.from_numpy(self.q),
                "state_dim": STATE_DIM,
                "num_states": self.num_states,
                "num_actions": self.num_actions,
                "learn_steps": getattr(self, "learn_steps", 0),
            },
            path,
        )

    def load(self, path: str | Path) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.q = ck["q"].numpy().astype(np.float32).copy()
        self.learn_steps = int(ck.get("learn_steps", 0))
        return True
