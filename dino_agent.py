"""Tabular Q-learning agent for the Chrome Dino environment.

Same off-policy machinery as the DQN version, but the value function is a
plain table instead of a neural network:

* replay buffer with uniform sampling (identical to the DQN build),
* epsilon-greedy exploration with exponential decay,
* n-step returns bootstrapped from the table.

There is no target network and no gradient step: each sampled batch simply
moves the table entries towards their n-step TD targets. Because the state
space is discretized (see ``dino_table.py``), a table small enough to fit in
memory converges far faster than a network on a one-minute budget.

The environment runs inside the browser tab at many thousands of frames per
second, so the table updates — a handful of numpy ops per environment step —
are what paces the run.
"""

from __future__ import annotations

import random

import numpy as np

from dino_table import NUM_ACTIONS, NUM_STATES, QTable, bin_indices


class ReplayBuffer:
    """Fixed-capacity circular buffer of transitions."""

    def __init__(self, capacity: int, state_dim: int) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.bootstraps = np.ones(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(
        self,
        state: list[float],
        action: int,
        reward: float,
        next_state: list[float],
        done: bool,
        bootstrap: float = 1.0,
    ) -> None:
        i = self.pos
        self.states[i] = state
        self.next_states[i] = next_state
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = 1.0 if done else 0.0
        self.bootstraps[i] = 0.0 if done else bootstrap
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def push_batch(self, batch: dict) -> None:
        """Vectorized insert of a rollout's transitions."""
        n = len(batch["states"])
        if n <= 0:
            return
        cap = self.capacity
        boots = batch.get("bootstraps")
        if boots is None:
            boots = np.ones(n, dtype=np.float32)
        idx = (np.arange(self.pos, self.pos + n) % cap)
        self.states[idx] = batch["states"][:n]
        self.next_states[idx] = batch["next_states"][:n]
        self.actions[idx] = batch["actions"][:n]
        self.rewards[idx] = batch["rewards"][:n]
        self.dones[idx] = batch["dones"][:n]
        self.bootstraps[idx] = boots[:n]
        self.pos = int((self.pos + n) % cap)
        self.size = min(self.size + n, cap)

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
            self.bootstraps[idx],
        )

    def __len__(self) -> int:
        return self.size


class DinoAgent:
    """Owns the Q table and the tabular learning update."""

    def __init__(
        self,
        num_states: int = NUM_STATES,
        num_actions: int = NUM_ACTIONS,
        state_dim: int = 16,
        lr: float = 0.2,
        gamma: float = 0.99,
        buffer_size: int = 150_000,
        batch_size: int = 2048,
    ) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.state_dim = state_dim
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size

        self.table = QTable(num_states, num_actions)
        self.buffer = ReplayBuffer(buffer_size, state_dim)
        self.learn_steps = 0

    # -- action selection --------------------------------------------------
    def act(self, state: list[float], epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(self.num_actions)
        return int(np.argmax(self.table.q[bin_indices(np.asarray([state]))[0]]))

    # -- learning ----------------------------------------------------------
    def maybe_learn(self, min_buffer: int) -> float | None:
        """Run one tabular update if enough data is buffered.

        Returns the mean absolute TD error, or None while the buffer is small.
        """
        if len(self.buffer) < min_buffer:
            return None

        states, actions, rewards, next_states, _dones, bootstraps = (
            self.buffer.sample(self.batch_size)
        )

        s_idx = bin_indices(states)
        s2_idx = bin_indices(next_states)
        q = self.table.q

        # n-step target: rewards already carry the discounted sum and
        # `bootstraps` is gamma**n (0 on a terminal window), so the bootstrap
        # term is exactly b * max_a' Q(s', a').
        next_best = q[s2_idx].max(axis=1)
        targets = rewards + bootstraps * next_best

        old = q[s_idx, actions]
        td_error = targets - old

        # With a small table a batch hits the same cell many times. Averaging
        # the per-cell TD errors keeps the effective step size at `lr`
        # regardless of how often a state appears (a plain accumulate would
        # multiply the step by the collision count and oscillate).
        sum_td = np.zeros_like(q)
        count = np.zeros_like(q)
        np.add.at(sum_td, (s_idx, actions), td_error)
        np.add.at(count, (s_idx, actions), 1.0)
        hit = count > 0
        q[hit] += (self.lr * (sum_td[hit] / count[hit])).astype(np.float32)
        np.clip(q, -100.0, 100.0, out=q)

        self.learn_steps += 1
        return float(np.mean(np.abs(td_error)))

    # -- persistence -------------------------------------------------------
    def save(self, path) -> None:
        self.table.learn_steps = self.learn_steps
        self.table.save(path)

    def load(self, path) -> bool:
        ok = self.table.load(path)
        if ok:
            self.learn_steps = int(getattr(self.table, "learn_steps", 0))
        return ok

    def load_state(self, checkpoint: dict) -> None:
        self.table.q = checkpoint["q"].numpy().astype(np.float32).copy()
