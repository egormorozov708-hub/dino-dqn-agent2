"""Deep integration checks for the Dino agent: invariants across every layer.

Run: python check_all.py            # live wayou.github.io page
     python check_all.py --mirror   # offline exact wayou mirror (CI)

Asserts game/env/agent invariants that the micro-tests do not cover: episode
reset state, keyboard-only action semantics, reward wiring, replay-buffer
wrap-around, n-step bootstraps, checkpoint schema, and JS/Python bin parity over
many random states.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from dino_agent import DinoAgent, ReplayBuffer
from dino_env import ACTIONS, FastDinoEnv
from dino_setup import game_url, launch_browser, new_game_page
from dino_table import (
    NUM_ACTIONS,
    NUM_STATES,
    STATE_DIM,
    QTable,
    bin_indices,
)
from playwright.sync_api import sync_playwright

FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    if cond:
        print(f"  ok   {msg}")
    else:
        print(f"  FAIL {msg}")
        FAILS.append(msg)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirror", action="store_true",
                        help="use the offline exact wayou mirror")
    args = parser.parse_args()

    check(len(ACTIONS) == NUM_ACTIONS == 3, "action space is 3")
    check(ACTIONS == ("nothing", "jump", "duck"), "action names are keys")

    # --- replay buffer wrap-around -------------------------------------
    buf = ReplayBuffer(capacity=10, state_dim=STATE_DIM)
    raw = {
        "states": np.arange(8 * STATE_DIM, dtype=np.float32).reshape(8, STATE_DIM),
        "next_states": np.ones((8, STATE_DIM), dtype=np.float32),
        "actions": np.arange(8, dtype=np.int64) % NUM_ACTIONS,
        "rewards": np.arange(8, dtype=np.float32),
        "dones": np.zeros(8, dtype=np.float32),
    }
    buf.push_batch(raw)
    check(len(buf) == 8, "buffer size after first batch")
    buf.push_batch(raw)
    check(len(buf) == 10, "buffer caps at capacity")
    # Second batch starts at pos 8: slots 8,9 then wraps to 0,1,....
    check(buf.states[8][0] == 0.0, "slot 8 = second batch item 0")
    check(buf.states[9][0] == float(1 * STATE_DIM),
          "slot 9 = second batch item 1")
    check(buf.states[0][0] == float(2 * STATE_DIM),
          "wrap-around slot 0 = second batch item 2")

    # --- checkpoint schema ---------------------------------------------
    agent = DinoAgent(NUM_STATES, NUM_ACTIONS, state_dim=STATE_DIM)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = str(Path(tmpdir) / "check_all_tmp.pt")
        agent.save(tmp)
        ck = torch.load(tmp, map_location="cpu", weights_only=True)
    for key in ("q", "state_dim", "num_states", "num_actions", "learn_steps"):
        check(key in ck, f"checkpoint has key '{key}'")
    check(ck["state_dim"] == STATE_DIM and ck["num_actions"] == NUM_ACTIONS,
          "checkpoint dims match")
    check(tuple(ck["q"].shape) == (NUM_STATES, NUM_ACTIONS),
          "checkpoint table shape matches")

    url = game_url(prefer_mirror=args.mirror)
    with sync_playwright() as p:
        browser = launch_browser(p, headless=True)
        page = new_game_page(browser, url)
        fast = FastDinoEnv(page)

        # --- episode reset invariants ----------------------------------
        fast.reset()
        st = page.evaluate("""() => {
            const r = window.Runner.instance_;
            return { xPos: r.tRex.xPos, startX: r.tRex.config.START_X_POS,
                     yPos: r.tRex.yPos, ground: r.tRex.groundYPos,
                     crashed: r.crashed, playing: r.playing,
                     activated: r.activated, intro: r.playingIntro,
                     jumping: r.tRex.jumping, ducking: r.tRex.ducking,
                     runningTime: r.runningTime, speed: r.currentSpeed };
        }""")
        check(st["xPos"] == st["startX"], f"reset xPos == START_X_POS ({st['xPos']})")
        check(st["yPos"] == st["ground"], "reset yPos == groundYPos")
        check(st["crashed"] is False and st["playing"] is True, "reset alive & playing")
        check(st["activated"] is True and st["intro"] is False,
              "reset skips intro but keeps the world moving")
        check(st["jumping"] is False and st["ducking"] is False,
              "reset starts grounded and standing")

        # --- keyboard action semantics ---------------------------------
        # Jump: Space lifts the dino, then it lands by itself.
        page.evaluate("() => window.__fast.act(1)")
        check(page.evaluate("() => Runner.instance_.tRex.jumping") is True,
              "Space starts a jump")
        for _ in range(45):
            page.evaluate("() => { window.__vt += 1000/60; "
                          "Runner.instance_.update(); }")
        check(page.evaluate("() => Runner.instance_.tRex.jumping") is False,
              "dino lands after a full jump")

        # Duck: ArrowDown crouches on the ground and releases cleanly.
        page.evaluate("() => window.__fast.act(2)")
        check(page.evaluate("() => Runner.instance_.tRex.ducking") is True,
              "ArrowDown crouches on the ground")
        page.evaluate("() => window.__fast.act(0)")
        check(page.evaluate("() => Runner.instance_.tRex.ducking") is False,
              "releasing ArrowDown stands the dino up")

        # Speed-drop: ArrowDown while airborne is not a crouch.
        fast.reset()
        page.evaluate("() => window.__fast.act(1)")
        for _ in range(6):
            page.evaluate("() => { window.__vt += 1000/60; "
                          "Runner.instance_.update(); }")
        drop = page.evaluate("""() => {
            const d = Runner.instance_.tRex;
            window.__fast.act(2);
            return { speedDrop: d.speedDrop, jumping: d.jumping,
                     ducking: d.ducking };
        }""")
        check(drop["speedDrop"] is True and drop["jumping"] is True
              and drop["ducking"] is False,
              "ArrowDown in the air triggers a speed-drop, not a crouch")
        page.evaluate("() => window.__fast.act(0)")

        # --- rollout action/reward invariants --------------------------
        table = QTable(NUM_STATES, NUM_ACTIONS)
        table.q[:] = np.linspace(-1.0, 1.0, table.q.size, dtype=np.float32
                                 ).reshape(table.q.shape)
        fast.set_table(table.flat())
        fast.set_death_penalty(-1.0)
        fast.set_reward(0.1, -0.05)
        fast.set_duck_waste(-0.5)
        fast.set_jump_waste(-0.5)
        fast.set_air_waste(-0.03)
        fast.set_duck_hold_waste(-0.03)
        fast.set_waste_distances(200, 300, 300, 300)
        fast.set_nstep(0.99, 3)
        fast.set_start_speed(6.0)
        for _ in range(5):
            out = fast.rollout([4] * 2000, epsilon=0.3)
            ok_a = set(np.unique(out["actions"]).tolist()) <= set(range(NUM_ACTIONS))
            ok_s = (out["states"].shape == (2000, STATE_DIM)
                    and out["next_states"].shape == (2000, STATE_DIM))
            ok_r = np.isfinite(out["rewards"]).all()
            ok_n = ((out["states"] >= 0.0).all() and (out["states"] <= 1.0).all())
            ok_d = set(np.unique(out["dones"]).tolist()) <= {0.0, 1.0}
            if not (ok_a and ok_s and ok_r and ok_n and ok_d):
                break
        check(ok_a, "rollout actions valid")
        check(ok_s, "rollout state/next_state shapes")
        check(ok_r, "rollout rewards finite")
        check(ok_n, "rollout states normalized to [0,1]")
        check(ok_d, "rollout dones in {0,1}")

        # --- n-step bootstrap coefficient ------------------------------
        # Every non-terminal transition must discount its N-step bootstrap by
        # gamma**steps (steps in 1..nstep); terminal ones must be masked to 0,
        # matching the stored done flag.
        b = out["bootstraps"]
        d = out["dones"]
        allowed = np.array([0.0, 0.99 ** 1, 0.99 ** 2, 0.99 ** 3], dtype=np.float64)
        near = np.min(np.abs(b.astype(np.float64)[:, None] - allowed[None, :]), axis=1)
        ok_b = bool(np.all(near < 1e-5))
        ok_bl = bool(np.all(b[d == 1.0] == 0.0))
        ok_bn = bool(np.all(b[(d == 0.0) & (b > 0.0)] <= 0.99 ** 1 + 1e-6))
        check(ok_b, "bootstrap coefs in {0, gamma, gamma^2, gamma^3}")
        check(ok_bl, "terminal transitions have zero bootstrap")
        check(ok_bn, "non-terminal bootstrap <= gamma")

        # --- JS binning vs Python binning over many random states ------
        rng = np.random.RandomState(1)
        worst = 0
        for _ in range(200):
            x = rng.rand(STATE_DIM).astype(np.float32)
            js_b = page.evaluate("(x) => __binIndex(x)", x.tolist())
            worst = max(worst, abs(js_b - int(bin_indices(x[None, :])[0])))
        check(worst == 0, f"JS/Python binning over 200 states (max {worst})")

        # --- Python table lookup agrees with the JS lookup -------------
        x = rng.rand(STATE_DIM).astype(np.float32)
        js_row = page.evaluate("(x) => window.__fast.qrow(x)", x.tolist())
        py_row = table.row(x).tolist()
        diff = max(abs(a - b) for a, b in zip(js_row, py_row))
        check(diff < 1e-5, f"Python/JS table lookup agrees (max {diff:.2e})")

        # --- policy API behaves and stays valid ------------------------
        fast.set_policy(min_hold=8, margin=0.05, smooth=False,
                        duck_only_bird=False, lazy=0.4)
        page.evaluate("() => window.__fast._resetPolicy()")
        ev = fast.evaluate(5000, 1)
        check(isinstance(ev["frames"], int) and ev["frames"] >= 0,
              "evaluate returns frame count")
        check(ev["crashed"] in (True, False), "evaluate crashed is bool")
        for k in ("airborne", "duck", "jumps", "ducks", "speedDrops",
                  "unnecessaryJumps", "unnecessaryDucks"):
            check(k in ev, f"evaluate reports '{k}'")

        # --- reward config actually wired ------------------------------
        page.evaluate("() => { window.__aliveReward = 7.0; }")
        out = fast.rollout([1] * 10, epsilon=1.0)
        check(out["rewards"].max() > 1.0, "alive_reward config affects rollout")

        # --- waste penalties actually wired ----------------------------
        fast.set_reward(0.1, 0.0)
        fast.set_jump_waste(0.0)
        fast.set_air_waste(0.0)
        fast.set_start_speed(6.0)
        base = fast.rollout([1] * 3000, epsilon=1.0)["rewards"].sum()
        fast.set_jump_waste(-5.0)
        fast.set_air_waste(-5.0)
        penalised = fast.rollout([1] * 3000, epsilon=1.0)["rewards"].sum()
        check(penalised < base, "jump/air waste penalties lower the return")

        browser.close()

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s)")
        for f in FAILS:
            print("  -", f)
        raise SystemExit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
