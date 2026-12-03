"""Train the Dino tabular Q-learning agent inside a wall-clock budget.

The agent learns on the real wayou/t-rex-runner page and controls the dino
only with synthetic Space / ArrowDown keys. The heavy lifting happens inside
the browser: ``FastDinoEnv.rollout`` runs the game *and* the ε-greedy Q-table
lookup in JavaScript, returning whole batches of transitions after a single
round-trip. Python only performs the tabular updates, so thousands of
environment frames are processed per second.

Rewards beyond plain survival shape the visible behaviour:
``air_waste``/``jump_waste`` discourage empty-air jumps, ``duck_waste`` /
``duck_hold_waste`` discourage pointless crouching, and the waste distances
make a jump/duck count as "useful" only when the matching obstacle is close.

Usage:
    python train.py                     # 60-second budget (default)
    python train.py --seconds 120       # longer run
    python train.py --seconds 60 --resume
    python train.py --mirror            # train on the offline exact mirror
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

from dino_agent import DinoAgent
from dino_env import FastDinoEnv
from dino_setup import game_url, launch_browser, new_game_page
from dino_table import NUM_ACTIONS, NUM_STATES, STATE_DIM, QTable
from playwright.sync_api import sync_playwright

MODEL_PATH = Path("dino_qtable.pt")
BEST_PATH = Path("dino_qtable_best.pt")
LOG_PATH = Path("stats/train_log.csv")
EVAL_PATH = Path("stats/eval_log.csv")

# Training hyperparameters (all overridable from the CLI).
DEFAULTS = dict(
    rollout_decisions=3000,  # decisions collected per Python round-trip
    lr=0.2,                  # tabular step size (tables tolerate a big lr)
    updates=8,               # table passes per rollout batch
    min_buffer=6000,         # transitions before learning starts
    batch_size=2048,
    skip_start=4,            # frame-skip at t=0 (coarse, fast early learning)
    skip_end=1,              # frame-skip at t=budget (full 60 Hz control)
    epsilon_start=1.0,
    epsilon_end=0.05,
    death_penalty=-1.0,      # terminal penalty (kept small: -1 is enough to avoid)
    alive_reward=0.1,        # per-frame reward for staying alive
    waste_penalty=-0.05,     # penalty for holding a no-op action (anti-spam)
    duck_waste=-0.01,        # penalty for crouching with no low/mid bird near
    jump_waste=-0.01,        # penalty for jumping with no useful obstacle near
    air_waste=0.0,           # per-frame penalty for airborne time with no obstacle
    duck_hold_waste=-0.02,   # per-frame penalty for pointless crouching
    jump_waste_dist=300.0,   # a jump is "useful" only inside this obstacle distance
    duck_waste_dist=300.0,   # a duck is "useful" only inside this bird distance
    air_waste_dist=300.0,    # airborne frames are charged outside this distance
    duck_hold_dist=300.0,    # crouch frames are charged outside this bird distance
    nstep=3,                 # n-step return horizon (faster credit assignment)
    gamma=0.99,              # discount factor (used in the n-step target)
    start_speed_min=6.0,     # episode start speed sampled uniformly in
    start_speed_max=12.0,    #   [min, max]; >=8.5 spawns pterodactyls
    eval_every=10.0,         # seconds between greedy evaluations
    eval_decisions=60_000,   # decision cap for one greedy evaluation episode
    save_every=20.0,
    browser_frames=400_000,  # recycle the page/browser after this many frames
)


def eps_for(progress: float) -> float:
    progress = min(max(progress, 0.0), 1.0)
    return DEFAULTS["epsilon_start"] * (
        DEFAULTS["epsilon_end"] / DEFAULTS["epsilon_start"]
    ) ** progress


def curriculum_speed(progress: float, lo: float, hi: float) -> float:
    """Quadratic ramp from lo to hi, keeping early training easy."""
    progress = min(max(progress, 0.0), 1.0)
    return lo + (hi - lo) * (progress ** 2)


def skip_for(progress: float, skip_start: int, skip_end: int) -> int:
    """Linear frame-skip ramp from coarse to fine control."""
    progress = min(max(progress, 0.0), 1.0)
    return max(1, round(skip_start + (skip_end - skip_start) * progress))


def evaluate(fast: FastDinoEnv, table: QTable, start_speed: float,
             max_decisions: int, frame_skip: int) -> dict:
    fast.set_start_speed(start_speed)
    fast.set_table(table.flat())
    return fast.evaluate(max_decisions, frame_skip)


def robust_eval(fast: FastDinoEnv, table: QTable, start_speed: float,
                max_decisions: int, episodes: int = 3) -> dict:
    """Median-of-N greedy evaluation with aggregated behaviour metrics.

    A single lucky episode is not evidence of an infinite policy, so best-model
    selection uses several episodes and the median survival. The behaviour
    totals (airborne frames, pointless ducks, ...) are summed over all
    episodes so the caller can see whether the policy plays cleanly or just
    survives by flailing.
    """
    fast.set_start_speed(start_speed)
    fast.set_table(table.flat())
    frames = []
    air = 0
    duck = 0
    bad_jumps = 0
    bad_ducks = 0
    speed_drops = 0
    total = 0
    for _ in range(episodes):
        res = fast.evaluate(max_decisions, 1)
        frames.append(res["frames"])
        air += res["airborne"]
        duck += res["duck"]
        bad_jumps += res["unnecessaryJumps"]
        bad_ducks += res["unnecessaryDucks"]
        speed_drops += res["speedDrops"]
        total += res["frames"]
    frames.sort()
    med = frames[len(frames) // 2]
    return {"frames": med, "all": frames, "crashed": med < max_decisions,
            "airborne": air, "duck": duck, "unnecessary_jumps": bad_jumps,
            "unnecessary_ducks": bad_ducks, "speed_drops": speed_drops,
            "total_frames": total}


def open_fast_env(playwright, url: str, args) -> tuple[object, FastDinoEnv]:
    """Launch a browser and configure a fresh in-page fast environment.

    Everything that shapes the reward lives in the page, so a replacement
    browser must be configured identically to the first one.
    """
    browser = launch_browser(playwright, headless=True)
    page = new_game_page(browser, url)
    fast = FastDinoEnv(page)
    fast.set_death_penalty(args.death_penalty)
    fast.set_reward(args.alive_reward, args.waste_penalty)
    fast.set_duck_waste(args.duck_waste)
    fast.set_jump_waste(args.jump_waste)
    fast.set_air_waste(args.air_waste)
    fast.set_duck_hold_waste(args.duck_hold_waste)
    fast.set_waste_distances(args.jump_waste_dist, args.duck_waste_dist)
    fast.set_nstep(args.gamma, args.nstep)
    return browser, fast


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Dino Q-table agent.")
    parser.add_argument("--seconds", type=float, default=60.0,
                        help="wall-clock training budget in seconds")
    parser.add_argument("--resume", action="store_true",
                        help="load an existing dino_qtable.pt before training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rollout-decisions", type=int, default=DEFAULTS["rollout_decisions"])
    parser.add_argument("--updates", type=int, default=DEFAULTS["updates"])
    parser.add_argument("--skip-start", type=int, default=DEFAULTS["skip_start"])
    parser.add_argument("--skip-end", type=int, default=DEFAULTS["skip_end"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--death-penalty", type=float, default=DEFAULTS["death_penalty"])
    parser.add_argument("--alive-reward", type=float, default=DEFAULTS["alive_reward"])
    parser.add_argument("--waste-penalty", type=float, default=DEFAULTS["waste_penalty"])
    parser.add_argument("--duck-waste", type=float, default=DEFAULTS["duck_waste"])
    parser.add_argument("--jump-waste", type=float, default=DEFAULTS["jump_waste"])
    parser.add_argument("--air-waste", type=float, default=DEFAULTS["air_waste"])
    parser.add_argument("--duck-hold-waste", type=float,
                        default=DEFAULTS["duck_hold_waste"])
    parser.add_argument("--jump-waste-dist", type=float,
                        default=DEFAULTS["jump_waste_dist"])
    parser.add_argument("--duck-waste-dist", type=float,
                        default=DEFAULTS["duck_waste_dist"])
    parser.add_argument("--mirror", action="store_true",
                        help="use the offline exact wayou mirror instead of the "
                             "live wayou.github.io page")
    parser.add_argument("--nstep", type=int, default=DEFAULTS["nstep"])
    parser.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    parser.add_argument("--recycle-frames", type=int,
                        default=DEFAULTS["browser_frames"],
                        help="restart the browser after this many frames; a "
                             "long-lived headless page eventually stops "
                             "answering page.evaluate")
    parser.add_argument("--speed-max", type=float, default=DEFAULTS["start_speed_max"])
    parser.add_argument("--speed-min", type=float, default=DEFAULTS["start_speed_min"])
    parser.add_argument("--random-start", action="store_true",
                        default=True,
                        help="randomize the episode start speed uniformly in "
                             "[speed-min, speed-max] (default)")
    parser.add_argument("--ramp", dest="random_start", action="store_false",
                        help="use the quadratic speed ramp instead of randomizing")
    parser.add_argument("--fixed-speed", action="store_true",
                        help="train at a constant start speed (--speed-min) for "
                             "the whole run, matching the game's real default")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    agent = DinoAgent(NUM_STATES, NUM_ACTIONS, state_dim=STATE_DIM, lr=args.lr,
                      gamma=args.gamma, batch_size=DEFAULTS["batch_size"])
    if args.resume and agent.load(MODEL_PATH):
        print(f"Resumed from {MODEL_PATH} ({agent.learn_steps} prior updates).")

    url = game_url(prefer_mirror=args.mirror)
    with sync_playwright() as p:
        browser, fast = open_fast_env(p, url, args)
        frames_in_browser = 0

        def recycle() -> None:
            """Replace the browser with a fresh one, keeping the Q table."""
            nonlocal browser, fast, frames_in_browser
            try:
                browser.close()
            except Exception:  # noqa: BLE001 - the page may already be dead
                pass
            browser, fast = open_fast_env(p, url, args)
            fast.set_table(agent.table.flat())
            frames_in_browser = 0

        log_file = open(LOG_PATH, "w", newline="", encoding="utf-8")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["elapsed_s", "frames", "fps", "episodes", "epsilon",
                             "speed_hi", "mean_loss", "best_dist", "mean_dist",
                             "airborne_pct", "duck_pct", "jumps", "ducks",
                             "bad_jumps", "bad_ducks"])
        eval_file = open(EVAL_PATH, "w", newline="", encoding="utf-8")
        eval_writer = csv.writer(eval_file)
        eval_writer.writerow(["elapsed_s", "frames", "start_speed", "distance",
                              "frames_survived", "crashed", "airborne_pct",
                              "duck_pct", "bad_jumps", "bad_ducks"])

        start = time.perf_counter()
        total_frames = 0
        total_episodes = 0
        total_dist = 0.0
        best_dist = 0.0
        # Seed the best-policy bar with any existing checkpoint so a short run
        # cannot clobber a better model already on disk.
        best_eval_dist = -1.0
        if BEST_PATH.exists():
            try:
                prior = QTable(NUM_STATES, NUM_ACTIONS)
                prior.load(BEST_PATH)
                prior_ev = robust_eval(fast, prior, 6.0,
                                       DEFAULTS["eval_decisions"], episodes=3)
                best_eval_dist = prior_ev["frames"]
                print(f"Existing {BEST_PATH}: median {prior_ev['frames']} frames "
                      f"{prior_ev['all']} (will only overwrite if beaten).")
            except Exception as exc:  # noqa: BLE001 - corrupt/old checkpoint
                print(f"Could not evaluate existing {BEST_PATH}: {exc}")
            finally:
                fast.set_table(agent.table.flat())
        last_eval = 0.0
        last_save = 0.0

        print(f"Training for {args.seconds:.0f}s (states={NUM_STATES}x{NUM_ACTIONS}, "
              f"updates/rollout={args.updates}, rollout={args.rollout_decisions}dec, "
              f"skip={args.skip_start}->{args.skip_end})...")

        while True:
            elapsed = time.perf_counter() - start
            if elapsed >= args.seconds:
                break
            progress = elapsed / args.seconds

            # A headless page that has run for ~10^6 frames eventually stops
            # answering page.evaluate (the renderer stalls and the call never
            # returns). The Q table lives in Python, so a fresh browser costs
            # only a relaunch and keeps long runs reliable.
            if args.recycle_frames > 0 and frames_in_browser >= args.recycle_frames:
                recycle()
                print(f"    recycled browser after {total_frames:,} frames")

            epsilon = eps_for(progress)
            # Speed curriculum. By default the episode start speed ramps
            # quadratically (gentle early, holding above the 8.5 bird threshold
            # later). With --random-start it is instead sampled uniformly from
            # [speed-min, speed-max] every episode, which trains one policy that
            # is robust across the whole speed range.
            if args.fixed_speed:
                speed = args.speed_min
                fast.set_start_speed(speed)
            elif args.random_start:
                speed = args.speed_max
                fast.set_speed_range(args.speed_min, args.speed_max)
            else:
                speed = curriculum_speed(min(1.0, progress * 1.5),
                                         args.speed_min, args.speed_max)
                fast.set_start_speed(speed)
            skip = skip_for(progress, args.skip_start, args.skip_end)

            skips = [skip] * args.rollout_decisions
            try:
                batch = fast.rollout(skips, epsilon)
            except Exception as exc:  # noqa: BLE001 - a dead page is recoverable
                print(f"    rollout failed ({exc}); recycling the browser")
                recycle()
                continue
            frames_in_browser += batch["frames"]
            total_frames += batch["frames"]
            total_episodes += batch["episodes"]
            total_dist += batch["sum_dist"]
            best_dist = max(best_dist, batch["best"])

            agent.buffer.push_batch(batch)

            losses = []
            for _ in range(args.updates):
                loss = agent.maybe_learn(DEFAULTS["min_buffer"])
                if loss is not None:
                    losses.append(loss)
            mean_loss = float(np.mean(losses)) if losses else 0.0

            fast.set_table(agent.table.flat())

            elapsed = time.perf_counter() - start
            fps = total_frames / max(elapsed, 1e-9)
            mean_dist = total_dist / max(total_episodes, 1)
            air_pct = 100.0 * batch["airborne"] / max(batch["frames"], 1)
            duck_pct = 100.0 * batch["duck"] / max(batch["frames"], 1)
            log_writer.writerow([f"{elapsed:.2f}", total_frames, f"{fps:.0f}",
                                 total_episodes, f"{epsilon:.3f}", f"{speed:.2f}",
                                 f"{mean_loss:.4f}", f"{best_dist:.0f}",
                                 f"{mean_dist:.0f}", f"{air_pct:.1f}",
                                 f"{duck_pct:.1f}", batch["jumps"], batch["ducks"],
                                 batch["unnecessary_jumps"],
                                 batch["unnecessary_ducks"]])
            log_file.flush()
            print(f"[{elapsed:5.1f}s] eps={epsilon:.2f} speed={speed:.1f} "
                  f"frames={total_frames:>7,} epsd={total_episodes:>4} "
                  f"loss={mean_loss:6.3f} best={best_dist:5.0f} "
                  f"mean={mean_dist:5.0f} air={air_pct:4.1f}% "
                  f"badJ={batch['unnecessary_jumps']:>4} "
                  f"badD={batch['unnecessary_ducks']:>3} fps={fps:,.0f}")

            if elapsed - last_eval >= DEFAULTS["eval_every"]:
                last_eval = elapsed
                # Evaluate at the game's default speed with several episodes;
                # the median guards against selecting a lucky single run.
                ev = robust_eval(fast, agent.table, 6.0,
                                 DEFAULTS["eval_decisions"], episodes=3)
                flag = "CRASH" if ev["crashed"] else "SURVIVED"
                ev_air = 100.0 * ev["airborne"] / max(ev["total_frames"], 1)
                ev_duck = 100.0 * ev["duck"] / max(ev["total_frames"], 1)
                print(f"    eval@6.0: median={ev['frames']} frames "
                      f"{ev['all']} air={ev_air:.1f}% duck={ev_duck:.1f}% "
                      f"badJ={ev['unnecessary_jumps']} "
                      f"badD={ev['unnecessary_ducks']} {flag}")
                eval_writer.writerow([f"{elapsed:.2f}", total_frames,
                                      "6.00", "", ev["frames"], ev["crashed"],
                                      f"{ev_air:.1f}", f"{ev_duck:.1f}",
                                      ev["unnecessary_jumps"],
                                      ev["unnecessary_ducks"]])
                eval_file.flush()
                agent.save(MODEL_PATH)
                # Keep the best-scoring greedy policy, not just the latest.
                if ev["frames"] > best_eval_dist:
                    best_eval_dist = ev["frames"]
                    agent.save(BEST_PATH)
                    print(f"    new best policy saved (median={ev['frames']})")
                last_save = elapsed

            if elapsed - last_save >= DEFAULTS["save_every"]:
                last_save = elapsed
                agent.save(MODEL_PATH)

        agent.save(MODEL_PATH)
        # Prefer the best policy found during training if it beats the last one.
        last_eval_res = evaluate(fast, agent.table, 6.0,
                                 DEFAULTS["eval_decisions"], 1)
        if best_eval_dist >= 0 and last_eval_res["frames"] <= best_eval_dist:
            if agent.load(BEST_PATH):
                # Keep the on-disk "latest" checkpoint consistent with the
                # policy that was actually selected, so a later --resume
                # continues from the best model rather than a worse last one.
                agent.save(MODEL_PATH)
                print(f"Restored best policy (frames={best_eval_dist}).")
        log_file.close()
        eval_file.close()

        # Final evaluation at the game's default start speed.
        final = evaluate(fast, agent.table, 6.0,
                         DEFAULTS["eval_decisions"], 1)
        f_air = 100.0 * final["airborne"] / max(final["frames"], 1)
        f_duck = 100.0 * final["duck"] / max(final["frames"], 1)
        print("\nFinal evaluation (start speed 6.0, greedy):")
        print(f"  distance ran : {final['distance']:.0f}")
        print(f"  frames alive : {final['frames']} "
              f"({final['frames'] / 60:.1f} game-seconds)")
        print(f"  crashed      : {final['crashed']}")
        print(f"  airborne     : {f_air:.1f}% of frames")
        print(f"  ducking      : {f_duck:.1f}% of frames")
        print(f"  jumps        : {final['jumps']} "
              f"(pointless {final['unnecessaryJumps']})")
        print(f"  ducks        : {final['ducks']} "
              f"(pointless {final['unnecessaryDucks']})")
        print(f"  model saved  : {MODEL_PATH}")
        print(f"  log          : {LOG_PATH}")

        browser.close()


if __name__ == "__main__":
    main()
