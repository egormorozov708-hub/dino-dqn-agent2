"""Statistical evaluation of a trained agent.

Runs many greedy episodes (each with a fresh random obstacle sequence) and
reports the survival distribution plus behaviour metrics. A single lucky
60k-frame run is not proof of "infinite"; a high *median* is. The behaviour
numbers (airborne %, pointless jumps/ducks) show whether the policy survives by
playing cleanly or by flailing.

    python eval.py --episodes 30 --start-speed 6.0
    python eval.py --episodes 40 --mirror
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from dino_env import FastDinoEnv
from dino_setup import game_url, launch_browser, new_game_page
from dino_table import NUM_ACTIONS, NUM_STATES, QTable
from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Dino agent.")
    parser.add_argument("--model", type=str, default="dino_qtable_best.pt")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--start-speed", type=float, default=6.0)
    parser.add_argument("--max-frames", type=int, default=60_000,
                        help="frame cap per episode (= considered 'survived')")
    parser.add_argument("--mirror", action="store_true",
                        help="evaluate on the offline exact wayou mirror")
    parser.add_argument("--lazy", type=float, default=1.0,
                        help="greedy Q-margin before a non-nothing action is taken")
    parser.add_argument("--duck-only-bird", action="store_true",
                        help="never crouch unless the nearest obstacle is a bird")
    parser.add_argument("--recycle-episodes", type=int, default=20,
                        help="recreate the browser every N episodes; a headless "
                             "page eventually stops answering page.evaluate")
    args = parser.parse_args()

    path = Path(args.model)
    if not path.exists():
        raise SystemExit(f"No model at {path}. Run: python train.py")
    table = QTable(NUM_STATES, NUM_ACTIONS)
    table.load(path)

    url = game_url(prefer_mirror=args.mirror)
    with sync_playwright() as p:
        def open_env() -> tuple[object, FastDinoEnv]:
            browser = launch_browser(p, headless=True)
            page = new_game_page(browser, url)
            fast = FastDinoEnv(page)
            fast.set_start_speed(args.start_speed)
            fast.set_table(table.flat())
            fast.set_policy(lazy=args.lazy, duck_only_bird=args.duck_only_bird)
            return browser, fast

        browser, fast = open_env()

        results = []
        t0 = time.perf_counter()
        for i in range(args.episodes):
            if i and args.recycle_episodes > 0 and i % args.recycle_episodes == 0:
                browser.close()
                browser, fast = open_env()
            ev = fast.evaluate(args.max_frames, 1)
            results.append(ev)
            tag = "SURVIVED" if not ev["crashed"] else "crashed "
            air = 100.0 * ev["airborne"] / max(ev["frames"], 1)
            print(f"  ep {i + 1:>2}: {tag} frames={ev['frames']:>6} "
                  f"dist={ev['distance']:>7.0f} air={air:4.1f}% "
                  f"badJ={ev['unnecessaryJumps']:>4} "
                  f"badD={ev['unnecessaryDucks']:>4}")
        wall = time.perf_counter() - t0

        frames = [r["frames"] for r in results]
        survived = sum(1 for r in results if not r["crashed"])
        total_frames = sum(r["frames"] for r in results) or 1
        airborne = sum(r["airborne"] for r in results)
        duck = sum(r["duck"] for r in results)
        jumps = sum(r["jumps"] for r in results)
        ducks = sum(r["ducks"] for r in results)
        bad_jumps = sum(r["unnecessaryJumps"] for r in results)
        bad_ducks = sum(r["unnecessaryDucks"] for r in results)
        speed_drops = sum(r["speedDrops"] for r in results)

        print("\nSummary (start speed %.1f, %d episodes):" % (args.start_speed, args.episodes))
        print(f"  survived cap : {survived}/{args.episodes}")
        print(f"  median frames: {statistics.median(frames):.0f}")
        print(f"  mean frames  : {statistics.mean(frames):.0f}")
        print(f"  min frames   : {min(frames)}")
        print(f"  max frames   : {max(frames)}")
        print("  behaviour (all episodes):")
        print(f"    airborne      : {100.0 * airborne / total_frames:5.1f}% of frames")
        print(f"    ducking       : {100.0 * duck / total_frames:5.1f}% of frames")
        print(f"    jumps         : {jumps:>6} (pointless {bad_jumps}, "
              f"{100.0 * bad_jumps / max(jumps, 1):.1f}%)")
        print(f"    ducks         : {ducks:>6} (pointless {bad_ducks}, "
              f"{100.0 * bad_ducks / max(ducks, 1):.1f}%)")
        print(f"    speed-drops   : {speed_drops:>6}")
        print(f"  wall time    : {wall:.1f}s")

        browser.close()


if __name__ == "__main__":
    main()
