"""Run the trained Dino agent in the real game, ideally forever.

This is the *real-time* path: the wayou page keeps its own animation loop and
paints normally, the container expands with the game's own intro, and the
agent only dispatches Space / ArrowDown keys from a 60 Hz loop. Nothing is
sped up and no virtual clock is installed, so what you see is exactly what the
game draws.

    python play.py                     # visible, real time, runs until you stop it
    python play.py --max-frames 10000  # safety cap on decisions
    python play.py --headless          # no window
    python play.py --mirror            # play the offline exact mirror
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dino_env import LiveDinoEnv
from dino_setup import game_url, launch_browser, new_game_page
from dino_table import NUM_ACTIONS, NUM_STATES, QTable
from playwright.sync_api import sync_playwright

MODEL_PATH = Path("dino_qtable_best.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the trained Dino agent.")
    parser.add_argument("--model", type=str, default=str(MODEL_PATH))
    parser.add_argument("--headless", action="store_true",
                        help="run without a visible window")
    parser.add_argument("--turbo", action="store_true",
                        help="poll as fast as possible (the game still runs in "
                             "real time; this only reduces reaction latency)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="safety cap on decisions (0 = unlimited)")
    parser.add_argument("--start-speed", type=float, default=6.0,
                        help="episode start speed (game default is 6.0)")
    parser.add_argument("--lazy", type=float, default=1.0,
                        help="greedy Q-margin before a non-nothing action is taken")
    parser.add_argument("--duck-only-bird", action="store_true",
                        help="never crouch unless the nearest obstacle is a bird")
    parser.add_argument("--mirror", action="store_true",
                        help="play the offline exact wayou mirror")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"No trained model at {model_path}. Run: python train.py")
        sys.exit(1)

    table = QTable(NUM_STATES, NUM_ACTIONS)
    table.load(model_path)

    url = game_url(prefer_mirror=args.mirror)
    with sync_playwright() as p:
        browser = launch_browser(p, headless=args.headless)
        page = new_game_page(browser, url)
        live = LiveDinoEnv(page)
        live.set_table(table.flat())
        live.set_policy(lazy=args.lazy, duck_only_bird=args.duck_only_bird)
        live.start()
        page.evaluate("(s) => { window.Runner.instance_.currentSpeed = s; }",
                      float(args.start_speed))

        if not args.headless:
            page.bring_to_front()

        target_frame_s = 1.0 / 60.0
        total_ticks = 0
        episode_ticks = 0
        episode_start = time.perf_counter()
        best = 0.0

        print("Dino is running in the real game. Press Ctrl+C to stop.")
        try:
            while True:
                t_loop = time.perf_counter()
                res = live.tick()
                total_ticks += 1
                episode_ticks += 1
                if res["distance"] > best:
                    best = res["distance"]

                if res["crashed"]:
                    wall = time.perf_counter() - episode_start
                    air = 100.0 * res["airborneTicks"] / max(res["ticks"], 1)
                    print(f"  crashed at distance {res['distance']:.0f} "
                          f"after {res['ticks']} ticks "
                          f"({res['ticks'] / 60:.1f} game-s, {wall:.1f} wall-s, "
                          f"air {air:.1f}%, pointless jumps {res['unnecessaryJumps']}, "
                          f"pointless ducks {res['unnecessaryDucks']})")
                    live.reset()
                    page.evaluate("(s) => { window.Runner.instance_.currentSpeed = s; }",
                                  float(args.start_speed))
                    episode_ticks = 0
                    episode_start = time.perf_counter()

                if episode_ticks % 600 == 0 and episode_ticks > 0:
                    print(f"  distance {res['distance']:.0f}  "
                          f"speed {res['speed']:.1f}  ticks {total_ticks}")

                if args.max_frames and total_ticks >= args.max_frames:
                    print(f"Reached tick cap ({args.max_frames}).")
                    break

                if not args.turbo:
                    rest = target_frame_s - (time.perf_counter() - t_loop)
                    if rest > 0:
                        time.sleep(rest)
        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            print(f"Best distance this session: {best:.0f}")
            browser.close()


if __name__ == "__main__":
    main()
