"""Performance check: throughput of the batched in-page rollout.

This is the honest measurement that decides whether a one-minute budget is
realistic. It uses an all-zero Q table (inference only) and reports frames/sec
and the resulting wall time for a fixed frame budget.

    python bench.py            # live wayou.github.io page
    python bench.py --mirror   # offline exact wayou mirror (CI)
"""

from __future__ import annotations

import argparse
import time

from dino_env import FastDinoEnv
from dino_setup import game_url, launch_browser, new_game_page
from dino_table import NUM_ACTIONS, NUM_STATES, QTable
from playwright.sync_api import sync_playwright

FRAMES = 200_000  # one real-time minute is 3600 frames; we want orders more


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mirror", action="store_true",
                        help="use the offline exact wayou mirror")
    args = parser.parse_args()

    url = game_url(prefer_mirror=args.mirror)
    with sync_playwright() as p:
        browser = launch_browser(p, headless=True)
        page = new_game_page(browser, url)
        fast = FastDinoEnv(page)
        fast.set_table(QTable(NUM_STATES, NUM_ACTIONS).flat())
        fast.set_start_speed(6.0)

        # warm up
        fast.rollout([4] * 500, 0.5)

        t0 = time.perf_counter()
        out = fast.rollout([4] * FRAMES, epsilon=0.3)
        wall = time.perf_counter() - t0

        print(f"frames       : {out['frames']:,}")
        print(f"decisions    : {out['decisions']:,}")
        print(f"episodes     : {out['episodes']:,}")
        print(f"wall seconds : {wall:.2f}")
        print(f"frames/sec   : {out['frames'] / wall:,.0f}")
        print(f"frames/min   : {out['frames'] / wall * 60:,.0f}")
        print(f"best distance: {out['best']:.0f}")
        print(f"airborne     : {100.0 * out['airborne'] / max(out['frames'], 1):.1f}%")

        browser.close()


if __name__ == "__main__":
    main()
