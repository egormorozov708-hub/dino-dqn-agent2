"""Browser setup and game URL selection.

The agent plays the *real* ``wayou/t-rex-runner`` page by default:

    https://wayou.github.io/t-rex-runner/

Tests, CI and offline runs use the exact local mirror checked in under
``vendor/wayou`` (same upstream commit, unmodified sources). Nothing here
serves, patches or re-implements the game: the page stays the game's own page,
and the agent only talks to it through synthetic keyboard events.

``chrome://dino`` cannot be automated: Playwright refuses to navigate to
``chrome://`` URLs and extensions cannot inject scripts there. Use it only for
a manual side-by-side comparison.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
VENDOR_DIR = PROJECT_ROOT / "vendor" / "wayou"
LIVE_URL = "https://wayou.github.io/t-rex-runner/"
MIRROR_INDEX = VENDOR_DIR / "index.html"

DEFAULT_VIEWPORT = {"width": 800, "height": 600}


def mirror_url() -> str:
    """Return the ``file://`` URL of the checked-in wayou mirror."""
    if not MIRROR_INDEX.exists():
        raise RuntimeError(
            f"Local wayou mirror is missing: {MIRROR_INDEX}. "
            "Restore the vendor/wayou directory or pass the live URL."
        )
    return MIRROR_INDEX.as_uri()


def game_url(prefer_mirror: bool = False) -> str:
    """Choose the game URL.

    Priority: ``DINO_URL`` environment variable, then the local mirror when
    ``prefer_mirror`` is true, otherwise the live wayou page.
    """
    override = os.environ.get("DINO_URL")
    if override:
        return override
    return mirror_url() if prefer_mirror else LIVE_URL


def launch_browser(playwright, headless: bool = True):
    """Launch a Chrome-family browser that can run the Dino game.

    Prefers the system Google Chrome (what the project was developed against)
    and falls back to Playwright's bundled Chromium, which is what CI installs.
    """
    args = [
        "--disable-gpu",
        "--disable-extensions",
        "--mute-audio",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    if os.name != "nt":
        args.append("--no-sandbox")

    try:
        return playwright.chromium.launch(
            channel="chrome", headless=headless, args=args
        )
    except Exception:
        return playwright.chromium.launch(headless=headless, args=args)


def new_game_page(browser, url: str, width: int = 800, height: int = 600):
    """Open the game page and wait until ``Runner.instance_`` is ready."""
    page = browser.new_page(
        viewport={"width": width, "height": height}
    )
    # Every Playwright call (including ``page.evaluate``) gets a default
    # timeout. Without it a non-terminating in-page loop would hang the caller
    # forever; with it we fail loudly instead of deadlocking.
    page.set_default_timeout(120000)
    page.goto(url, wait_until="load", timeout=30000)
    page.wait_for_function(
        "() => window.Runner && window.Runner.instance_ "
        "&& window.Runner.instance_.horizon && window.Runner.instance_.tRex",
        timeout=30000,
    )
    return page
