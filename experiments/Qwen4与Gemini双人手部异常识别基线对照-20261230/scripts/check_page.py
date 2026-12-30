"""Browser smoke test for a locally built, private HTML report."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def check_page(path, snap=None):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1420, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("requestfailed", lambda req: errors.append(req.url))
        page.on(
            "request",
            lambda req: (
                errors.append(req.url) if not req.url.startswith("file:") else None
            ),
        )
        page.goto(path.resolve().as_uri())

        def ready(n):
            page.wait_for_function(
                """n=>{const imgs=[...document.querySelectorAll('#gallery img')];
            return imgs.length===n && imgs.every(i=>i.complete&&i.naturalWidth>0)}""",
                arg=n,
            )

        ready(4)
        assert page.locator("#position").inner_text() == "1 / 8"
        assert "extra_hand" in page.locator("#results").inner_text()
        page.locator("#gallery img").last.click()
        assert page.locator("dialog").is_visible()
        page.keyboard.press("Escape")
        page.locator("#next").click()
        ready(4)
        assert page.locator("#title").inner_text() == "最新组/C02"
        for mode, expected in [
            ("bad", 7),
            ("gap", 22),
            ("body", 15),
            ("roi", 160),
            ("all", 320),
        ]:
            page.select_option("#mode", mode)
            ready(4)
            assert page.locator("#case option").count() == expected
        page.select_option("#case", "224")
        ready(3)
        assert "原配对记录缺少 GT" in page.locator("#gallery").inner_text()
        assert "Gemini" not in page.locator("#results").inner_text()
        page.select_option("#mode", "extra")
        assert not page.locator("#stage").is_visible()
        page.select_option("#mode", "bad")
        ready(4)
        page.select_option("#case", "4")
        ready(4)
        assert page.locator("#title").inner_text() == "Task_002/C02"
        assert page.locator("#tabs button[aria-pressed=true]").inner_text() == "P2 左手"
        assert "高思考" in page.locator("#results").inner_text()
        assert page.locator("#results article").count() == 8
        assert "缺指" in page.locator("#crop").inner_text()
        if snap:
            if snap.exists():
                raise FileExistsError(snap)
            page.screenshot(path=str(snap), full_page=True)
        page.locator("#tabs button").first.click()
        assert page.locator("#tabs button[aria-pressed=true]").inner_text() == "P1 左手"
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        browser.close()
        assert not errors, errors
        print(
            "PASS: recent, zoom, filters, missing GT, four slots, high, mobile, no network"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--snap", type=Path)
    args = p.parse_args()
    check_page(args.report, args.snap)
