"""Measure standalone file startup and point picking in offline headless Chromium."""

import argparse
import os
import shutil
import sys
from pathlib import Path
from statistics import median

from playwright.sync_api import sync_playwright

from sembleverse.storage import checksum, write_json


def measure(browser, path, current):
    page = browser.new_page(viewport={"width": 1440, "height": 900}, offline=True)
    # Timestamp the readiness transitions in the page so host-side selector polling
    # and Playwright's backoff intervals never enter the results.
    page.add_init_script(
        """(() => {
        let started = false, previousLoader = false;
        const clock = window.benchClock = {};
        const observer = new MutationObserver(() => {
          if (!document.body) return;
          const loading = document.getElementById('loading');
          const state = document.body.dataset;
          const legacy = previousLoader && !loading;
          if (!started && (state.map || legacy)) {
            started = true;
            requestAnimationFrame(() => {clock.frame = performance.now()});
          }
          if (state.indexed || legacy) {
            clock.indexed = performance.now();
            observer.disconnect();
          }
          previousLoader = !!loading;
        });
        observer.observe(document, {subtree:true, childList:true, attributes:true,
          attributeFilter:['data-map', 'data-indexed']});
        })()"""
    )
    page.goto(path.resolve().as_uri(), wait_until="domcontentloaded")
    clock = page.evaluate(
        """() => new Promise((resolve, reject) => {
          const poll = () => {
            const clock = window.benchClock;
            if (clock.frame && clock.indexed) resolve(clock);
            else if (performance.now() > 20000) reject(new Error("Viewer did not open"));
            else requestAnimationFrame(poll);
          };
          poll();
        })"""
    )
    # Sample points across the map viewport. Time the geometric hit test only,
    # excluding synthetic browser input delivery and the cost of painting a tooltip.
    us = page.evaluate(
        """(current) => {
        const c = document.getElementById(current ? 'stars' : 'map');
        const rect = c.getBoundingClientRect();
        let hits = 0;
        const test = current ? (x,y) => map.pick(x,y,5) :
            (x,y) => pointAt(x+rect.left,y+rect.top);
        const run = n => {
          const start = performance.now();
          for (let i=0; i<n; i++) {
            const x = rect.width * ((i*271)%997)/997;
            const y = rect.height * ((i*89)%509)/509;
            if (test(x,y)>=0) hits++;
          }
          return (performance.now()-start)*1000/n;
        };
        run(50);
        return run(1000);
    }""",
        current,
    )
    page.close()
    return {
        "first_map_ms": clock["frame"],
        "text_index_ms": clock["indexed"],
        "pick_us": us,
    }


def screenshots(browser, html, folder):
    """Capture real page states after the timed runs, without a network or server."""
    folder.mkdir(exist_ok=True, parents=True)
    page = browser.new_page(
        viewport={"width": 1440, "height": 900}, offline=True, reduced_motion="reduce"
    )
    page.goto(html.resolve().as_uri())
    page.wait_for_selector("body[data-indexed]", state="attached")

    def capture(name):
        page.mouse.move(0, 0)
        page.wait_for_function("() => !map.frame")
        page.screenshot(path=folder / f"{name}.png", animations="disabled")

    capture("atlas")
    page.locator("#projection").click()
    capture("pacmap")
    page.locator("#atlas").click()
    page.locator(".topic-row").first.click()
    capture("topic")
    page.locator("#query").fill("duckdb")
    page.wait_for_function("() => !pending")
    if page.locator(".link-row").count():
        page.locator(".link-row").first.click()
        capture("reading")
    page.close()

    phone = browser.new_page(
        viewport={"width": 390, "height": 844},
        device_scale_factor=3,
        has_touch=True,
        is_mobile=True,
        offline=True,
        reduced_motion="reduce",
    )
    phone.goto(html.resolve().as_uri())
    phone.wait_for_function("() => document.body.dataset.indexed && !map.frame")
    phone.screenshot(path=folder / "phone.png", scale="css", animations="disabled")
    phone.locator("#query").tap()
    phone.locator("#query").fill("duckdb")
    phone.wait_for_function("() => !pending && !map.frame")
    if phone.locator(".link-row").count():
        phone.screenshot(
            path=folder / "phone-search.png", scale="css", animations="disabled"
        )
    phone.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, default=Path("explore.html"))
    parser.add_argument("--out", type=Path, default=Path("data/bench/browser"))
    parser.add_argument(
        "--screenshots", type=Path, help="Save viewer screenshots to this folder"
    )
    parser.add_argument(
        "--baseline", type=Path, help="Original standalone viewer from benchmarks.build"
    )
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cases = {"atlas": args.html}
    if args.runs < 1:
        parser.error("--runs needs a positive number")
    if args.baseline:
        cases["legacy"] = args.baseline
    if sys.platform == "linux":
        os.environ["TMPDIR"] = f"/proc/{os.getpid()}/cwd/.local/tmp"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=shutil.which("chromium"),
            args=["--enable-unsafe-swiftshader"],
        )
        report = {"chromium": browser.version, "runs": args.runs}
        timings = {case: [] for case in cases}
        for run in range(args.runs):
            order = list(cases) if run % 2 == 0 else list(reversed(cases))
            for name in order:
                row = measure(browser, cases[name], name == "atlas")
                timings[name].append(row)
                print(name, row, flush=True)
        for name, rows in timings.items():
            report[name] = {
                "bytes": cases[name].stat().st_size,
                "html_sha256": checksum(cases[name]),
                **{key: median(row[key] for row in rows) for key in rows[0]},
            }
        if args.screenshots:
            screenshots(browser, args.html, args.screenshots)
        browser.close()
        write_json(args.out / "browser.json", report)
        print(report)


if __name__ == "__main__":
    main()
