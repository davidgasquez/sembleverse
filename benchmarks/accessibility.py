"""Audit real viewer states with a local copy of axe-core. No server is used."""

import argparse
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from benchmarks.viewer import ROOT, launch
from sembleverse.storage import checksum, write_json

AUDIT = """async () => {
    const {violations, passes, incomplete} = await axe.run(document, {runOnly: {
        type: 'tag',
        values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice']
    }});
    const issues = results => results.map(rule => ({
        rule: rule.id, targets: rule.nodes.map(n => n.target)
    }));
    return {passes: passes.length, violations: issues(violations), review: issues(incomplete)};
}"""


def states(page, phone, query):
    yield "overview"
    if phone:
        page.locator("#fold").click()
        yield "topics"
    page.locator("#query").fill(query)
    page.wait_for_function("() => !pending")
    first = page.locator(".link-row").first
    first.wait_for()
    yield "search"
    first.click()
    yield "card"
    page.locator(".save").click()
    page.locator("#saved").click()
    yield "saved"
    page.locator("#info").click()
    yield "help"


def audit(browser, options, phone):
    page = browser.new_page(
        offline=True,
        viewport={"width": 390, "height": 844}
        if phone
        else {"width": 1440, "height": 900},
        reduced_motion="reduce",
        has_touch=phone,
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.goto(options.html.resolve().as_uri())
        page.wait_for_function("() => document.body.dataset.indexed && !map.frame")
        page.evaluate(options.axe.read_text() + "\n;true")
        result = {}
        for state in states(page, phone, options.query):
            page.wait_for_function("() => !map.frame")
            result[state] = page.evaluate(AUDIT)
        if errors:
            raise RuntimeError(errors)
        return result
    finally:
        page.context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axe", required=True, type=Path, help="Local axe.min.js")
    parser.add_argument("--html", type=Path, default=Path("explore.html"))
    parser.add_argument(
        "--query", default="duckdb", help="Query with at least one result"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/bench/accessibility.json")
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=("chromium", "firefox", "webkit"),
        default=["chromium"],
    )
    options = parser.parse_args()
    if sys.platform == "linux" and (ROOT / ".local/tmp").is_dir():
        os.environ["TMPDIR"] = f"/proc/{os.getpid()}/cwd/.local/tmp"
    report = {
        "html_sha256": checksum(options.html),
        "axe_sha256": checksum(options.axe),
    }
    failed = False
    with sync_playwright() as pw:
        for name in options.engines:
            browser = launch(pw, name)
            report[name] = {"version": browser.version}
            for viewport in ("desktop", "phone"):
                results = audit(browser, options, viewport == "phone")
                report[name][viewport] = results
                for state, checks in results.items():
                    violations = [row["rule"] for row in checks["violations"]]
                    failed |= bool(violations)
                    print(
                        name,
                        viewport,
                        state,
                        violations or "pass",
                        len(checks["review"]),
                        "to review",
                    )
            browser.close()
    write_json(options.out, report)
    if failed:
        sys.exit(f"Accessibility violations found. See {options.out}")


if __name__ == "__main__":
    main()
