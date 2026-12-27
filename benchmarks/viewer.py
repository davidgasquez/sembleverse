"""Profile the saved, standalone file in fresh offline browser contexts."""

import argparse
import os
import shutil
import sys
from math import ceil
from pathlib import Path
from statistics import median

from playwright.sync_api import sync_playwright

from sembleverse.storage import checksum, write_json

ROOT = Path(__file__).resolve().parents[1]
# Rasterization, composition and worker messages can all delay the next frame.
# Collect frame intervals on the page to exclude browser protocol overhead.
CLOCK = """(() => {
  const b = window.bench = {previous:0, gap:0, gpu:false};
  if (SLOW_PHONE) {
    Object.defineProperty(navigator, 'deviceMemory', {value:2});
    Object.defineProperty(navigator, 'hardwareConcurrency', {value:4});
  }
  if (RESTRICTED) {
    for (const name of ['Worker','DecompressionStream','ResizeObserver']) {
      Object.defineProperty(window, name, {value:undefined,configurable:true});
    }
    Uint8Array.fromBase64 = undefined;
  }
  const get = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function(type, ...args) {
    if (type.includes('webgl') && FORCE_CANVAS) return null;
    const context = get.call(this, type, ...args);
    if (this.id === 'stars' && type.includes('webgl') && context) b.gpu = true;
    return context;
  };
  const sample = () => {
    const t = performance.now();
    if (b.previous) b.gap = Math.max(b.gap, t - b.previous);
    if (b.map) b.previous = t;
    if (!b.index) requestAnimationFrame(sample);
  };
  requestAnimationFrame(sample);
  const observer = new MutationObserver(() => {
    const state = document.body && document.body.dataset;
    if (!state) return;
    if (!b.started && state.map) {
      b.started = true;
      requestAnimationFrame(() => { b.previous = b.map = performance.now(); });
    }
    if (state.indexed) {
      b.index = performance.now();
      if (b.previous) b.gap = Math.max(b.gap, b.index - b.previous);
      observer.disconnect();
    }
  });
  observer.observe(document, {subtree:true, attributes:true, attributeFilter:['data-map','data-indexed']});
})()"""
MOTION = """async frames => {
  const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
  const sample = async (z, amplitude, pan) => {
    const anchor = map.nodes[map.leaf[Math.floor(map.count/3)]];
    const set = t => map.move(
      anchor.x * pan + Math.sin(t) * map.whole.w * .068 / z,
      anchor.y * pan + Math.cos(t) * map.whole.h * .06 / z,
      z * (1 + amplitude * Math.sin(t)), false
    );
    set(0);
    await frame();
    const gaps = [];
    let last = await frame();
    for (let i=1; i<=frames; i++) {
      set(i * 2 * Math.PI / frames);
      const now = await frame();
      gaps.push(now - last);
      last = now;
    }
    return gaps;
  };
  const overview = await sample(1.25, .18, 0);
  const intermediate = await sample(4, .18, 1);
  map.project(1);
  const deep = await sample(29, .20, 1);
  map.project(0);
  map.fit(false);
  await frame();
  return {overview, intermediate, deep};
}"""
QUERIES = """async queries => {
  const times = [];
  for (const q of queries) {
    const start = performance.now();
    input.value = q;
    input.dispatchEvent(new Event('input'));
    await new Promise((resolve,reject) => {
      const check = () => {
        if (!pending) resolve();
        else if (performance.now() - start > 10000) reject(new Error('Search timed out'));
        else requestAnimationFrame(check);
      };
      requestAnimationFrame(check);
    });
    times.push(performance.now() - start);
  }
  return times;
}"""


def launch(pw, engine):
    if engine == "chromium":
        return pw.chromium.launch(
            executable_path=shutil.which("chromium"),
            args=["--enable-unsafe-swiftshader", "--disable-dev-shm-usage"],
        )
    return getattr(pw, engine).launch()


def measure(browser, engine, path, mode, frames, *, baseline=False):
    slow = mode == "slow-phone"
    mobile = mode == "phone" or slow
    page = browser.new_page(
        viewport={"width": 390 if mobile else 1440, "height": 844 if mobile else 900},
        device_scale_factor=3 if mobile else 1,
        has_touch=mobile,
        offline=True,
        reduced_motion="reduce",
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            errors.append(r.url) if r.url.startswith(("http:", "https:")) else None
        ),
    )
    if slow:
        cdp = page.context.new_cdp_session(page)
        cdp.send("Emulation.setCPUThrottlingRate", {"rate": 4})
    page.add_init_script(
        CLOCK.replace("SLOW_PHONE", str(slow).lower())
        .replace("FORCE_CANVAS", str(slow or mode in ("canvas", "restricted")).lower())
        .replace("RESTRICTED", str(mode == "restricted").lower())
    )
    page.goto(path.resolve().as_uri(), wait_until="domcontentloaded")
    try:
        page.wait_for_function(
            """() => (bench.map && bench.index) ||
              document.querySelector('#loading').textContent.startsWith('Could not')""",
            timeout=30000,
        )
        clock = page.evaluate("bench")
        if not clock.get("index"):
            if not baseline:
                raise RuntimeError(page.locator("#loading").text_content())
            return "load_failed", {}
        if mode == "restricted" and not page.evaluate(
            "() => rows.partitions.every(p => !!p.local)"
        ):
            raise RuntimeError("The page did not use the inline index")
        nav = page.evaluate(MOTION, frames)
        search = page.evaluate(
            QUERIES, ["duckdb", "machine learning", "climate", "ai", "github"]
        )
        row = {
            "map_ms": clock["map"],
            "index_ms": clock["index"],
            "loading_max_gap_ms": clock["gap"],
            "search_ms": median(search),
        }
        for which, samples in nav.items():
            row[f"{which}_fps"] = 1000 * frames / sum(samples)
            row[f"{which}_p95_ms"] = sorted(samples)[ceil(frames * 0.95) - 1]
        if engine == "chromium":
            # Main isolate only. Do not equate this with the browser's RSS.
            cdp = page.context.new_cdp_session(page)
            cdp.send("HeapProfiler.collectGarbage")
            mem = cdp.send("Runtime.getHeapUsage")
            row["main_js_mib"] = (mem["usedSize"] + mem["backingStorageSize"]) / 1048576
        if errors:
            raise RuntimeError(errors)
        return page.evaluate("document.body.dataset.renderer") or (
            "webgl" if clock["gpu"] else "canvas"
        ), row
    except Exception:
        print(
            errors, page.locator("#loading").text_content(timeout=2000), file=sys.stderr
        )
        raise
    finally:
        page.context.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, default=Path("explore.html"))
    parser.add_argument("--before", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/bench/viewer.json"))
    parser.add_argument(
        "--engines", nargs="+", default=["chromium", "firefox", "webkit"]
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("desktop", "phone", "canvas", "restricted", "slow-phone"),
        default=["desktop", "phone", "canvas"],
        help="slow-phone uses a 4× CPU slowdown and Canvas in Chromium only",
    )
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1 or args.frames < 2:
        parser.error("Use one or more runs and at least two frames")
    if sys.platform == "linux" and (ROOT / ".local/tmp").is_dir():
        os.environ["TMPDIR"] = f"/proc/{os.getpid()}/cwd/.local/tmp"
    paths = {"after": args.html}
    if args.before:
        paths = {"before": args.before, **paths}
    report = {
        "runs": args.runs,
        "frames": args.frames,
        "files": {
            k: {"sha256": checksum(f), "bytes": f.stat().st_size}
            for k, f in paths.items()
        },
        "engines": {},
    }
    with sync_playwright() as pw:
        for engine in args.engines:
            browser = launch(pw, engine)
            res = report["engines"][engine] = {"version": browser.version}
            for mode in args.modes:
                if mode == "slow-phone" and engine != "chromium":
                    continue
                samples = {k: [] for k in paths}
                for n in range(args.runs):
                    for key in list(paths)[:: (-1 if n % 2 else 1)]:
                        renderer, row = measure(
                            browser,
                            engine,
                            paths[key],
                            mode,
                            args.frames,
                            baseline=key == "before",
                        )
                        print(
                            engine,
                            mode,
                            key,
                            n,
                            renderer,
                            {k: round(v, 1) for k, v in row.items()},
                            flush=True,
                        )
                        if samples[key] and samples[key][0].keys() != row.keys():
                            raise RuntimeError("Inconsistent load failure across runs")
                        samples[key].append(row)
                        res.setdefault(mode, {})[key] = {
                            **(
                                {"renderer": renderer}
                                if row
                                else {"status": "load_failed"}
                            ),
                            **{
                                k: round(median(r[k] for r in samples[key]), 1)
                                for k in row
                            },
                        }
                write_json(args.out, report)
            browser.close()


if __name__ == "__main__":
    main()
