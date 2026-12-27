"""Exercise the actual self-contained file, no web server or remote requests."""

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from playwright.sync_api import expect, sync_playwright

from sembleverse import publish, records, site, storage, topics

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    directory = tmp_path_factory.mktemp("html")
    links = []
    names = [
        "Sunrise café",
        "Wind farm plans",
        "Deep sky",
        "An <img src=x onerror=alert()> </script>",
    ]
    for i in range(120):
        host = f"source{i}.test" if 9 <= i <= 16 else "example.org"
        url = f"https://{host}/{i}" if i != 3 else "javascript:alert(123)"
        title = names[i] if i < len(names) else f"Reading about the world {i}"
        description = "Example description"
        if i >= 90:
            host = f"{i}.net"
            url = f"https://{host}/{i}"
            title = description = ""
        links.append(
            records.Link(
                url,
                title,
                description,
                host,
                "book" if i % 2 else "article",
                i,
                2,
            )
        )
    n = len(links)
    indices = np.arange(n)
    # The last branch has a single leaf of untitled links on different hosts.
    hierarchy = np.column_stack(
        [indices // 60, indices // 30, np.minimum(indices // 15, 6)]
    )
    vectors = np.random.default_rng(42).normal(size=(n, 8)).astype("f")
    tree = topics.tree(links, records.texts(links), vectors, hierarchy)
    for i, node in enumerate(tree):
        if not node.get("address_label"):
            node["label"] = f"Subject {i}"
    tree[0]["label"] = "Subject of international institutions"
    points = np.column_stack(
        [indices % 15 + 30 * (indices // 60), indices // 15]
    ).astype("f")
    neighbors = (indices[:, None] + np.arange(1, 25)) % n
    info = {"model": "fast", "labels": "terms", "guided": False, "projection": "pacmap"}
    publish.pack(
        directory, links, tree, hierarchy, points, points[:, ::-1], neighbors, info
    )
    page = directory / "demo.html"
    publish.render(directory, page, ROOT / "explore.template.html")
    assert b"onerror=alert" not in page.read_bytes()
    return page


@pytest.fixture(
    scope="module", params=os.environ.get("SEMBLE_BROWSERS", "chromium").split(",")
)
def browser_api(request):
    # The Linux process singleton socket has a short path limit. /proc points
    # straight back at this checkout even in a deeply nested scratch directory.
    old = os.environ.get("TMPDIR")
    if sys.platform == "linux" and (ROOT / ".local/tmp").is_dir():
        os.environ["TMPDIR"] = f"/proc/{os.getpid()}/cwd/.local/tmp"
    try:
        with sync_playwright() as pw:
            yield getattr(pw, request.param)
    finally:
        if old is not None:
            os.environ["TMPDIR"] = old
        else:
            os.environ.pop("TMPDIR", None)


@pytest.fixture()
def viewer(browser_api, request):
    mode = getattr(request, "param", "desktop")
    engine = browser_api.name
    options = {}
    if engine == "chromium":
        options = {
            "executable_path": shutil.which("chromium"),
            "args": ["--enable-unsafe-swiftshader", "--disable-dev-shm-usage"],
        }
    if (
        not options.get("executable_path")
        and not Path(browser_api.executable_path).exists()
    ):
        pytest.skip(
            f"Install {engine} with ./run dev python -m playwright install {engine}"
        )
    browser = browser_api.launch(**options)
    mobile = mode == "mobile"
    page = browser.new_page(
        viewport={"width": 390 if mobile else 1366, "height": 844 if mobile else 850},
        has_touch=mobile,
        device_scale_factor=3 if mobile else 1,
        # Firefox supports touch and pixel density but has no is_mobile mode.
        is_mobile=True if mobile and engine != "firefox" else None,
        java_script_enabled=mode != "noscript",
        offline=True,
        reduced_motion="reduce",
    )
    if mode == "fallback":
        page.add_init_script("""(() => {
            Uint8Array.fromBase64 = undefined;
            const get = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function(type,...rest) {
                return type.includes("webgl") ? null : get.call(this, type,...rest);
            };
        })()""")
    page.set_default_timeout(10000)
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            requests.append(r.url) if r.url.startswith(("http:", "https:")) else None
        ),
    )
    yield page
    browser.close()
    assert not errors, errors
    assert not requests, requests


def visit(page, file):
    page.goto(file.resolve().as_uri())
    page.wait_for_selector("body[data-ready]", state="attached")
    expect(page.locator("#loading")).to_be_hidden()


def test_public_viewer_omits_actions_for_withheld_addresses(viewer, demo, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    files = []
    for name in (publish.SCENE, publish.ROWS):
        shutil.copyfile(demo.parent / name, cache / name)
        files.append(storage.checksum(cache / name))
    storage.write_json(
        tmp_path / "manifest.json", {"count": 120, "files": ["", "", *files]}
    )
    page = tmp_path / "site" / "index.html"
    site.prepare(tmp_path, page)
    visit(viewer, page)
    viewer.locator("#query").fill("Address withheld")
    row = viewer.locator(".result-row").filter(has_text="Address withheld").first
    expect(row).to_be_visible()
    expect(row.locator(".quick-save")).to_have_count(0)
    row.locator(".link-row").click()
    expect(viewer.locator(".detail h2")).to_have_text("Address withheld")
    expect(viewer.locator(".detail .open-link, .detail .save")).to_have_count(0)
    expect(viewer.locator(".link-row")).to_have_count(8)
    viewer.locator(".link-row").first.click()
    expect(viewer.locator(".detail a.open-link")).to_be_visible()


def test_nightly_permalink_survives_reordering_and_removal(viewer, demo, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    files = []
    for name in (publish.SCENE, publish.ROWS):
        shutil.copyfile(demo.parent / name, cache / name)
        files.append(storage.checksum(cache / name))
    storage.write_json(
        tmp_path / "manifest.json",
        {"count": 120, "files": ["", "", *files], "sha256": "demo"},
    )
    old = tmp_path / "original.html"
    cards = publish._block(
        [["Wind", "https://example.org/1"], ["Gone", "https://gone.test/"]]
    )
    old.write_bytes(b'<data hidden class="records" value="' + cards + b'"></data>')
    site.bundle(tmp_path, tmp_path / "pages", original=old)
    page = (tmp_path / "pages/index.html").as_uri()
    viewer.goto(page + "#link=0")
    expect(viewer.locator(".detail h2")).to_have_text("Wind farm plans")
    viewer.locator(".link-row").first.click()
    title = viewer.locator(".detail h2").inner_text()
    assert "link=u" in viewer.url
    viewer.reload()
    expect(viewer.locator(".detail h2")).to_have_text(title)
    viewer.goto(page + "#link=1")
    expect(viewer.locator("#notice")).to_contain_text("no longer in the map")
    expect(viewer.locator(".detail")).to_have_count(0)


@pytest.mark.parametrize("viewer", ["desktop", "mobile"], indirect=True)
def test_long_subjects_wrap_and_preview_their_children(viewer, demo):
    p = viewer
    visit(p, demo)
    if p.locator("#fold").is_visible():
        p.locator("#fold").tap()
    row = p.locator(".topic-row").filter(has_text="international institutions")
    expect(row).to_have_attribute("aria-description", "Subject 2 · Subject 3")
    assert row.locator(".row-title").evaluate(
        """el => el.scrollWidth <= el.clientWidth && el.scrollHeight <= el.clientHeight &&
        el.clientHeight <= el.closest('button').clientHeight"""
    )
    row.click()
    expect(p.locator(".branch h2")).to_have_text(
        "Subject of international institutions"
    )


def test_keyboard_search_back_and_safety(viewer, demo):
    p = viewer
    visit(p, demo)
    expect(p.locator(".topic-row")).to_have_count(2)
    p.keyboard.press("/")
    expect(p.locator("#query")).to_be_focused()
    p.keyboard.type("sunrise cafe")
    expect(p.locator(".link-row")).to_have_count(1)
    p.get_by_role("button", name="Related", exact=True).click()
    expect(p.locator(".link-row")).to_have_count(8)
    expect(p.locator("#content")).not_to_contain_text("Sunrise café")
    p.get_by_role("button", name="Matches", exact=True).click()
    p.locator("#query").focus()
    p.keyboard.press("ArrowDown")
    p.keyboard.press("Enter")
    expect(p.locator(".detail h2")).to_have_text("Sunrise café")
    expect(p.locator("a.open-link")).to_have_attribute("href", "https://example.org/0")
    expect(p.locator(".link-row")).to_have_count(8)
    p.locator(".save").click()
    p.locator(".link-row").first.click()
    expect(p.locator(".detail h2")).to_have_text("Wind farm plans")
    p.keyboard.press("Escape")
    expect(p.locator(".detail h2")).to_have_text("Sunrise café")
    p.locator("#saved").click()
    expect(p.locator(".link-row")).to_have_count(1)
    p.locator("#brand").click()
    p.locator("#query").fill("onerror")
    p.locator(".link-row").first.click()
    expect(p.locator(".detail h2")).to_contain_text("</script>")
    expect(p.locator(".detail img")).to_have_count(0)
    expect(p.locator("a.open-link")).to_have_count(0)
    expect(p.locator(".open-link")).to_have_text("Invalid address")
    p.keyboard.press("?")
    expect(p.locator("#about")).to_be_visible()
    p.keyboard.press("Escape")
    expect(p.locator("#about")).to_be_hidden()


def test_link_diversity_is_optional_and_bookmarkable(viewer, demo):
    p = viewer
    p.goto(demo.resolve().as_uri() + "#link=0")
    all_sites = p.get_by_role("button", name="Other sites", exact=True)
    expect(all_sites).to_be_visible()
    assert p.evaluate("() => map.related") == list(range(1, 9))
    all_sites.click()
    expect(all_sites).to_have_attribute("aria-pressed", "true")
    assert p.evaluate("() => map.related") == list(range(9, 17))
    assert "sites=1" in p.url
    p.reload()
    expect(all_sites).to_have_attribute("aria-pressed", "true")
    expect(p.locator(".link-row .host")).to_have_text(
        [f"source{i}.test" for i in range(9, 17)]
    )
    p.locator(".link-row").first.click()
    p.keyboard.press("Escape")
    expect(all_sites).to_have_attribute("aria-pressed", "true")
    p.get_by_role("button", name="Closest", exact=True).click()
    assert p.evaluate("() => map.related") == list(range(1, 9))
    assert "sites=1" not in p.url


def test_sparse_topic_and_single_child_navigation(viewer, demo):
    p = viewer
    p.goto(demo.resolve().as_uri() + "#topic=5")
    expect(p.locator(".branch h2")).to_have_text(".net sites")
    expect(p.locator(".branch")).to_contain_text(
        "30 of 30 links have no title or description"
    )
    expect(p.locator(".branch")).to_contain_text("URL patterns")
    expect(p.locator(".topic-row")).to_have_count(0)
    p.keyboard.press("Escape")
    expect(p.locator(".branch h2")).to_have_text("Subject 1")
    p.locator(".topic-row").filter(has_text=".net sites").click()
    expect(p.locator(".branch h2")).to_have_text(".net sites")
    p.go_back()
    expect(p.locator(".branch h2")).to_have_text("Subject 1")


@pytest.mark.parametrize("viewer", ["desktop", "fallback"], indirect=True)
def test_zoom_click_filter_and_history(viewer, demo):
    p = viewer
    visit(p, demo)
    p.locator("#collapse").click()
    expect(p.locator("#panel")).to_be_hidden()
    p.keyboard.press("b")
    expect(p.locator("#panel")).to_be_visible()
    p.locator("#kind").select_option("book")
    expect(p.locator(".all-topics .total")).to_have_text("60")
    p.locator(".map-label").first.click()
    expect(p.locator(".branch h2")).to_contain_text("Subject")
    expect(p.locator(".topic-row")).to_have_count(2)
    p.locator(".topic-row").first.click()
    p.locator(".topic-row").first.click()
    expect(p.locator(".link-row").first).to_be_visible()
    expect(p.locator("#content")).to_contain_text("Popular links")
    p.locator(".link-row").first.click()
    text = p.locator(".detail h2").inner_text()
    p.get_by_role("button", name="Show on map", exact=True).click()
    assert p.evaluate("""() => [selected,...map.related].every(i =>
        map.sx(i) > 0 && map.sx(i) < map.w && map.sy(i) > 0 && map.sy(i) < map.h)""")
    p.locator("#projection").click()
    expect(p.locator("#projection")).to_have_attribute("aria-pressed", "true")
    expect(p.locator(".detail h2")).to_have_text(text)
    p.reload()
    p.wait_for_selector("body[data-ready]", state="attached")
    expect(p.locator(".detail h2")).to_have_text(text)
    p.locator("#brand").click()
    expect(p.locator(".topic-row")).to_have_count(2)
    p.locator("#atlas").click()
    p.locator("#labels").click()
    expect(p.locator(".map-label")).to_have_count(0)
    p.locator("#in").click()
    expect(p.locator("#zoom")).not_to_have_text("100%")
    p.locator("#fit").click()
    expect(p.locator("#zoom")).to_have_text("100%")
    x, y = p.evaluate("() => [map.sx(19),map.sy(19)]")
    p.locator("#stars").click(position={"x": x, "y": y})
    expect(p.locator(".detail h2")).to_contain_text("world 19")
    p.go_back()
    expect(p.locator(".detail")).to_have_count(0)
    p.keyboard.press("r")
    expect(p.locator(".detail")).to_have_count(1)


@pytest.mark.parametrize("viewer", ["mobile"], indirect=True)
def test_pinch_zooms_without_selecting_a_link(viewer, demo, browser_api):
    p = viewer
    visit(p, demo)
    p.locator("#labels").tap()
    canvas = p.locator("#stars").bounding_box()
    x, y = canvas["x"] + canvas["width"] / 2, canvas["y"] + canvas["height"] / 2
    if browser_api.name == "chromium":
        session = p.context.new_cdp_session(p)

        def touch(event, width):
            points = [
                {"x": x + offset, "y": y, "id": index}
                for index, offset in enumerate((-width, width))
            ]
            session.send(
                "Input.dispatchTouchEvent",
                {"type": event, "touchPoints": points if width else []},
            )

        touch("touchStart", 40)
        touch("touchMove", 60)
        touch("touchMove", 80)
        touch("touchEnd", 0)
        session.detach()
    else:
        # Playwright supports native simultaneous touches via CDP only.
        # Exercise the same geometry with synthetic DOM events elsewhere.
        # The browser has no hardware pointer to capture in this case.
        p.evaluate(
            """([x,y]) => {
          document.getElementById('stage').setPointerCapture = undefined;
          const canvas = document.getElementById('stars');
          for (const [type,d] of [['pointerdown',40],['pointermove',60],
              ['pointermove',80],['pointerup',80]]) {
            for (const id of [-1,1]) {
              canvas.dispatchEvent(new PointerEvent(type, {bubbles:true, button:0,
                pointerId:id+2,pointerType:'touch',clientX:x+d*id,clientY:y}));
            }
          }
        }""",
            [x, y],
        )
    expect(p.locator("#zoom")).to_have_text("200%")
    expect(p.locator(".detail")).to_have_count(0)
    expect(p.locator("#drawer")).to_be_hidden()


@pytest.mark.parametrize("viewer", ["mobile"], indirect=True)
def test_touch_sheet(viewer, demo):
    p = viewer
    visit(p, demo)
    p.locator("#fold").tap()
    expect(p.locator("#drawer")).to_be_visible()
    p.locator(".topic-row").first.tap()
    expect(p.locator("#drawer")).to_be_hidden()
    p.locator("#sheet").tap()
    p.locator(".link-row").first.tap()
    expect(p.locator(".detail")).to_be_visible()
    p.locator("#fold").tap()
    expect(p.locator("#stars")).to_be_visible()
    p.locator("#sheet").tap()
    expect(p.locator(".detail")).to_be_visible()


@pytest.fixture(scope="module")
def snapshot():
    file = Path(os.environ.get("SEMBLE_VIEWER", ROOT / "explore.html"))
    if not file.exists():
        pytest.skip("Build a local snapshot first")
    return file


def test_real_snapshot(viewer, snapshot):
    p = viewer
    visit(p, snapshot)
    assert p.evaluate(
        """() => scene.count === rows.length && map.all.every(i => {
            const r = rows.get(i);
            return !r[7].includes(i) && (r[4] || 'other') === rows.kinds[rows.types[i]]
              && r[5] === rows.saves[i] && r[6] === rows.connections[i];
        })"""
    )
    assert p.evaluate("() => map.nodes.every(n => n.members.length === n.count)")
    assert p.evaluate(
        "() => map.nodes.every(n => n.children.length === 0 || n.count === n.children.reduce((s,c)=>s+c.count,0))"
    )
    # Confirm that zoom culling and indexed picking match a full scan in
    # both layouts. Equal-distance ties can be resolved in either order.
    assert p.evaluate("""() => {
      for (const layout of [0,1]) {
        map.project(layout);
        for (const zoom of [1.25, 2.25, 9, 33, 100]) {
          const index = Math.floor(zoom*12345)%map.count;
          map.move(map.x[index],map.y[index],zoom,false);
          const visible = new Uint8Array(map.count);
          for (const i of map.inView()) visible[i] = 1;
          const px = map.w/2 + 3, py = map.h/2 + 2;
          const pick = map.pick(px,py,6);
          const dist = i => (map.sx(i)-px)**2 + (map.sy(i)-py)**2;
          let best = Infinity;
          for (let i=0; i<map.count; i++) {
            if (map.sx(i)>=0 && map.sx(i)<map.w && map.sy(i)>=0 && map.sy(i)<map.h) {
              if (!visible[i]) return false;
            }
            best = Math.min(best,dist(i));
          }
          if (pick < 0 || dist(pick) > best + 1e-6) return false;
        }
      }
      map.project(0);
      map.fit(false);
      return true;
    }""")
    # A user can build a different snapshot, including very small private test sets.
    # Search for a real entry and compare the panel against its packed neighbors.
    needle = p.evaluate("""() => {
        for (let i=0; i<rows.length; i++) {
            const [title] = rows.get(i);
            const word = title.match(/[a-zA-Z]{5,}/);
            if (word) return word[0];
        }
        return rows.get(0)[1].trim().split(/\\s+/)[0];
    }""")
    p.locator("#query").fill(needle)
    expect(p.locator(".link-row").first).to_be_visible()
    p.locator(".link-row").first.click()
    expect(p.locator(".detail h2")).to_be_visible()
    expect(p.locator(".link-row")).to_have_count(
        p.evaluate("() => Math.min(rows.length - 1, 8)")
    )
    assert p.locator(".link-row .link-title").all_text_contents() == p.evaluate(
        "() => rows.get(selected)[7].slice(0, 8).map(i => rows.get(i)[8] || rows.get(i)[0])"
    )
    p.locator("#projection").click()
    expect(p.locator(".detail h2")).to_be_visible()


@pytest.mark.parametrize("viewer", ["mobile"], indirect=True)
def test_mobile_snapshot_preserves_selection_and_save(viewer, snapshot):
    p = viewer
    # Public snapshots can withhold the first address. Test a genuine
    # bookmarkable card here and the intentionally unavailable state separately.
    visit(p, snapshot)
    index = p.evaluate("() => map.all.find(i => safeURL(rows.get(i)[1]))")
    assert index is not None, "No web addresses available in the test snapshot"
    link = p.evaluate("i => scene.linkIds ? scene.linkIds[i] : i", index)
    p.goto(snapshot.resolve().as_uri() + f"#link={link}")
    expect(p.locator(".detail h2")).to_be_visible()
    title = p.locator(".detail h2").inner_text()
    p.locator(".save").tap()
    p.locator("#fold").tap()
    expect(p.locator("#stars")).to_be_visible()
    assert p.evaluate("""() => map.rotated && devicePixelRatio === 3 &&
        map.dpr <= 2.5 && (map.renderer.kind === 'webgl' || map.dotDpr <= 1.65)""")
    p.set_viewport_size({"width": 844, "height": 390})
    p.wait_for_function("() => !map.rotated && !map.frame")
    assert p.evaluate(
        """i => selected === i && Math.abs(map.sx(i)-map.w/2)<.01 &&
        Math.abs(map.sy(i)-map.h/2)<.01""",
        index,
    )
    p.locator("#projection").tap()
    p.set_viewport_size({"width": 390, "height": 844})
    p.wait_for_function("() => map.layout === 1 && map.w === 390 && !map.frame")
    p.locator("#sheet").tap()
    expect(p.locator(".detail h2")).to_have_text(title)
    expect(p.locator(".save")).to_have_attribute("aria-pressed", "true")


@pytest.mark.parametrize("viewer", ["fallback"], indirect=True)
def test_restricted_file_viewer(viewer, demo):
    p = viewer
    p.add_init_script("""(() => {
      for (const name of ['Worker','ResizeObserver','DecompressionStream','PointerEvent',
          'MutationObserver','MessageChannel','scheduler']) {
        Object.defineProperty(window, name, {value: undefined, configurable: true});
      }
      Element.prototype.replaceChildren = undefined;
      if (window.HTMLDialogElement) HTMLDialogElement.prototype.showModal = undefined;
      delete URLSearchParams.prototype.size;
      MediaQueryList.prototype.addEventListener = undefined;
    })()""")
    visit(p, demo)
    expect(p.locator("body")).to_have_attribute("data-renderer", "canvas")
    assert p.evaluate("() => rows.partitions.every(p => !!p.local)")
    p.locator("#query").fill("cafe")
    p.locator(".link-row").first.click()
    expect(p.locator(".detail h2")).to_have_text("Sunrise café")
    assert "link=0" in p.url
    p.locator("#info").click()
    expect(p.locator("#about")).to_be_visible()
    p.keyboard.press("Escape")
    expect(p.locator("#about")).to_be_hidden()
    p.locator("#brand").click()
    p.locator("#collapse").click()
    assert p.evaluate("() => map.w === innerWidth")
    p.set_viewport_size({"width": 390, "height": 780})
    expect(p.locator("#stars")).to_have_attribute("width", "390")
    assert p.evaluate("() => map.w === 390 && map.rotated")
    p.locator("#in").click()
    expect(p.locator("#zoom")).to_have_text("145%")


def test_late_worker_failure_replays_index(viewer, demo):
    p = viewer
    p.add_init_script("""(() => {
      const send = Worker.prototype.postMessage;
      Worker.prototype.postMessage = function(msg,...args) {
        if (msg.query) return this.dispatchEvent(new Event('error', {cancelable:true}));
        return send.call(this, msg, ...args);
      };
    })()""")
    visit(p, demo)
    p.locator("#query").fill("wind farm")
    expect(p.locator(".link-title")).to_have_text("Wind farm plans")
    assert p.evaluate("() => rows.partitions.every(p => !!p.local)")
    p.locator("#query").fill("Cafe")
    expect(p.locator(".link-title")).to_have_text("Sunrise café")


def test_gesture_can_start_on_a_map_label(viewer, demo):
    p = viewer
    visit(p, demo)
    box = p.locator(".map-label").first.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    p.mouse.move(x, y)
    p.mouse.down()
    p.mouse.move(x + 92, y + 37, steps=6)
    p.mouse.up()
    assert p.evaluate("() => Math.abs(map.cx)>1 && topic===-1 && selected===-1")
    p.locator(".map-label").first.click()
    expect(p.locator(".branch")).to_be_visible()


def test_selection_survives_graphics_loss(viewer, demo):
    p = viewer
    p.goto(demo.resolve().as_uri() + "#link=0&sites=1")
    expect(p.locator(".detail h2")).to_have_text("Sunrise café")
    p.evaluate("""() => {
      const canvas = document.getElementById('stars');
      if (document.body.dataset.renderer === 'webgl') {
        const ext = canvas.getContext('webgl2').getExtension('WEBGL_lose_context');
        if (ext) ext.loseContext();
        else canvas.dispatchEvent(new Event('webglcontextlost', {cancelable:true}));
      }
    }""")
    expect(p.locator("body")).to_have_attribute("data-renderer", "canvas")
    expect(p.locator(".detail h2")).to_have_text("Sunrise café")
    expect(p.locator(".link-row")).to_have_count(8)
    p.locator("#brand").click()
    p.locator("#labels").click()
    x, y = p.evaluate("() => [map.sx(19),map.sy(19)]")
    p.locator("#stars").click(position={"x": x, "y": y})
    expect(p.locator(".detail h2")).to_contain_text("world 19")


def test_typing_while_indexing_does_not_reset_view(viewer, demo):
    p = viewer
    p.add_init_script("""(() => {
      const send = Worker.prototype.postMessage;
      Worker.prototype.postMessage = function(msg,...args) {
        if (msg.block) {
          window.releaseBlock = () => send.call(this,msg,...args);
          return;
        }
        return send.call(this,msg,...args);
      };
    })()""")
    p.goto(demo.resolve().as_uri())
    p.wait_for_function("() => document.body.dataset.map")
    p.evaluate("""() => {
      input.value = 'cafe';
      input.dispatchEvent(new Event('input'));
      document.getElementById('projection').click();
      map.move(110,220,3,false);
    }""")
    expect(p.locator("#indexProgress")).to_be_visible()
    expect(p.locator("#progressLabel")).to_have_text("Preparing search…")
    p.wait_for_function("() => typeof window.releaseBlock === 'function'")
    p.evaluate("window.releaseBlock()")
    expect(p.locator(".link-title")).to_have_text("Sunrise café")
    expect(p.locator("#searchProgress")).to_be_hidden()
    assert p.locator("#indexProgress").evaluate("e => e.value === e.max && e.max===120")
    assert p.evaluate(
        "() => map.layout === 1 && map.cx === 110 && map.cy === 220 && map.zoom === 3"
    )
    p.locator("#query").fill("world")
    p.locator("#query").fill("wind farm")
    expect(p.locator(".link-title")).to_have_text("Wind farm plans")
    p.locator("#clear").click()
    expect(p.locator(".topic-row")).to_have_count(2)


def test_canvas_fragment_never_opens_webgl(viewer, demo):
    p = viewer
    p.add_init_script("""(() => {
        const get = HTMLCanvasElement.prototype.getContext;
        window.glAttempts=0;
        HTMLCanvasElement.prototype.getContext = function(type,...args) {
            if (type.includes('webgl')) window.glAttempts++;
            return get.call(this,type,...args);
        };
    })()""")
    p.goto(demo.resolve().as_uri() + "#canvas=1&link=0")
    expect(p.locator(".detail h2")).to_have_text("Sunrise café")
    expect(p.locator("body")).to_have_attribute("data-renderer", "canvas")
    assert p.evaluate("glAttempts") == 0
    p.locator("#projection").click()
    p.locator(".link-row").first.click()
    assert "canvas=1" in p.url and "link=1" in p.url
    p.reload()
    expect(p.locator(".detail h2")).to_have_text("Wind farm plans")
    assert p.evaluate("glAttempts") == 0


@pytest.mark.parametrize("disabled", ["shader", "graphics"])
def test_failed_graphics_do_not_disable_search(viewer, demo, disabled):
    p = viewer
    p.add_init_script(
        """(() => {
        const get = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function(type,...args) {
            if (DISABLED) return null;
            if (type.includes('webgl')) return {createProgram() { throw Error('Shader unavailable'); }};
            return get.call(this,type,...args);
        };
    })()""".replace("DISABLED", str(disabled == "graphics").lower())
    )
    visit(p, demo)
    expect(p.locator("body")).to_have_attribute(
        "data-renderer", "labels" if disabled == "graphics" else "canvas"
    )
    p.locator("#query").fill("cafe")
    p.locator(".link-row").first.click()
    expect(p.locator(".detail h2")).to_have_text("Sunrise café")
    expect(p.locator(".link-row")).to_have_count(8)


def test_interleaved_results_include_the_last_partial_block(viewer, demo):
    p = viewer
    visit(p, demo)
    # Force three partitions on this small fixture. Each worker receives
    # nonconsecutive rows. The last block is intentionally shorter.
    assert p.evaluate("""async () => {
      const blocks = [];
      for (let i=0; i<17; i+=3) {
        const data = [];
        for(let j=i; j<Math.min(i+3,17); j++) {
          data.push(['Title '+j,'https://domain.test/'+j,'domain.test',
            j%4===0 ? 'needle' : 'haystack','article',j,j-1,[]]);
        }
        blocks.push(new TextEncoder().encode('['+data.map(r=>JSON.stringify(r)).join(',\\n')+']'));
      }
      const store=new LinkStore({count:17, kinds:['article'],blockSize:3});
      for(let i=0;i<3;i++){
        const part=new SearchPartition(null,store,i,blocks.length,3);
        store.partitions.push(part);
        for(let j=i;j<blocks.length;j+=3)store.keep(j,part.local.add(blocks[j]));
      }
      const scores = await store.search('needle');
      const ids = [...scores.keys()].filter(i=>scores[i]);
      return ids.join(',')==='0,4,8,12,16' &&
          ids.every(i => store.get(i)[0]==='Title '+i && store.saves[i]===i);
    }""")


@pytest.mark.parametrize(
    "width,height", [(320, 568), (568, 320), (768, 1024), (1024, 430)]
)
def test_responsive_controls_stay_on_screen(viewer, demo, width, height):
    p = viewer
    p.set_viewport_size({"width": width, "height": height})
    visit(p, demo)
    controls = "#random, #projection, #labels, #atlas, #fit, #in, #out, #query, #info, #fold, #collapse"
    assert p.locator(controls).evaluate_all("""buttons => buttons.every(b=>{
      const r=b.getBoundingClientRect();
      if(!r.width) return true;
      const hit = document.elementFromPoint(r.x+r.width/2,r.y+r.height/2);
      return r.left>=0 && r.right<=innerWidth+.5 && r.top>=0 && r.bottom<=innerHeight+.5 &&
        hit && b.contains(hit);
    })""")
    if width <= 760:
        p.locator("#fold").click()
        expect(p.locator("#drawer")).to_be_visible()
        assert p.locator("#kind").evaluate(
            "e => e.getBoundingClientRect().bottom<=innerHeight+.5"
        )


def test_legacy_touch_and_graphics_fallbacks(viewer, demo):
    p = viewer
    p.add_init_script("""(() => {
      for (const name of ['OffscreenCanvas','PointerEvent']) {
        Object.defineProperty(window, name, {value: undefined, configurable: true});
      }
    })()""")
    visit(p, demo)
    expect(p.locator("body")).to_have_attribute("data-renderer", "canvas")
    p.evaluate("""() => {
      const canvas = document.getElementById('stars');
      const box = canvas.getBoundingClientRect();
      for (const [type,d] of [['touchstart',40],['touchmove',60],['touchmove',80],['touchend',80]]) {
        const e = new Event(type, {bubbles:true, cancelable:true});
        e.changedTouches = {length:2};
        for(let i=0;i<2;i++) e.changedTouches[i] = {target:canvas, identifier:i,
          clientX:box.left+box.width/2+d*(i?1:-1),clientY:box.top+box.height/2};
        canvas.dispatchEvent(e);
      }
    }""")
    expect(p.locator("#zoom")).to_have_text("200%")
    expect(p.locator(".detail")).to_have_count(0)


def test_partial_index_failure_recovers_during_loading(viewer, demo):
    p = viewer
    # Return real blocks from a worker until it fails on its second request.
    # This also exercises the replay of bytes transferred to the page.
    p.add_init_script("""(() => {
      const send = Worker.prototype.postMessage;
      Worker.prototype.postMessage = function(msg,...args) {
        if (msg.block && !msg.init) {
          window.failedBlock = true;
          return this.dispatchEvent(new Event('error', {cancelable:true}));
        }
        return send.call(this,msg,...args);
      };
    })()""")
    visit(p, demo)
    assert p.evaluate(
        """async blocks => {
      const holder = new LinkStore({count:3,kinds:['article'],blockSize:1});
      const url = URL.createObjectURL(new Blob([$('engine').textContent], {type:'text/javascript'}));
      const part = new SearchPartition(url,holder,0,3,1);
      URL.revokeObjectURL(url);
      holder.partitions.push(part);
      await part.load(blocks);
      const scores = await holder.search('needle');
      return window.failedBlock && !part.worker && holder.get(0)[0] === 'needle one' &&
        holder.get(2)[0] === 'needle two' && scores[0]>0 && scores[1]===0 && scores[2]>0;
    }""",
        [
            publish._block(
                [[t, "https://a.test/", "a.test", "", "article", 1, 2, []]]
            ).decode()
            for t in ("needle one", "another", "needle two")
        ],
    )


def test_search_keeps_the_map_stable_and_enter_uses_latest_query(viewer, demo):
    p = viewer
    visit(p, demo)
    field = p.locator("#query")
    field.fill("cafe")
    expect(p.locator(".link-title")).to_have_text("Sunrise café")
    # Hold a reply after the request starts. Submit a different search before
    # releasing the first one so that the original result must be discarded.
    p.evaluate("""() => {
      const search = rows.search.bind(rows);
      rows.search = async q => {
        if (q==='sky') await new Promise(resolve => { window.release = resolve; });
        return search(q);
      };
      window.previousMask = map.visible;
    }""")
    field.fill("sky")
    p.wait_for_function("() => typeof window.release === 'function'")
    expect(p.locator("#content")).to_have_attribute("aria-busy", "true")
    expect(p.locator("#progressLabel")).to_be_visible()
    expect(p.locator("#progressLabel")).to_have_text("Searching…")
    expect(p.locator("#indexProgress")).to_be_hidden()
    assert p.evaluate("() => map.visible === previousMask")
    field.fill("wind farm")
    field.press("Enter")
    assert p.evaluate("() => selected < 0")
    p.evaluate("() => window.release()")
    expect(p.locator(".detail h2")).to_have_text("Wind farm plans")
    assert p.locator("#content").get_attribute("aria-busy") is None
    assert "link=1" in p.url


def test_clearing_during_a_search_cancels_enter(viewer, demo):
    p = viewer
    visit(p, demo)
    p.evaluate("""() => {
      const search = rows.search.bind(rows);
      rows.search = async q => {
        await new Promise(resolve => {window.release = resolve;});
        return search(q);
      };
    }""")
    field = p.locator("#query")
    field.fill("cafe")
    p.wait_for_function("() => typeof window.release === 'function'")
    field.press("Enter")
    field.press("Escape")
    p.evaluate("() => window.release()")
    p.wait_for_function("() => !searching")
    expect(p.locator(".detail")).to_have_count(0)
    expect(p.locator(".topic-row")).to_have_count(2)
    assert p.evaluate("() => !pending && !query && !content.hasAttribute('inert')")


def test_canvas_motion_is_sharp_at_rest_and_respects_new_filters(viewer, demo):
    p = viewer
    visit(p, demo)
    # Force the dense drawing path and a slow first frame without relying on
    # a particular GPU or waiting for the host to be under load.
    assert p.evaluate("""async () => {
      const canvas = document.createElement('canvas');
      const m = Object.create(map);
      canvas.width = m.w = 700;
      canvas.height = m.h = 420;
      m.dotDpr = 1;
      m.base = m.fitScale(m.whole,false);
      m.cx = m.cy = 0;
      m.zoom = 1;
      const ids = Uint32Array.from({length:3000},(_,i) => i % m.count);
      m.inView = () => ids;
      const layer = canvasRenderer(canvas);
      layer.load(m);
      const g = canvas.getContext('2d');
      let copies = 0;
      const draw = g.drawImage.bind(g);
      g.drawImage = (...args) => { copies++; draw(...args); };
      const pixels = () => new Uint32Array(g.getImageData(0,0,m.w,m.h).data.buffer);
      let t = 0;
      Object.defineProperty(performance,'now',{configurable:true,value:()=>t+=30});
      try { layer.draw(m); } finally { delete performance.now; }
      m.zoom = 1.36;
      m.cx = 1100;
      const refined = new Promise(resolve => {
        m.schedule = () => { layer.draw(m); resolve(true); };
      });
      layer.draw(m);
      if (copies !== 1) return false;
      if (!await Promise.race([refined,new Promise(done=>setTimeout(()=>done(false),1500))])) return false;
      const actual = pixels();
      layer.opacity(m.mask);
      layer.draw(m);
      const reference = pixels();
      if (!actual.every((v,i)=>v===reference[i]) || copies!==1) return false;
      m.mask = new Uint8Array(m.count);
      layer.opacity(m.mask);
      layer.draw(m);
      return pixels().some((v,i)=>v!==reference[i]) && copies===1;
    }""")


def test_idle_worker_failure_is_detected_before_next_query(viewer, demo):
    p = viewer
    visit(p, demo)
    p.evaluate("""() => {
      const part = rows.partitions[0];
      part.worker.dispatchEvent(new Event('error', {cancelable:true}));
      part.worker.postMessage = () => { window.sentToFailedWorker = true; };
    }""")
    p.locator("#query").fill("cafe")
    expect(p.locator(".link-title")).to_have_text("Sunrise café")
    assert p.evaluate("() => !window.sentToFailedWorker && !!rows.partitions[0].local")


def test_composition_does_not_open_an_unfinished_query(viewer, demo):
    p = viewer
    visit(p, demo)
    field = p.locator("#query")
    field.focus()
    assert field.evaluate("""input => {
      input.dispatchEvent(new Event('compositionstart'));
      input.value = 'caf';
      input.dispatchEvent(new Event('input'));
      input.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
      return !pending && query === '' && topic < 0 && selected < 0;
    }""")
    field.evaluate("""input => {
      input.value = 'café';
      input.dispatchEvent(new Event('compositionend'));
      input.dispatchEvent(new Event('input'));
    }""")
    expect(p.locator(".link-title")).to_have_text("Sunrise café")
    expect(p.locator(".detail")).to_have_count(0)


@pytest.mark.parametrize("viewer", ["noscript"], indirect=True)
def test_javascript_disabled_displays_instructions(viewer, demo):
    viewer.goto(demo.resolve().as_uri())
    expect(viewer.locator("noscript p")).to_be_visible()
    expect(viewer.locator("noscript p")).to_contain_text("JavaScript enabled")


def test_turning_screen_keeps_camera_on_the_same_link(viewer, demo):
    p = viewer
    visit(p, demo)
    p.evaluate("() => map.move(map.x[26], map.y[26], 5, false)")
    for w, h in [(390, 844), (844, 390), (1366, 850)]:
        p.set_viewport_size({"width": w, "height": h})
        p.wait_for_function(
            """([width,height]) => map.rotated === (width < height) &&
               map.w === map.canvas.clientWidth && map.h === map.canvas.clientHeight""",
            arg=[w, h],
        )
        assert p.evaluate("""() => map.zoom===5 &&
          Math.abs(map.sx(26)-map.w/2)<.01 && Math.abs(map.sy(26)-map.h/2)<.01""")


def test_quick_bookmarks_copy_and_download(viewer, demo, browser_api):
    p = viewer
    # File origins can lack a clipboard even when running a recent browser.
    p.add_init_script(
        """Object.defineProperty(navigator,'clipboard',{value:undefined});"""
    )
    visit(p, demo)
    field = p.locator("#query")
    field.fill("cafe")
    expect(p.locator(".link-title mark")).to_have_text("café")
    p.locator(".quick-save").click()
    expect(p.locator(".quick-save")).to_have_attribute("aria-pressed", "true")
    expect(p.locator(".detail")).to_have_count(0)
    field.fill("wind")
    expect(p.locator(".link-title mark")).to_have_text("Wind")
    p.locator(".quick-save").click()
    field.fill("onerror")
    expect(p.locator(".link-title mark")).to_have_text("onerror")
    expect(p.locator(".link-row img")).to_have_count(0)
    p.locator(".quick-save").click()
    expect(p.locator("#savedCount")).to_have_text("3")
    p.locator("#saved").click()
    expect(p.locator(".link-row")).to_have_count(3)
    copy = p.get_by_role("button", name="Copy links", exact=True)
    copy.click()
    field_urls = p.locator(".urls")
    expected = "https://example.org/1\nhttps://example.org/0"
    expect(field_urls).to_have_value(expected)
    assert field_urls.evaluate(
        "e => e.readOnly && !e.selectionStart && e.selectionEnd === e.value.length"
    )
    download = p.get_by_role("button", name="Download .txt")
    if browser_api.name == "chromium":
        with p.expect_download() as job:
            download.click()
        artifact = job.value
        assert artifact.suggested_filename == "sembleverse-links.txt"
        assert artifact.path().read_text() == expected + "\n"
    else:
        # Capture the Blob before the browser hands it to a platform file picker.
        p.evaluate("""() => {
            const create = URL.createObjectURL;
            URL.createObjectURL = blob => { window.savedFile=blob; return create.call(URL,blob); };
            HTMLAnchorElement.prototype.click = function() { window.filename = this.download; };
        }""")
        download.click()
        assert p.evaluate("window.filename") == "sembleverse-links.txt"
        assert p.evaluate("window.savedFile.text()") == expected + "\n"
    field.fill("wind")
    expect(p.locator(".link-row")).to_have_count(1)
    copy.click()
    expect(field_urls).to_have_value("https://example.org/1")
    p.locator(".quick-save").press("Enter")
    expect(p.locator("#savedCount")).to_have_text("2")
    expect(p.locator(".link-row")).to_have_count(0)


@pytest.mark.parametrize("viewer", ["desktop", "mobile"], indirect=True)
def test_return_to_long_search_with_camera_and_focus(viewer, demo):
    p = viewer
    visit(p, demo)
    field = p.locator("#query")
    field.focus()
    field.fill("world")
    expect(p.locator(".link-row")).to_have_count(35)
    p.locator(".more").click()
    expect(p.locator(".link-row")).to_have_count(70)
    origin = p.locator(".link-row").nth(47)
    origin.evaluate("e=>e.scrollIntoView({block:'center'})")
    origin.focus()
    p.evaluate("() => map.move(-131,282,3,false)")
    before = p.locator("#content").evaluate("e => e.scrollTop")
    assert before > 0
    title = origin.locator(".link-title").text_content()
    origin.press("Enter")
    expect(p.locator(".detail h2")).to_have_text(title)
    expect(p.locator(".detail h2")).to_be_focused()
    p.keyboard.press("Escape")
    expect(p.locator(".link-row")).to_have_count(70)
    expect(origin).to_be_focused()
    expect(field).to_have_value("world")
    assert abs(p.locator("#content").evaluate("e => e.scrollTop") - before) < 2
    assert p.evaluate("() => map.zoom===3 && map.cx===-131 && map.cy===282")
    origin.click()
    expect(p.locator(".detail h2")).to_have_text(title)
    p.go_back()
    expect(p.locator(".link-row")).to_have_count(70)
    assert abs(p.locator("#content").evaluate("e => e.scrollTop") - before) < 2
    p.go_forward()
    expect(p.locator(".detail h2")).to_have_text(title)
    p.locator(".return").click()
    expect(p.locator(".link-row")).to_have_count(70)
    expect(origin).to_be_visible()


def test_keyboard_preview_pan_and_topic_from_search(viewer, demo):
    p = viewer
    visit(p, demo)
    row = p.locator(".topic-row").first
    row.focus()
    expect(p.locator("#preview")).to_contain_text("Subject 2 · Subject 3")
    expect(p.locator(".map-label.is-linked")).to_have_count(1)
    p.locator("#stage").focus()
    expect(p.locator("#preview")).to_be_hidden()
    prev = p.evaluate("() => map.cx")
    p.keyboard.press("ArrowRight")
    assert p.evaluate("() => map.cx") > prev
    p.keyboard.press("ArrowLeft")
    assert abs(p.evaluate("() => map.cx") - prev) < 0.01
    p.keyboard.press("/")
    field = p.locator("#query")
    field.fill("international")
    expect(p.locator(".topic-row mark")).to_have_text("international")
    field.press("ArrowDown")
    expect(p.locator("#rowStatus")).to_contain_text(
        "Subject of international institutions"
    )
    field.press("Enter")
    expect(p.locator(".branch h2")).to_be_focused()
    expect(p.locator(".return")).to_have_text("Search results")
    p.keyboard.press("Escape")
    expect(field).to_have_value("international")
    expect(p.locator(".topic-row")).to_be_focused()
    expect(p.locator(".branch")).to_have_count(0)


@pytest.mark.parametrize("viewer", ["desktop", "mobile"], indirect=True)
def test_snapshot_numbered_labels_and_projection_anchors(viewer, snapshot):
    p = viewer
    visit(p, snapshot)
    for layout in ("atlas", "projection"):
        p.locator("#" + layout).click()
        p.wait_for_function("() => !map.frame")
        assert p.evaluate("""() => {
          const roots = map.levels[0];
          const bounds = [];
          for (const n of roots) {
            const title = map.names.get('g'+n.id);
            const row = content.querySelector('[data-topic="'+n.id+'"]');
            if (!title || !row || title.querySelector('.index').textContent !==
               row.querySelector('.index').textContent) return false;
            const r = title.getBoundingClientRect();
            if (!title.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2))) return false;
            if (bounds.some(b => r.bottom>b.top && r.top<b.bottom && r.left<b.right && r.right>b.left)) return false;
            if (map.layout && !n.members.includes(n.peak)) return false;
            bounds.push(r);
          }
          return !map.layout || map.leaders.length === roots.length;
        }""")
    p.locator("#query").focus()
    p.locator("#query").fill("duckdb")
    expect(p.locator(".link-row").first).to_be_visible()
    p.get_by_role("button", name="Show on map", exact=True).click()
    assert p.evaluate("""() => eligible.every(i => map.sx(i)>0 && map.sx(i)<map.w &&
      map.sy(i)>0 && map.sy(i)<map.h)""")
    if p.locator("#sheet").is_visible():
        p.locator("#sheet").tap()
    p.locator(".link-row").first.click()
    if p.locator("#fold").is_visible():
        p.locator("#fold").tap()
    current = p.locator(".point-label[aria-current=true]")
    expect(current).to_be_visible()
    assert current.get_attribute("aria-label") == p.evaluate("() => titleOf(selected)")


def test_slow_webgl_switches_before_the_next_pan(viewer, demo):
    p = viewer
    visit(p, demo)
    p.wait_for_function("() => !map.frame")
    # Keep the test independent of the host's GPU and its real frame timings.
    p.evaluate("""() => {
      const now = performance.now.bind(performance);
      let offset = 0;
      Object.defineProperty(performance,'now',{configurable:true,value:()=>now()+offset});
      window.draws = 0;
      map.renderer = {kind:'webgl',draw(){window.draws++; offset+=9;}};
      map.slowFrames = 0;
      map.move(-60,37,1.08,false);
    }""")
    p.wait_for_function("() => map.renderer.kind==='canvas' && !map.frame")
    assert p.evaluate("window.draws") == 2
    assert p.evaluate("() => map.cx===-60 && map.cy===37 && map.zoom===1.08")
    p.locator("#query").fill("wind farm")
    expect(p.locator(".link-title")).to_have_text("Wind farm plans")


def test_overviews_keep_each_topic_reachable(viewer, snapshot):
    p = viewer
    visit(p, snapshot)
    sizes = "320x480 560x315 375x812 768x1024 1280x720"
    if os.environ.get("SEMBLE_VIEWPORT_SWEEP") == "1":
        # Exercise both sides of the layout breakpoints, short landscape
        # screens and a wide range of desktop zoom and window sizes.
        sizes = """
          320x480 320x568 344x882 350x580 360x640 360x800 375x667 375x812
          384x843 390x844 393x852 412x915 430x932 480x320 520x720 560x315
          568x320 640x360 667x375 720x1280 760x800 768x1024 800x600 812x375
          820x1180 844x390 896x414 932x430 960x768 1024x430 1024x768
          1100x620 1152x800 1180x820 1280x720 1366x768 1400x800 1440x900
          1536x864 1728x1117 1920x1080 2560x1440 3440x1440
        """
    for size in sizes.split():
        w, h = map(int, size.split("x"))
        p.set_viewport_size({"width": w, "height": h})
        p.wait_for_function("""() => !map.frame && map.w===map.canvas.clientWidth &&
            map.h===map.canvas.clientHeight""")
        for layout in ("atlas", "projection"):
            p.locator("#" + layout).click()
            p.wait_for_function("() => !map.frame")
            assert p.evaluate("""() => {
              const rects = [];
              for (const n of map.levels[0]) {
                const label = map.names.get('g'+n.id);
                if (!label) return false;
                const r=label.getBoundingClientRect(), text=label.lastElementChild;
                if (r.width<24 || r.height<24 || text.scrollWidth>text.clientWidth+1 ||
                    !label.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2)) ||
                    rects.some(b=>r.bottom>b.top && r.top<b.bottom && r.left<b.right && r.right>b.left))
                  return false;
                rects.push(r);
              }
              return true;
            }"""), (layout, w, h)


def test_skip_navigation_and_local_history_fallback(viewer, demo):
    p = viewer
    p.add_init_script("""(() => {
        history.replaceState=history.pushState=()=>{throw Error('Local history disabled');};
    })()""")
    visit(p, demo)
    p.locator("#skip").focus()
    p.keyboard.press("Enter")
    expect(p.locator("#stage")).to_be_focused()
    p.keyboard.press("/")
    field = p.locator("#query")
    field.fill("world")
    expect(p.locator(".link-row")).to_have_count(35)
    p.locator(".more").click()
    origin = p.locator(".link-row").nth(47)
    origin.evaluate("e=>e.scrollIntoView({block:'center'})")
    before = p.locator("#content").evaluate("e => e.scrollTop")
    origin.click()
    expect(p.locator(".detail")).to_be_visible()
    p.locator(".link-row").first.click()
    expect(p.locator(".return")).to_have_text("Previous link")
    p.locator(".return").click()
    expect(p.locator(".return")).to_have_text("Search results")
    p.locator(".return").click()
    expect(p.locator(".link-row")).to_have_count(70)
    expect(field).to_have_value("world")
    assert abs(p.locator("#content").evaluate("e => e.scrollTop") - before) < 2


def test_link_topic_path_keeps_the_return_route(viewer, demo):
    p = viewer
    visit(p, demo)
    p.locator("#query").fill("cafe")
    p.locator(".link-row").first.click()
    path = p.get_by_role("group", name="Topic path")
    expect(path.locator(".tag")).to_have_count(3)
    branch = path.locator(".tag").nth(1)
    expect(branch).to_have_text("Subject 2")
    branch.press("Enter")
    expect(p.locator(".branch h2")).to_have_text("Subject 2")
    expect(p.locator(".return")).to_have_text("Previous link")
    p.keyboard.press("Escape")
    expect(branch).to_be_focused()
    expect(p.locator(".detail h2")).to_have_text("Sunrise café")
    p.keyboard.press("Escape")
    expect(p.locator("#query")).to_have_value("cafe")
    expect(p.locator(".link-row")).to_have_count(1)
