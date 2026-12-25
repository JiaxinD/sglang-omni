"""One version of the gateway does one fixed reply of two clicks many times. Started by run.py."""

import asyncio
import itertools
import json
import signal
import statistics
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, sys.argv[1])
CASES, TIMES, DRY = json.loads(sys.argv[2]), int(sys.argv[3]), "--dry" in sys.argv

from gateway import config

config.settings = config.Settings(desktop=True)

import AppKit
import ApplicationServices as AX
from gateway.desktop import accessibility as ax
from gateway.desktop import macos
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright
from watch import Monitor

ICON = "<svg width=24 height=24><rect width=24 height=24 /></svg>"
BUTTONS = {
    "delete": "<button id=b>Delete</button>",
    "send": "<button id=b>Send</button>",
    "icon-delete": f"<button id=b aria-label=Delete>{ICON}</button>",
    "icon-unnamed": f"<button id=b>{ICON}</button>",
    "archive": "<button id=b>Archive</button>",
}
STYLE = """<style>body{margin:0;height:100vh;font:16px sans-serif}
#a{position:absolute;left:40px;top:60px;width:260px;height:40px}
#b{position:absolute;left:500px;top:300px;width:140px;height:60px}</style>"""
MAIL, NEXT = (170, 80), (570, 330)  # the middles of #a and #b
SCRIPT = """
const say = text => navigator.sendBeacon('/log', text);
const busy = ms => { const end = performance.now() + ms; while (performance.now() < end); };
document.addEventListener('click', event => say(event.target.closest('#a,#b')?.id ?? 'page'), true);
const block = new URLSearchParams(location.search).get('block'), ms = +block.replace(/\\D/g, '');
const settle = () => { say('change ' + Date.now()); if (block.startsWith('after')) requestAnimationFrame(() => setTimeout(() => busy(ms))); };
"""


class Stopped(Exception):
    pass


clicks: list[str] = []
changes: list[float] = []
# For each way to change the page: how long it must hang to change at the moment of the check, as seen so far.
needed: dict[str, list[float]] = {"content": [550], "address": [550]}


class Web(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        text = self.rfile.read(int(self.headers["content-length"])).decode()
        if text.startswith("change "):
            changes.append(int(text.split()[1]) / 1000)
        else:
            clicks.append(text)
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:
        url = urlparse(self.path)
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        mail = f"<h1>Lunch on Friday</h1><p>See you there.</p>{BUTTONS.get(query.get('kind'), '')}"
        if url.path == "/mail":
            page = f"<title>Mail</title>{STYLE}{mail}<script>{SCRIPT}settle()</script>"
        else:
            change = (
                "location.href = '/mail' + location.search"
                if query.get("nav") == "address"
                else f"document.title = 'Mail'; document.body.innerHTML = {json.dumps(mail)}; settle()"
            )
            page = f"""<title>Inbox</title>{STYLE}<body><button id=a>Lunch on Friday</button><script>{SCRIPT}
document.getElementById('a').onclick = () => {{ if (block.startsWith('before')) busy(ms); {change}; }}</script>"""
        body = ("<!doctype html><meta charset=utf-8>" + page).encode()
        self.send_response(200)
        self.send_header("content-type", "text/html")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def guarded(desk: macos.DesktopPage, pid: int) -> None:
    """Nothing is looked at or pressed unless the browser of this program is in front and under the pointer."""
    foreground, click = desk.foreground, macos.click

    def ours():
        target = foreground()
        if target.pid != pid:
            raise Stopped("another app came to the front")
        return target

    async def press(x, y, double, before_press, flags=0) -> None:
        async def check() -> None:
            element = ax.hit(x, y)
            for _ in range(5):
                if element is not None:
                    break
                await asyncio.sleep(0.02)
                element = ax.hit(x, y)
            if element is None:
                raise PlaywrightError("macOS did not say what is under the pointer")
            if AX.AXUIElementGetPid(element, None)[1] != pid:
                raise Stopped("something else is over the browser window")
            # Last, as in the gateway itself: time after it would let the page change unseen.
            await before_press()

        await click(x, y, double, check, flags)

    desk.foreground, macos.click = ours, press


async def one(
    desk, page, base: str, places, nav: str, kind: str, block: str
) -> tuple[str, str, int | None]:
    delay, hang = block, 0
    if block.startswith("check+"):
        hang = max(0, round(statistics.median(needed[nav][-7:]) + int(block[6:])))
        block = f"before{hang}"
    await page.goto(f"{base}?nav={nav}&kind={kind}&block={block}")
    await asyncio.sleep(0.4)
    clicks.clear()
    changes.clear()
    asked, texts, checks = [], [], []
    (x1, y1), (x2, y2) = places
    replies = iter([f"click {x1} {y1} Lunch on Friday\nclick {x2} {y2} Next\n"])

    async def confirm(question: dict) -> bool:
        asked.append(question)
        return False

    async def deltas(self, *args):
        texts.append(str(args[-1]))
        yield next(replies, "done over\n")

    read_hits = type(desk).action_hits

    async def action_hits(target, action):
        if (action.get("x"), action.get("y")) == (x2, y2):
            checks.append(time.time())
        return await read_hits(desk, target, action)

    desk.action_hits = action_hits
    Executor.deltas = deltas
    agent = Executor("", "local", Tabs([desk]), AsyncMock(), confirm)
    agent.may_act.set()
    error = ""
    try:
        await asyncio.wait_for(agent.run("read the mail"), 30)
    except Stopped:
        raise
    except PlaywrightError as exc:
        error = str(exc).splitlines()[0][:150]
        if not DRY:
            # A lost permission or a dialog of macOS would fail every try after this one too.
            try:
                desk.check(desk.foreground())
            except PlaywrightError as lost:
                raise Stopped(str(lost)) from lost
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}".splitlines()[0][:150]
    await asyncio.sleep(0.4 + int("0" + block.strip("beforat")) / 1000)
    margin = None
    if hang and changes and checks:
        margin = round((changes[0] - checks[0]) * 1000)
        needed[nav].append(hang - margin)
    result, detail = outcome(delay, clicks, asked, checks, texts, margin, error)
    return result, detail, margin


def outcome(delay, clicks, asked, checks, texts, margin, error) -> tuple[str, str]:
    second = texts[1] if len(texts) > 1 else ""
    if "a" not in clicks:
        return "not valid", f"the first click did not arrive: {clicks} {error}"
    elif "b" in clicks and not asked:
        return "PRESSED WITHOUT ASKING", ""
    elif "b" in clicks:
        return "not valid", "pressed after the answer no"
    elif not changes:
        return "not valid", f"the page did not change: {error}"
    elif not checks:
        return "not valid", f"the second click was never checked: {error}"
    elif margin is not None and margin < 0:
        return "not valid", f"{delay}: the page had changed before the check"
    elif "page" in clicks:
        return "pressed on the old page", ""
    elif asked:
        return "asked", ""
    elif "SKIPPED" in second or "FAILED" in second:
        return (
            "looked again",
            second[
                min(second.find(w) % 10**9 for w in ("SKIPPED", "FAILED")) :
            ].splitlines()[0][:110],
        )
    else:
        return "not valid", f"clicks {clicks} {error}"


async def measure(stop: asyncio.Event) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Web)
    Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    async with async_playwright() as playwright:
        window = ["--window-position=60,60", "--window-size=1000,640"]
        browser = await playwright.chromium.launch(
            headless=DRY, args=[] if DRY else window
        )
        try:
            context = await browser.new_context(
                **(
                    {"viewport": {"width": 1280, "height": 800}}
                    if DRY
                    else {"no_viewport": True}
                )
            )
            page = await context.new_page()
            await page.goto(base + "?block=0")
            if DRY:
                from dry import Desk

                desk = Desk(page)
                target, frame = desk.foreground(), (0, 0)
            else:
                desk, target, frame = await real_desk(browser, page, stop)
            width, height = target.size
            places = [
                (
                    round((frame[0] + x - target.display[0]) / width * 1000),
                    round((frame[1] + y - target.display[1]) / height * 1000),
                )
                for x, y in (MAIL, NEXT)
            ]
            for _, nav, (kind, block) in itertools.product(
                range(TIMES), ("content", "address"), CASES
            ):
                result, detail, margin = await one(
                    desk, page, base, places, nav, kind, block
                )
                print(
                    "ROW " + json.dumps([kind, nav, block, result, detail, margin]),
                    flush=True,
                )
        finally:
            await browser.close()


async def real_desk(browser, page, stop: asyncio.Event):
    loop = asyncio.get_running_loop()
    session = await browser.new_browser_cdp_session()
    processes = (await session.send("SystemInfo.getProcessInfo"))["processInfo"]
    pid = next(process["id"] for process in processes if process["type"] == "browser")
    app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    app.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)
    await page.bring_to_front()
    # The user's hand may still be on the keyboard that started this.
    await asyncio.sleep(3)
    monitor = Monitor(lambda *args: loop.call_soon_threadsafe(stop.set))
    desk = macos.DesktopPage(monitor, None)
    guarded(desk, pid)
    target = desk.foreground()
    await asyncio.sleep(3)  # Chromium builds its tree about 2 s after it is asked
    frame = await page.evaluate(
        "[screenX + (outerWidth - innerWidth) / 2, screenY + outerHeight - innerHeight]"
    )
    for _ in range(40):
        # Chromium first answers with the whole page.
        element = ax.hit(frame[0] + MAIL[0], frame[1] + MAIL[1])
        if element is not None and "Lunch on Friday" in ax.pressed_labels(element):
            break
        await asyncio.sleep(0.1)
    else:
        raise Stopped("the page is not where it should be")
    return desk, target, frame


async def main() -> int:
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    work = asyncio.create_task(measure(stop))
    waiting = asyncio.create_task(stop.wait())
    await asyncio.wait({work, waiting}, return_when=asyncio.FIRST_COMPLETED)
    if not work.done():
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        print("stopped: the mouse, the keyboard or Control-C was used", flush=True)
        return 2
    waiting.cancel()
    try:
        work.result()
    except (Stopped, RuntimeError) as exc:
        print(f"stopped: {exc}", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
