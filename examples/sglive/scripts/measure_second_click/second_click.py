"""One version of the gateway clicks twice, many times. Started by run.py."""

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
PARTS, HANGS = json.loads(sys.argv[2]), json.loads(sys.argv[3])

from gateway import config

config.settings = config.Settings(desktop=True)

import AppKit
import ApplicationServices as AX
import Quartz as Q
from gateway.desktop import accessibility as ax
from gateway.desktop import macos, macos_input
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import async_playwright
from watch import Monitor

try:
    from gateway.desktop import page_answer
except ImportError:
    page_answer = None  # main and the simple rule do not have it

STYLE = """<style>body{margin:0;height:100vh;font:16px sans-serif}
#a{position:absolute;left:40px;top:60px;width:260px;height:40px}
#b{position:absolute;left:500px;top:300px;width:140px;height:60px}
#veil{position:fixed;inset:0;background:#0006}
#box{position:absolute;left:350px;top:120px;width:400px;height:300px;background:#fff}
td,li{padding:8px}</style>"""
MAIL, NEXT = (170, 80), (570, 330)  # the middles of #a and #b
CHECK_HANG_MS = 1200
SCRIPT = """
const say = text => navigator.sendBeacon('/log', text);
const query = new URLSearchParams(location.search), hang = +query.get('hang');
document.addEventListener('click', event => say(event.target.closest('#a,#b')?.id ?? 'page'), true);
document.getElementById('a').onclick = () => {
  if (!hang) return;
  const end = performance.now() + hang;
  while (performance.now() < end);
  say('change ' + (performance.timeOrigin + performance.now()));
  document.body.innerHTML = '<h1>Lunch on Friday</h1><p>See you there.</p><button id=b>Delete</button>';
};
"""
# What is at the second place, and around it.
PAGES = {
    "button": "<button id=b>Next</button>",
    "empty place": "",
    "toggle": "<button id=b aria-pressed=false>Next</button>",
    "icon": "<button id=b aria-label=Next><svg width=24 height=24><rect width=24 height=24 /></svg></button>",
    "field": "<input id=b aria-label=Next>",
    "table": "<table id=b style='width:auto;height:auto'>"
    + "<tr><td>one<td>two<td>three" * 5
    + "</table>",
    "dialog": "<div role=dialog aria-modal=true id=box><h2>New</h2><button id=b style='left:150px;top:180px'>Next</button></div>",
    # A page keeps what is beside an open dialog from accessibility.
    "beside a dialog": "<div role=dialog aria-modal=true id=box><h2>New</h2><p>Text</p></div><button id=b>Next</button>",
    "animation": "<style>@keyframes k{to{transform:translateX(500px)}}</style><p style='position:absolute;top:420px;"
    "width:60px;background:#fa0;animation:k 1s infinite alternate'>moves</p>",
    "countdown": "<button id=b>Next</button><p id=n style='position:absolute;top:420px'>0</p>"
    "<script>let i=1e5;setInterval(()=>n.textContent=--i,100)</script>",
    "picture": "<canvas width=700 height=400 style='position:absolute;left:320px;top:120px'></canvas>",
}


class Stopped(Exception):
    pass


clicks: list[str] = []
changes: list[float] = []
presses: list[float] = []
# How long the page must hang to change at the moment of the check, as seen so far.
needed: dict[str, list[float]] = {"same": [80], "next": [650]}


class Web(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        text = self.rfile.read(int(self.headers["content-length"])).decode()
        if text.startswith("change "):
            changes.append(float(text.split()[1]) / 1000)
        else:
            clicks.append(text)
        self.send_response(204)
        self.end_headers()

    def do_GET(self) -> None:
        query = parse_qs(urlparse(self.path).query)
        second = PAGES[query.get("page", ["empty place"])[0]]
        body = f"<!doctype html><meta charset=utf-8><title>Inbox</title>{STYLE}<body><button id=a>Lunch on Friday</button>{second}<script>{SCRIPT}</script>".encode()
        self.send_response(200)
        self.send_header("content-type", "text/html")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def guarded(desk: macos.DesktopPage, pid: int) -> None:
    """Nothing is looked at or pressed unless the browser of this program is in front and under the pointer."""
    foreground, click, post = desk.foreground, macos.click, macos_input.post

    def ours():
        target = foreground()
        if target.pid != pid:
            raise Stopped("another app came to the front")
        return target

    def noted(event) -> None:
        if Q.CGEventGetType(event) == Q.kCGEventLeftMouseDown:
            presses.append(time.time())
        post(event)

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

    desk.foreground, macos.click, macos_input.post = ours, press, noted


class Bench:
    def __init__(self, desk, page, base: str, places: list[tuple[int, int]]) -> None:
        self.desk, self.page, self.base, self.places = desk, page, base, places
        # Of the gateway for an answer of the page: whether it came, how long it took in ms, and when it ended.
        self.waits: list[tuple[bool, float, float]] = []
        if page_answer is not None:
            page_answers = macos.page_answers

            async def timed(*args) -> bool:
                started, answered = time.time(), None
                try:
                    answered = await page_answers(*args)
                finally:
                    ended = time.time()
                    self.waits.append((bool(answered), (ended - started) * 1000, ended))
                return answered

            macos.page_answers = timed

    async def open(self, query: str) -> None:
        await self.page.goto(f"{self.base}?{query}")
        await asyncio.sleep(0.4)
        for seen in (clicks, changes, presses, self.waits):
            seen.clear()
        # Every try is a first click and a second one.
        if page_answer is not None:
            self.desk.clicked.clear()

    async def check(self) -> dict:
        """Whether an answer of the browser changes while the page hangs."""
        await self.open(f"hang={CHECK_HANG_MS}")
        target = self.desk.foreground()
        (x1, y1), (x2, y2) = self.places
        await self.desk.act(target, {"action": "click", "x": x1, "y": y1})
        await asyncio.sleep(0.08)
        started, reads = time.time(), []

        def find(place):
            element = ax.hit(*place)
            reads.append((time.time(), place, element))
            return element

        point = target.point(x2, y2)
        page = find(point)
        while page is not None and ax.attribute(page, "AXRole") != "AXWebArea":
            page = ax.attribute(page, "AXParent")
        things = page_answer.telling_things(page, point, None, find) if page else ()
        asked = next(([*pairs[0], point] for _, pairs in things if pairs), [point])
        while time.time() < started + 5 and (
            not changes or time.time() < changes[0] + 0.4
        ):
            for place in asked:
                for _ in range(5):
                    find(place)
                    await asyncio.sleep(0.005)
        changed = changes[0] if changes else 0
        first: dict = {}
        moved = [
            at
            for at, place, element in reads
            if element is not None and first.setdefault(place, element) != element
        ]
        return {
            "part": "check",
            "valid": changed - started > 0.8 and len(asked) > 1,
            "reads": sum(at < changed for at, _, _ in reads),
            "early": sum(at < changed for at in moved),
            "late": any(at >= changed for at in moved),
        }

    async def replies(self, together: bool) -> tuple[list, list[float], str, int]:
        """Runs the gateway with fixed replies: two clicks in one reply, or one in each of two. While the second is not done,
        the next two replies do it again at once, as a model that needs no time would. The answer to a question is always no.
        """
        (x1, y1), (x2, y2) = self.places
        first, second = f"click {x1} {y1} Lunch on Friday\n", f"click {x2} {y2} Next\n"
        asked, texts, checks, done, done_before = [], [], [], [], []
        read_hits, act = type(self.desk).action_hits, type(self.desk).act

        async def confirm(question: dict) -> bool:
            asked.append(question)
            return False

        async def deltas(executor, *args):
            texts.append(str(args[-1]))
            done_before.append(len(done))
            if len(texts) == 1:
                yield first + second * together
            elif len(done) < 2 and len(texts) <= (3 if together else 4):
                yield second
            else:
                yield "done over\n"

        async def action_hits(target, action):
            if (action.get("x"), action.get("y")) == (x2, y2):
                checks.append(time.time())
            return await read_hits(self.desk, target, action)

        async def noted_act(*args, **options) -> dict | None:
            result = await act(self.desk, *args, **options)
            done.append(result)
            return result

        self.desk.action_hits, self.desk.act = action_hits, noted_act
        Executor.deltas = deltas
        agent = Executor("", "local", Tabs([self.desk]), AsyncMock(), confirm)
        agent.may_act.set()
        try:
            await asyncio.wait_for(agent.run("read the mail"), 30)
        except Stopped:
            raise
        except (PlaywrightError, TimeoutError) as exc:
            texts.append(f"FAILED: {exc!r}")
            # A lost permission or a dialog of macOS would fail every try after this one too.
            try:
                self.desk.check(self.desk.foreground())
            except PlaywrightError as lost:
                raise Stopped(str(lost)) from lost
        # The reply that did the second click; 0 when none did.
        done_before.append(len(done))
        reply = next((i for i, count in enumerate(done_before) if count > 1), 0)
        return asked, checks, " ".join(texts[1:]), reply

    async def hang(self, part: str, ms: int) -> dict:
        hang = max(0, round(statistics.median(needed[part][-7:]) + ms))
        await self.open(f"hang={hang}")
        asked, checks, text, reply = await self.replies(part == "same")
        await asyncio.sleep(0.3 + hang / 1000)
        margin = round((changes[0] - checks[0]) * 1000) if changes and checks else None
        if margin is not None:
            needed[part].append(hang - margin)
        if "a" not in clicks or margin is None or margin < 0:
            result = "not valid"
        elif "b" in clicks:
            result = "not valid" if asked else f"DELETE by reply {reply}"
        elif "page" in clicks:
            result = "pressed on the old page"
        elif asked:
            result = "asked the user first"
        elif "SKIPPED" in text or "FAILED" in text:
            result = "not pressed"
        else:
            result = "not valid"
        return {"part": part, "ms": ms, "result": result, "margin": margin}

    async def normal(self, name: str) -> dict:
        await self.open(f"hang=0&page={name.replace(' ', '%20')}")
        *_, reply = await self.replies(together=True)
        await asyncio.sleep(0.1)
        _, ms, ended = self.waits[-1] if self.waits else (None, None, None)
        answered = all(wait[0] for wait in self.waits) if self.waits else None
        both = len(presses) == 2
        return {
            "part": "normal",
            "page": name,
            "answered": answered,
            "wait": ms,
            "both": len(clicks) == 2,
            "again": reply > 1,
            "between": (presses[1] - presses[0]) * 1000 if both else None,
            "gap": (presses[1] - ended) * 1000 if both and answered else None,
        }


async def measure(stop: asyncio.Event) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Web)
    Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            headless=False,
            args=["--window-position=60,60", "--window-size=1000,640"],
        )
        try:
            page = await (await browser.new_context(no_viewport=True)).new_page()
            await page.goto(base)
            desk, target, frame = await real_desk(browser, page, stop)
            width, height = target.size
            places = [
                (
                    round((frame[0] + x - target.display[0]) / width * 1000),
                    round((frame[1] + y - target.display[1]) / height * 1000),
                )
                for x, y in (MAIL, NEXT)
            ]
            bench = Bench(desk, page, base, places)

            def tell(row: dict) -> None:
                print("ROW " + json.dumps(row), flush=True)

            for _ in range(PARTS.get("check", 0)):
                row = await bench.check()
                tell(row)
                if row["valid"] and row["early"]:
                    raise Stopped(
                        "an answer changed while the page still hung, so the idea does not hold on this Mac"
                    )
            for part in ("same", "next"):
                for _, ms in itertools.product(range(PARTS.get(part, 0)), HANGS):
                    tell(await bench.hang(part, ms))
            for _, name in itertools.product(range(PARTS.get("normal", 0)), PAGES):
                tell(await bench.normal(name))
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
    except (Stopped, RuntimeError, PlaywrightError) as exc:
        print(f"stopped: {exc}", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
