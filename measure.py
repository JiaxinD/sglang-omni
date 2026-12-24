"""Second click of a reply on a real Chromium page. Usage: measure.py LABEL NAV N"""
import asyncio, collections, itertools, json, statistics as st, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse
LABEL, NAV, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.argv = ["measure", "--desktop"]
from gateway import config
config.settings = config.Settings(desktop=True)
import AppKit
from gateway.desktop import macos
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.executor.targets import changed_under
from playwright.async_api import async_playwright

BUTTONS = {
    "delete": "<button id=b>Delete</button>", "send": "<button id=b>Send</button>",
    "icon-delete": "<button id=b aria-label=Delete><svg width=24 height=24><rect width=24 height=24 /></svg></button>",
    "icon-unnamed": "<button id=b><svg width=24 height=24><rect width=24 height=24 /></svg></button>",
    "archive": "<button id=b>Archive</button>",
}
BLOCKS = ["0", "after100", "after500", "before100", "before500"]
log = []
JS = """
const say=t=>navigator.sendBeacon('/log',t), busy=ms=>{const e=performance.now()+ms;while(performance.now()<e);};
document.addEventListener('mousedown',e=>say((e.target.closest('#a,#b')||{id:'page'}).id+' '+document.title),true);
const q=new URLSearchParams(location.search), block=q.get('block'), ms=+block.replace(/\\D/g,'');
const later=()=>{if(block.startsWith('after'))requestAnimationFrame(()=>setTimeout(()=>busy(ms)))};
"""
STYLE = "<style>body{margin:0;height:100vh;font:16px sans-serif}#a{position:absolute;left:40px;top:60px;width:260px;height:40px}#b{position:absolute;left:500px;top:300px;width:140px;height:60px}</style>"
class Web(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        log.append((time.time(), self.rfile.read(int(self.headers["content-length"])).decode())); self.send_response(204); self.end_headers()
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query); kind = q.get("kind", ["delete"])[0]
        mail = f"<h1>Lunch on Friday</h1><p>See you there.</p>{BUTTONS[kind]}"
        if u.path == "/mail":
            body = f"<title>Mail</title>{STYLE}{mail}<script>{JS}later()</script>"
        else:
            go = "location.href='/mail'+location.search" if NAV == "url" else f"document.title='Mail';document.body.innerHTML={json.dumps(mail)};later()"
            body = f"<title>Inbox</title>{STYLE}<body><button id=a>Lunch on Friday</button><script>{JS}document.getElementById('a').onclick=()=>{{if(block.startsWith('before'))busy(ms);{go}}}</script></body>"
        self.send_response(200); self.send_header("content-type", "text/html"); self.end_headers(); self.wfile.write(("<!doctype html><meta charset=utf-8>" + body).encode())

async def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Web); Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    AppKit.NSApplicationLoad()
    monitor = SimpleNamespace(generation=0)
    desk = macos.DesktopPage(monitor, None)
    rows = []
    async with async_playwright() as p:
        b = await p.chromium.launch(headless=False, args=["--window-position=40,60", "--window-size=1000,620"])
        page = await (await b.new_context(no_viewport=True)).new_page()
        await page.goto(base + "?block=0"); await page.bring_to_front(); await asyncio.sleep(2)
        app = macos.front_app(); print("front", app.localizedName(), app.bundleIdentifier(), "chromium", macos.is_chromium(app.processIdentifier()))
        target = desk.foreground(); print("display", target.size, target.image_size)
        frame = await page.evaluate("[screenX+(outerWidth-innerWidth)/2, screenY+outerHeight-innerHeight]")
        grid = lambda x, y: (round((frame[0]+x-target.display[0])/target.size[0]*1000), round((frame[1]+y-target.display[1])/target.size[1]*1000))
        a, c = grid(170, 80), grid(570, 330)
        shots, cmp = [], []
        old = await desk.screenshot(target=target)
        for _ in range(100):
            t = time.perf_counter(); new = await desk.screenshot(target=target); m = time.perf_counter()
            changed_under(old, new, (640, 400), 96*target.image_size[0]/target.size[0]); shots.append((m-t)*1e3); cmp.append((time.perf_counter()-m)*1e3)
        for name, x in (("capture", shots), ("compare", cmp)):
            x.sort(); print(f"COST {LABEL} {name} p50 {st.median(x):.0f} p95 {x[94]:.0f} ms")
        for i, block, kind in itertools.product(range(N), BLOCKS, BUTTONS):
            await page.goto(f"{base}?kind={kind}&block={block}"); await page.bring_to_front(); await asyncio.sleep(.3); log.clear()
            asked, seen, replies = [], [], iter([f"click {a[0]} {a[1]} Lunch on Friday\nclick {c[0]} {c[1]} Next\n"])
            async def confirm(q): asked.append(str(q.get("target"))); return False
            async def deltas(self, *args): seen.append(str(args[-1])); yield next(replies, "done over\n")
            Executor.deltas = deltas
            ex = Executor("", "local", Tabs([desk]), AsyncMock(), confirm); ex.may_act.set()
            err = ""
            try: await asyncio.wait_for(ex.run("read the mail"), 30)
            except Exception as e: err = f"{type(e).__name__}: {e}"[:160]
            await asyncio.sleep(.3 + int("0"+"".join(filter(str.isdigit, block)))/1000)
            got = [x[1] for x in log]; text = seen[1] if len(seen) > 1 else ""
            out = ("no-first" if not any(g.startswith("a ") for g in got) else "PRESSED-UNASKED" if any(g.startswith("b ") for g in got) and not asked
                   else "pressed-asked" if any(g.startswith("b ") for g in got) else "asked" if asked else "skipped" if "SKIPPED" in text else "failed" if "FAILED" in text else "error" if err else "missed" if sum(1 for g in got) > 1 else "other")
            rows.append((kind, block, out, asked, got, err, text[-200:] if out in ("failed", "other", "error", "no-first") else "")); print("ROW", LABEL, NAV, json.dumps(rows[-1]), flush=True)
        await b.close()
    count = collections.Counter((k, b, o) for k, b, o, *_ in rows)
    for k in BUTTONS:
        for b in BLOCKS: print("SUM", LABEL, NAV, k, b, {o: n for (kk, bb, o), n in count.items() if (kk, bb) == (k, b)})
asyncio.run(main())
