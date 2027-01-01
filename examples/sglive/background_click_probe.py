"""Can SGLive click, type and scroll in a Chrome window behind another app, without the user's pointer or focus?

Run on a Mac, with a Python that has pyobjc (Quartz, AppKit) and Accessibility permission:
    python background_click_probe.py [--rounds 20] [--unicode] [--browser "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
It opens its own Chrome with an empty profile on a page of its own (127.0.0.1), puts Finder in front, and acts only on that
page. Use the mouse as usual meanwhile. Nothing else is clicked, and nothing is recorded but the counts it prints.

With --unicode, each typing round includes Chinese and an emoji. The test field moves the caret to
the end on click so a long string from earlier rounds does not turn the next append into a middle edit.

The event fields follow trycua/cua's cua-driver (MIT).
"""

import argparse
import ctypes
import http.server
import json
import math
import platform
import shutil
import subprocess
import tempfile
import threading
import time

import AppKit
import ApplicationServices as AX
import Quartz as Q

PAGE = b"""<!doctype html><title>SGLive probe</title><style>body{font:20px sans-serif;margin:20px}button{width:260px;height:70px}
#list{height:200px;overflow:auto;border:1px solid}#list p{height:60px}</style><button id=b>Click me</button><p><input id=i size=30>
<div id=list></div><script>for(let n=0;n<200;n++)list.insertAdjacentHTML('beforeend','<p>row '+n+'</p>');
if(location.search==='?unicode')i.onclick=()=>i.setSelectionRange(i.value.length,i.value.length);
let s={clicks:0,trusted:0,activated:0,text:'',top:0};b.onclick=e=>{s.clicks++;s.trusted+=e.isTrusted;s.activated+=navigator.userActivation.isActive};
let at=e=>{let r=e.getBoundingClientRect(),x=(outerWidth-innerWidth)/2,y=outerHeight-innerHeight;return[screenX+x+r.x+r.width/2,screenY+y+r.y+r.height/2]};
setInterval(()=>{s.text=i.value;s.top=list.scrollTop;s.at={b:at(b),i:at(i),list:at(list)};s.width=innerWidth;
fetch('/state',{method:'POST',body:JSON.stringify(s)})},50)</script>"""
state: dict = {}


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(PAGE)

    def do_POST(self):
        state.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


class Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


sky = ctypes.CDLL("/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight")
services = ctypes.CDLL(
    "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
)


def private(name, *types, library=sky, result=None):
    function = getattr(library, name, None) or getattr(ctypes.CDLL(None), name, None)
    if function is None:
        raise SystemExit(f"This macOS has no {name}")
    function.argtypes, function.restype = types, result
    return function


post_to_pid = private("SLEventPostToPid", ctypes.c_int, ctypes.c_void_p)
set_field = private(
    "SLEventSetIntegerValueField", ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64
)
set_window_location = private("CGEventSetWindowLocation", ctypes.c_void_p, Point)
post_record = private(
    "SLPSPostEventRecordTo", ctypes.c_void_p, ctypes.c_void_p, result=ctypes.c_int
)
process_for_pid = private(
    "GetProcessForPID",
    ctypes.c_int,
    ctypes.c_void_p,
    library=services,
    result=ctypes.c_int,
)


def pointer():
    point = Q.CGEventGetLocation(Q.CGEventCreate(None))
    return point.x, point.y


def front():
    return AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()


def window_of(pid):
    windows = Q.CGWindowListCopyWindowInfo(
        Q.kCGWindowListOptionOnScreenOnly, Q.kCGNullWindowID
    )
    mine = [
        w for w in windows if w["kCGWindowOwnerPID"] == pid and w["kCGWindowLayer"] == 0
    ]
    window = max(
        mine,
        key=lambda w: w["kCGWindowBounds"]["Height"] * w["kCGWindowBounds"]["Width"],
    )
    bounds = window["kCGWindowBounds"]
    return window["kCGWindowNumber"], bounds["X"], bounds["Y"]


def send(how, pid, event, window, local, gesture, clicks=0, phase=0):
    address = event.__c_void_p__()
    if how != "public":
        set_window_location(address, Point(*local))
        fields = {51: window, 91: window, 92: window, 58: gesture, 40: pid}
        if Q.CGEventGetType(event) != Q.kCGEventScrollWheel:
            fields |= {0: phase, 1: clicks, 3: 0, 7: 3}
        for field, value in fields.items():
            set_field(address, field, value)
        post_to_pid(pid, address)
    else:
        Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventClickState, clicks)
        Q.CGEventPostToPid(pid, event)


def mouse(kind, at):
    event = Q.CGEventCreateMouseEvent(None, kind, at, Q.kCGMouseButtonLeft)
    Q.CGEventSetFlags(event, 0)
    return event


def activate_inside(pid, window, on):
    """The app counts itself active. The front app of the user and the order of the windows stay."""
    process, record = (ctypes.c_uint8 * 8)(), (ctypes.c_uint8 * 0xF8)()
    process_for_pid(pid, process)
    record[0x04], record[0x08], record[0x8A] = 0xF8, 0x0D, 1 if on else 2
    record[0x3C:0x40] = list(window.to_bytes(4, "little"))
    post_record(process, record)


def make_key(pid, window):
    """The window takes the keys sent to its app. The keys of the user still go to the app in front."""
    process = (ctypes.c_uint8 * 8)()
    process_for_pid(pid, process)
    for kind in (1, 2):
        record = (ctypes.c_uint8 * 0xF8)()
        record[0x04], record[0x08], record[0x3A] = 0xF8, kind, 0x10
        record[0x20:0x30] = [0xFF] * 16
        record[0x3C:0x40] = list(window.to_bytes(4, "little"))
        post_record(process, record)


def counts_as_active(pid):
    app = AX.AXUIElementCreateApplication(pid)
    return bool(AX.AXUIElementCopyAttributeValue(app, "AXFrontmost", None)[1])


def click(how, pid, at):
    window, left, top = window_of(pid)
    local, gesture = (at[0] - left, at[1] - top), time.time_ns() % 10**9
    send(how, pid, mouse(Q.kCGEventMouseMoved, at), window, local, gesture, 0, 2)
    time.sleep(0.015)
    if how not in ("public", "skylight"):
        far = (-10000.0, -10000.0)
        down = mouse(Q.kCGEventLeftMouseDown, (-1, -1))
        send(how, pid, down, window, far, gesture, 1, 1)
        time.sleep(0.001)
        send(
            how, pid, mouse(Q.kCGEventLeftMouseUp, (-1, -1)), window, far, gesture, 1, 2
        )
        time.sleep(0.1)
    send(how, pid, mouse(Q.kCGEventLeftMouseDown, at), window, local, gesture, 1, 3)
    time.sleep(0.005)
    send(how, pid, mouse(Q.kCGEventLeftMouseUp, at), window, local, gesture, 1, 3)


def type_text(pid, text):
    for character in text:
        length = len(character.encode("utf-16-le")) // 2
        for is_down in (True, False):
            event = Q.CGEventCreateKeyboardEvent(None, 0, is_down)
            Q.CGEventSetFlags(event, 0)
            Q.CGEventKeyboardSetUnicodeString(event, length, character)
            Q.CGEventPostToPid(pid, event)
        time.sleep(0.01)


def scroll(how, pid, at):
    window, left, top = window_of(pid)
    local, gesture = (at[0] - left, at[1] - top), time.time_ns() % 10**9
    send(how, pid, mouse(Q.kCGEventMouseMoved, at), window, local, gesture, 0, 2)
    time.sleep(0.015)
    event = Q.CGEventCreateScrollWheelEvent(None, Q.kCGScrollEventUnitPixel, 1, -120)
    Q.CGEventSetLocation(event, at)
    send(how, pid, event, window, local, gesture)


def act(kind, how, pid, text):
    """Whether the page took the action, the app counted as active, the pointer went to the target, and the front app changed."""
    other = AppKit.NSRunningApplication.runningApplicationsWithBundleIdentifier_(
        "com.apple.finder"
    )[0]
    other.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)
    time.sleep(0.4)
    before, in_front = dict(state), front().processIdentifier()
    at = before["at"][{"click": "b", "type": "i", "scroll": "list"}[kind]]
    near = lambda: math.dist(pointer(), at) < 3
    was_near = near()
    window = window_of(pid)[0]
    if how in ("skylight+active", "skylight+key"):
        activate_inside(pid, window, True)
        time.sleep(0.15)
    if how == "skylight+key":
        make_key(pid, window)
        time.sleep(0.15)
    active = counts_as_active(pid)
    if kind == "click":
        click(how, pid, at)
    elif kind == "scroll":
        scroll(how, pid, at)
    else:
        click(how, pid, at)
        time.sleep(0.1)
        type_text(pid, text)
    moved = near() and not was_near
    time.sleep(0.5)
    focus = front().processIdentifier() != in_front
    if how in ("skylight+active", "skylight+key"):
        activate_inside(pid, window, False)
    if kind == "click":
        taken = state["clicks"] - before["clicks"]
    elif kind == "scroll":
        taken = int(state["top"] != before["top"])
    else:
        taken = int(state["text"] == before["text"] + text)
    return taken, active, moved, focus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument(
        "--browser",
        default="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    )
    parser.add_argument(
        "--unicode",
        action="store_true",
        help="Include both one- and two-unit UTF-16 characters in each typing round",
    )
    options = parser.parse_args()
    suffix = "?unicode" if options.unicode else ""
    prefix = "中文🙂" if options.unicode else ""
    if not Q.CGPreflightPostEventAccess():
        raise SystemExit(
            "Allow Accessibility for this terminal in System Settings first, then run it again"
        )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = tempfile.mkdtemp(prefix="sglive-probe-")
    browser = subprocess.Popen(
        [
            options.browser,
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-position=200,120",
            "--window-size=900,700",
            f"http://127.0.0.1:{server.server_port}/{suffix}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while "at" not in state and time.monotonic() < deadline:
            time.sleep(0.2)
        time.sleep(1)
        print("macOS", platform.mac_ver()[0], platform.machine())
        print("action how rounds taken twice app_active pointer_moved front_changed")
        for kind in ("click", "type", "scroll"):
            for how in (
                "public",
                "skylight",
                "skylight+primer",
                "skylight+active",
                "skylight+key",
            ):
                results = [
                    act(kind, how, browser.pid, f"{prefix}{n},")
                    for n in range(options.rounds)
                ]
                print(
                    kind,
                    how,
                    options.rounds,
                    sum(taken > 0 for taken, _, _, _ in results),
                    sum(taken > 1 for taken, _, _, _ in results),
                    sum(active for _, active, _, _ in results),
                    sum(moved for _, _, moved, _ in results),
                    sum(focus for _, _, _, focus in results),
                    flush=True,
                )
        print("clicks trusted", state["trusted"], "of", state["clicks"])
        print("clicks with user activation", state["activated"], "of", state["clicks"])
    finally:
        browser.terminate()
        browser.wait(10)
        server.shutdown()
        shutil.rmtree(profile, ignore_errors=True)


main()
