"""Temporary check: click one listed button repeatedly while the real pointer overlay rests on it."""
import asyncio, io, json, os, subprocess, sys, time
import AppKit, objc
import Quartz as Q
from gateway import accessibility as ax
from gateway.bar import BarProcess
from gateway.macos import DesktopPage, InputMonitor
from PIL import Image, ImageChops

COUNT = "/tmp/mac_check_count"
TITLE = "SGLive click check"


class Counter(AppKit.NSObject):
    def pressed_(self, sender):
        n = int(open(COUNT).read()) + 1
        open(COUNT, "w").write(str(n))


def fixture():
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
    w = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        ((0, 0), (500, 300)), AppKit.NSWindowStyleMaskTitled, AppKit.NSBackingStoreBuffered, False)
    w.setTitle_(TITLE)
    counter = Counter.new()
    b = AppKit.NSButton.buttonWithTitle_target_action_("Press me", counter, "pressed:")
    b.setFrame_(((150, 120), (200, 40)))
    w.contentView().addSubview_(b)
    w.center(); w.makeKeyAndOrderFront_(None); app.activateIgnoringOtherApps_(True); app.run()


def count():
    return int(open(COUNT).read())


async def run():
    open(COUNT, "w").write("0")
    monitor = InputMonitor(lambda escape: None)
    win = subprocess.Popen([sys.executable, "-m", "tests.mac_check", "--fixture"])
    proc = subprocess.Popen([sys.executable, "-m", "gateway.bar_macos", "--cursor"], stdin=subprocess.PIPE)
    bar = BarProcess(proc)
    results = {}
    try:
        page = DesktopPage(monitor, proc.pid)
        for _ in range(100):
            await asyncio.sleep(0.2)
            target = page.foreground()
            if target.pid == win.pid and target.window and TITLE in await page.title():
                break
        else:
            raise SystemExit(f"window not in front: {await page.title()}")
        await asyncio.sleep(1)
        target = page.foreground()
        control = next(c for c in await page.elements(target) if c["name"] == "Press me")
        x1, y1, x2, y2 = control["rect"]; w, h = target.size
        action = lambda: {"action": "click", "x": round(500 * (x1 + x2) / w), "y": round(500 * (y1 + y2) / h)}
        point = target.point(action()["x"], action()["y"])
        print("display", target.display, "button", control["rect"], "point", point)
        clean = await page.screenshot(target=target)
        bar.send({"type": "session_state", "connected": True, "desktop_point": (point[0] - 200, point[1] - 100)})
        await asyncio.sleep(1.5)
        for name, listed in (("listed", control), ("listed", control), ("listed", control), ("pointer", None), ("pointer", None)):
            before = count(); a = action()
            try:
                r = await page.act(target, a, listed)
            except Exception as e:
                r = repr(e)
            await asyncio.sleep(0.3)
            bar.send({"type": "action", "status": "succeeded", "step": 0, "action": {"action": "click"}, "desktop_point": point})
            await asyncio.sleep(0.8)
            print("CLICK", name, "count", before, "->", count(), r)
            results.setdefault("clicks", []).append(count() - before)
        over = [dict(i["kCGWindowBounds"]) for i in Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionOnScreenOnly, 0)
                if i["kCGWindowOwnerPID"] == proc.pid]
        results["overlay_on_point"] = any(b["X"] <= point[0] <= b["X"] + b["Width"] and b["Y"] <= point[1] <= b["Y"] + b["Height"]
                                          and b["Width"] < 100 for b in over)
        el = ax.hit(*point)
        results["hit"] = [ax.attribute(el, "AXRole"), ax.label(el)] if el else None
        subprocess.run(["screencapture", "-x", "/tmp/mac_full.png"])
        hidden = await page.screenshot(target=target); open("/tmp/mac_model.jpg", "wb").write(hidden)
        shown = await DesktopPage(monitor, None).screenshot(target=target); open("/tmp/mac_shown.jpg", "wb").write(shown)
        px, py = target.image_point(point); box = (int(px) - 5, int(py) - 5, int(px) + 30, int(py) + 40)
        crop = lambda b: Image.open(io.BytesIO(b)).convert("L").crop(box)
        differ = lambda a, b: max(ImageChops.difference(crop(a), crop(b)).getdata())
        results["model_view_vs_clean"] = differ(hidden, clean)
        results["model_view_vs_overlay_shown"] = differ(hidden, shown)
        results["bar_alive"] = proc.poll() is None
    finally:
        bar.close(); win.terminate(); win.wait(timeout=5); monitor.stop()
    print("RESULT", json.dumps(results, default=str))
    ok = results["clicks"] == [1] * 5 and results["overlay_on_point"] and results["hit"] == ["AXButton", "Press me"]
    print("PASS" if ok else "FAIL"); sys.exit(not ok)


if __name__ == "__main__":
    fixture() if "--fixture" in sys.argv else asyncio.run(run())
