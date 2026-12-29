"""Read-only: how much of an open menu is in SGLive's list of controls. Prints roles and counts, no names.

Run in examples/sglive on the Mac: python mac_menu_probe.py [seconds before it reads, 6]
"""

import sys
import time

from AppKit import NSWorkspace
from Foundation import NSDate, NSRunLoop
from Quartz import CGDisplayBounds, CGMainDisplayID

from gateway.desktop import accessibility as ax


def ancestry(element):
    chain = []
    while element is not None and len(chain) < 60:
        chain.append(element)
        element = ax.attribute(element, "AXParent")
    return chain


def layer_of(chain):
    """The outermost menu, dialog or inner frame of a web page around the focus."""
    layer = frame = None
    for element in chain:
        role = ax.attribute(element, "AXRole")
        if role == "AXWebArea":
            layer, frame = frame or layer, element
        elif role == "AXMenu" or ax.attribute(element, "AXSubrole") in ax.DIALOG_SUBROLES:
            layer = element
    return layer if frame is not None else None


def main():
    # Without the run loop the frontmost app would stay the terminal.
    wait = float(sys.argv[1]) if len(sys.argv) > 1 else 6
    NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(wait))
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    pid = app.processIdentifier()
    box = CGDisplayBounds(CGMainDisplayID())
    display = (
        box.origin.x,
        box.origin.y,
        box.origin.x + box.size.width,
        box.origin.y + box.size.height,
    )
    # The first read only wakes a browser's accessibility tree.
    ax.controls(pid, display)
    time.sleep(2)
    chain = ancestry(ax.focus(pid))
    layer = layer_of(chain)
    started = time.monotonic()
    listed = ax.controls(pid, display)
    print(f"app: {app.bundleIdentifier()}")
    print(f"list: {len(listed)} of at most {ax.MAX_CONTROLS}, {(time.monotonic() - started) * 1000:.0f} ms")
    print("focus and what is around it, inside out:")
    for element in chain:
        mark = "   <- would be read first" if layer is not None and element == layer else ""
        print("  ", ax.attribute(element, "AXRole"), ax.attribute(element, "AXSubrole") or "", mark)
    ax.MAX_CONTROLS, ax.MAX_VISITS, ax.TREE_BUDGET_SECONDS = 5000, 50000, 30
    everything = ax.controls(pid, display)
    print(f"on screen without the limits: {len(everything)}")
    if layer is None:
        print("no menu, dialog or frame has the focus")
        return
    inside = [c for c in everything if any(e == layer for e in ancestry(c["element"]))]
    kept = [c for c in inside if any(c["element"] == other["element"] for other in listed)]
    print(f"in the menu: {len(inside)} on screen, {len(kept)} of them in the list")


main()
