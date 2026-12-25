"""Tells when the user moves the mouse, clicks or presses a key."""

import math

import Quartz as Q
from gateway.desktop import macos_input

macos_input.EVENT_MASK |= 1 << Q.kCGEventMouseMoved | 1 << Q.kCGEventFlagsChanged


class Monitor(macos_input.InputMonitor):
    """The gateway's own monitor of the user's input, which here also counts a move of the mouse."""

    last = None

    def receive(self, proxy, kind, event, context) -> None:
        if kind not in (Q.kCGEventMouseMoved, Q.kCGEventFlagsChanged):
            return super().receive(proxy, kind, event, context)
        point = Q.CGEventGetLocation(event)
        ours = (
            Q.CGEventGetIntegerValueField(event, Q.kCGEventSourceUserData)
            == macos_input.MARKER
        )
        if kind == Q.kCGEventFlagsChanged:
            if not ours:
                self.generation += 1
                self.callback(False)
        elif self.last is None or ours:
            self.last = point
        elif math.dist((point.x, point.y), (self.last.x, self.last.y)) > 8:
            self.generation += 1
            self.callback(False)
