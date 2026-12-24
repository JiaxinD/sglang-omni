import CoreGraphics
import Foundation
import VoxtNewHelperKit

/// Posts a PointerRun's events as real ones of the mouse, marked as Voxt's own.
final class MouseEvents: Sendable {
    // Note (Jiaxin Deng): made before the button goes down, because a button that cannot come up blocks the user's mouse.
    private nonisolated(unsafe) let spare: CGEvent

    /// nil: macOS makes no events.
    init?() {
        guard let up = Self.button(.leftMouseUp, .zero, count: 1) else { return nil }
        spare = up
    }

    func post(_ event: PointerEvent) {
        switch event {
        case .move(let point): Self.button(.mouseMoved, point)?.post(tap: .cghidEventTap)
        case .down(let point, let count): Self.button(.leftMouseDown, point, count: count)?.post(tap: .cghidEventTap)
        case .drag(let point): Self.button(.leftMouseDragged, point)?.post(tap: .cghidEventTap)
        case .up(let point, let count):
            spare.location = point
            (Self.button(.leftMouseUp, point, count: count) ?? spare).post(tap: .cghidEventTap)
        case .scroll(let dy, let point): Self.wheel(dy, at: point)?.post(tap: .cghidEventTap)
        }
    }

    static func button(_ type: CGEventType, _ point: CGPoint, count: Int? = nil) -> CGEvent? {
        guard let e = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: point, mouseButton: .left) else { return nil }
        e.flags = []
        e.setIntegerValueField(.eventSourceUserData, value: InjectedEvent.marker)
        if let count { e.setIntegerValueField(.mouseEventClickState, value: Int64(count)) }
        return e
    }

    static func wheel(_ dy: Int, at point: CGPoint?) -> CGEvent? {
        guard let e = CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 1, wheel1: Int32(clamping: -dy), wheel2: 0, wheel3: 0) else { return nil }
        e.flags = []
        e.setIntegerValueField(.eventSourceUserData, value: InjectedEvent.marker)
        // Mos, an app that smooths the mouse wheel, takes an event without this count for the wheel, and nothing scrolls.
        e.setIntegerValueField(.scrollWheelEventScrollCount, value: 1)
        if let point { e.location = point }
        return e
    }
}
