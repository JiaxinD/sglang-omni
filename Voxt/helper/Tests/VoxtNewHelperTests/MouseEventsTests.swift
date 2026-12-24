import CoreGraphics
import VoxtNewHelperKit
import XCTest
@testable import VoxtNewHelper

/// The events that a PointerRun posts, made but never posted here.
final class MouseEventsTests: XCTestCase {
    /// Unmarked, screen.watch would take them for the user's and stop the task.
    func testTheyAreMarkedAsOurs() throws {
        let point = CGPoint(x: 12, y: 34)
        for e in [MouseEvents.button(.mouseMoved, point), MouseEvents.button(.leftMouseDragged, point),
                  MouseEvents.button(.leftMouseDown, point, count: 2), MouseEvents.wheel(300, at: point)] {
            let e = try XCTUnwrap(e)
            XCTAssertTrue(InjectedEvent.isOurs(e.getIntegerValueField(.eventSourceUserData)))
            XCTAssertEqual(e.location, point)
            XCTAssertTrue(e.flags.isDisjoint(with: [.maskCommand, .maskShift, .maskControl, .maskAlternate]))
        }
    }

    func testASecondPressSaysSo() {
        XCTAssertEqual(MouseEvents.button(.leftMouseDown, .zero, count: 2)?.getIntegerValueField(.mouseEventClickState), 2)
    }

    func testDownIsNegativeOnTheWheel() throws {
        let e = try XCTUnwrap(MouseEvents.wheel(300, at: nil))
        XCTAssertEqual(e.getIntegerValueField(.scrollWheelEventPointDeltaAxis1), -300)
        XCTAssertEqual(e.getIntegerValueField(.scrollWheelEventScrollCount), 1)
    }
}
