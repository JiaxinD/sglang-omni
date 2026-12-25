import CoreGraphics
import Foundation
import XCTest
@testable import VoxtNewHelperKit

/// The pointer by position. No event is posted here.
final class PointerTests: XCTestCase {
    private typealias Node = ScreenPressTests.Node
    private typealias Tree = ScreenPressTests.Tree

    /// Left of the main display, so that a mistake with the origin shows.
    private let display = CGRect(x: -1000, y: 0, width: 1000, height: 500)

    private func plan(_ action: String, control: Int? = nil, x: Double? = nil, y: Double? = nil, strokes: [[[Double]]]? = nil,
                      dy: Int? = nil, ms: Int? = nil) throws -> PointerPlan {
        try PointerPlan(ScreenTargetParams(view: "v", action: action, control: control, x: x, y: y, strokes: strokes, dy: dy, ms: ms),
                        controls: 2, display: display)
    }

    // MARK: What is asked for

    func testPlans() throws {
        XCTAssertEqual(try plan("click", control: 2), .click(.control(1), times: 1, hold: nil))
        XCTAssertTrue(try plan("click", control: 2).isPlain)
        XCTAssertFalse(try plan("double_click", control: 2).isPlain)
        XCTAssertFalse(try plan("click", control: 2, ms: 900).isPlain)
        XCTAssertEqual(try plan("click", x: 500, y: 100, ms: 900), .click(.point(CGPoint(x: -500, y: 50)), times: 1, hold: 0.9))
        XCTAssertEqual(try plan("double_click", x: 0, y: 0), .click(.point(CGPoint(x: -1000, y: 0)), times: 2, hold: nil))
        XCTAssertEqual(try plan("click", x: 1000, y: 1000).spots, [.point(CGPoint(x: -1, y: 499))], "still on the display")
        XCTAssertEqual(try plan("scroll", dy: -30), .scroll(-30, at: nil))
        XCTAssertEqual(try plan("scroll", x: 500, y: 100, dy: 30), .scroll(30, at: CGPoint(x: -500, y: 50)))
        let drag = try plan("drag", strokes: [[[0, 0], [100, 100], [200, 0]], [[500, 0], [600, 0]]])
        XCTAssertEqual(drag.spots, [(-1000, 0), (-800, 0), (-500, 0), (-400, 0)].map { .point(CGPoint(x: $0.0, y: $0.1)) }, "both ends of each stroke")
    }

    func testWhatIsNoPlan() {
        let dot: [Double] = [1, 1]
        for (why, bad) in [
            ("unknown", { try self.plan("press") }), ("no place", { try self.plan("click") }), ("two places", { try self.plan("click", control: 1, x: 1, y: 1) }),
            ("no such control", { try self.plan("click", control: 3) }), ("half a point", { try self.plan("click", x: 1) }),
            ("off the display", { try self.plan("click", x: 1000.5, y: 1) }), ("not a number", { try self.plan("click", x: .nan, y: 1) }),
            ("too long", { try self.plan("click", x: 1, y: 1, ms: 3001) }), ("no time", { try self.plan("click", x: 1, y: 1, ms: 0) }),
            ("ms of a drag", { try self.plan("drag", strokes: [[dot, dot]], ms: 5) }), ("no strokes", { try self.plan("drag") }),
            ("a dot", { try self.plan("drag", strokes: [[dot]]) }), ("no point", { try self.plan("drag", strokes: [[dot, [1]]]) }),
            ("11 strokes", { try self.plan("drag", strokes: Array(repeating: [dot, dot], count: 11)) }),
            ("2049 points", { try self.plan("drag", strokes: [Array(repeating: dot, count: 2049)]) }),
            ("a drag off the display", { try self.plan("drag", strokes: [[dot, [1, -1]]]) }),
            ("no way", { try self.plan("scroll") }), ("nowhere", { try self.plan("scroll", dy: 0) }), ("too far", { try self.plan("scroll", dy: .min) }),
            ("half a place", { try self.plan("scroll", x: 1, dy: 5) }), ("a control", { try self.plan("scroll", control: 1, dy: 5) }),
        ] as [(String, () throws -> PointerPlan)] {
            XCTAssertThrowsError(try bad(), why) { XCTAssertEqual(($0 as? RPCError)?.code, Code.badRequest, why) }
        }
    }

    // MARK: What is at a point

    /// A row with a Delete button in it, on a display that begins at 0, 0.
    private var nodes: [String: Node] {
        [
            "window": Node(role: "AXWindow"),
            "web": Node(role: "AXWebArea", parent: "window"),
            "row": Node(role: "AXRow", name: "Mail 1", parent: "web", rect: CGRect(x: 0, y: 100, width: 400, height: 40)),
            "delete": Node(role: "AXButton", name: "Delete", parent: "row", rect: CGRect(x: 100, y: 110, width: 40, height: 20)),
            "icon": Node(role: "AXImage", parent: "delete"),
            "popup": Node(role: "AXButton", name: "Pay", parent: "web"),
        ]
    }

    private func reach(_ x: Double, _ y: Double, hit: String?, acted: Bool = false, in nodes: [String: Node]? = nil,
                       owner: WindowOwner? = WindowOwner(pid: 5, name: "Mail"), pid: Int = 5) -> Result<SpotFound<String>, ScreenMiss> {
        let listed = [("row", "row", "Mail 1", [0, 100, 400, 140]), ("delete", "button", "Delete", [100, 110, 140, 130])].map {
            ListedControl(control: ScreenControl(role: $0.1, name: $0.2, rect: $0.3), element: $0.0)
        }
        return PointerRules.reach(PointerPlace(point: CGPoint(x: x, y: y), owner: owner, app: 5, hide: 9), listed, acted: acted, presses: true,
                                  in: Tree(nodes: nodes ?? self.nodes), display: CGRect(x: 0, y: 0, width: 800, height: 600), hit: { _ in hit }, pid: { _ in pid })
    }

    private func miss(_ found: Result<SpotFound<String>, ScreenMiss>) -> ScreenMiss? {
        if case .failure(let miss) = found { return miss }
        return nil
    }

    func testAPointOnAListedControl() throws {
        let found = try reach(120, 120, hit: "icon").get()
        XCTAssertEqual(found.element, "delete", "the smallest control there")
        XCTAssertEqual(found.labels, ["Delete"])
        XCTAssertTrue(found.listed)
        XCTAssertEqual(found.via, ScreenVia.mouse)

        var moved = nodes
        moved["delete"]?.rect.origin.y = 150
        XCTAssertEqual(miss(reach(120, 120, hit: "row", in: moved)), .moved)
        var renamed = nodes
        renamed["delete"]?.name = "Restore"
        XCTAssertEqual(miss(reach(120, 120, hit: "delete", in: renamed)), .moved)
    }

    /// Before any act the picture tells whether the cover was there at the look.
    func testACoverOverAListedControl() throws {
        let found = try reach(120, 120, hit: "popup").get()
        XCTAssertFalse(found.listed, "so its pixels are compared")
        XCTAssertEqual(found.labels, ["Delete", "Pay"])
        XCTAssertEqual(miss(reach(120, 120, hit: "popup", acted: true)), .covered)
        XCTAssertEqual(try reach(120, 120, hit: nil).get().labels, ["Delete"], "an app that has nothing there still has the list's name")
    }

    /// The app answers with the row around both buttons, so either can take the press.
    func testButtonsThatOverlapAreAllJudged() throws {
        var nodes = nodes
        nodes["all"] = Node(role: "AXButton", name: "Delete account", parent: "row", rect: CGRect(x: 90, y: 105, width: 200, height: 30))
        nodes["delete"]?.name = "Details"
        let listed = [("delete", "Details", [100, 110, 140, 130]), ("all", "Delete account", [90, 105, 290, 135])].map {
            ListedControl(control: ScreenControl(role: "button", name: $0.1, rect: $0.2), element: $0.0)
        }
        func labels(presses: Bool, hit: String) throws -> [String] {
            let place = PointerPlace(point: CGPoint(x: 120, y: 120), owner: WindowOwner(pid: 5, name: "Mail"), app: 5, hide: 9)
            return try PointerRules.reach(place, listed, acted: false, presses: presses, in: Tree(nodes: nodes),
                                          display: CGRect(x: 0, y: 0, width: 800, height: 600), hit: { _ in hit }, pid: { _ in 5 }).get().labels
        }
        XCTAssertTrue(try labels(presses: true, hit: "row").contains("Delete account"))
        XCTAssertEqual(try labels(presses: true, hit: "row").first, "Details")
        XCTAssertEqual(try labels(presses: true, hit: "delete"), ["Details"], "the app says which one it is")
        XCTAssertFalse(try labels(presses: false, hit: "row").contains("Delete account"), "a drag presses neither")
    }

    func testAPointOnNoListedControl() throws {
        let popup = try reach(600, 300, hit: "popup").get()
        XCTAssertFalse(popup.listed)
        XCTAssertEqual(popup.labels, ["Pay"])
        XCTAssertEqual(try reach(600, 300, hit: nil).get().labels, [])
    }

    /// The card says what a drag takes and where it ends.
    func testTheEndsOfADrag() {
        let found = [["Report"], ["Trash"], [], ["Trash", "Dock"]].map { SpotFound<String>(labels: $0, point: .zero, element: nil, listed: false, presses: []) }
        let drag = ScreenTargetResult(target: "t", found, drag: true)
        XCTAssertEqual(drag.labels, ["Report"])
        XCTAssertEqual(drag.ends, ["Trash", "Dock"])
        let click = ScreenTargetResult(target: "t", Array(found[..<1]))
        XCTAssertEqual(click.labels, ["Report"])
        XCTAssertNil(click.ends)
    }

    func testWhatStaysTheSame() throws {
        let tree = Tree(nodes: nodes.merging(["other": Node(role: "AXButton", name: "Pay", parent: "web"),
                                              "text": Node(role: "AXStaticText", name: "Pay", parent: "popup")]) { a, _ in a })
        func spot(_ hit: String?, _ labels: [String]) -> SpotFound<String> { SpotFound(labels: labels, point: .zero, element: hit, listed: false, presses: []) }
        func same(_ now: SpotFound<String>, _ then: SpotFound<String>, nested: Bool = true) -> Bool { PointerRules.same(now, as: then, nested: nested, in: tree) }
        XCTAssertTrue(same(spot("popup", ["Pay"]), spot("popup", ["Pay"])))
        XCTAssertFalse(same(spot("other", ["Pay"]), spot("popup", ["Pay"])), "the same name on another element")
        XCTAssertTrue(same(spot("text", ["Pay"]), spot("popup", ["Pay"])))
        XCTAssertFalse(same(spot("text", ["Pay"]), spot("popup", ["Pay"]), nested: false))
        XCTAssertFalse(same(spot("text", ["Pay"]), spot("popup", ["OK"])), "a name that nobody judged")
        XCTAssertFalse(same(spot("popup", []), spot("web", [])), "a control is not the page around it")
        XCTAssertTrue(same(spot(nil, []), spot(nil, [])))
        XCTAssertFalse(same(spot("popup", ["Pay"]), spot(nil, ["Pay"])))
    }

    func testAMousePressOfAListedControl() {
        let listed = ListedControl(control: ScreenControl(role: "button", name: "Delete", rect: [100, 110, 140, 130]), element: "delete")
        var able = nodes
        able["delete"]?.actions = .names(["AXPress"])
        let found = PressRules.find(listed, in: Tree(nodes: able), display: CGRect(x: 0, y: 0, width: 800, height: 600), mouse: true, hit: { _ in "delete" })
        XCTAssertEqual(try? found.get().via, ScreenVia.mouse, "a press action is no double click")
    }

    func testWhoseWindow() {
        XCTAssertNil(PointerRules.blocked(WindowOwner(pid: 5, name: "Mail"), hide: 9))
        XCTAssertEqual(PointerRules.blocked(WindowOwner(pid: 9, name: "Voxt"), hide: 9), .ownWindow)
        XCTAssertEqual(PointerRules.blocked(WindowOwner(pid: 5, name: "SecurityAgent"), hide: 9), .password)
        XCTAssertEqual(PointerRules.blocked(nil, hide: 9), .nobody)
    }

    /// A look lists a combo box as a dropdown, but the user types there: the focus must follow a click on it.
    func testAClickOnATextField() throws {
        var nodes = nodes
        for (role, field) in [("AXComboBox", true), ("AXTextField", true), ("AXPopUpButton", false), ("AXButton", false)] {
            nodes["delete"]?.role = role
            nodes["popup"]?.role = role
            let kind = try XCTUnwrap(ScreenRules.kind(role: role, subrole: ""))
            let listed = ListedControl(control: ScreenControl(role: kind, name: "Delete", rect: [100, 110, 140, 130]), element: "delete")
            let found = PressRules.find(listed, in: Tree(nodes: nodes), display: CGRect(x: 0, y: 0, width: 800, height: 600), hit: { _ in "delete" })
            XCTAssertEqual(try SpotFound(found.get(), element: "delete").field, field ? "delete" : nil, role)
            XCTAssertEqual(try reach(600, 300, hit: "popup", in: nodes).get().field, field ? "popup" : nil, "\(role) that is not listed")
        }
        nodes["popup"]?.role = "AXTextArea"
        nodes["words"] = Node(role: "AXStaticText", name: "Dear Ann", parent: "popup")
        nodes["clear"] = Node(role: "AXButton", parent: "popup")
        XCTAssertEqual(try reach(600, 300, hit: "words", in: nodes).get().field, "popup", "the text in it")
        XCTAssertNil(try reach(600, 300, hit: "clear", in: nodes).get().field, "a button in it")
        XCTAssertNil(try reach(600, 300, hit: "web", in: nodes).get().field)
    }

    /// The question before an act names the app of the look, so nothing happens in another one.
    func testAPointInAnotherAppsWindow() throws {
        let slack = WindowOwner(pid: 77, name: "Slack"), macOS = WindowOwner(pid: 1, name: "Window Server")
        XCTAssertEqual(miss(reach(600, 300, hit: "popup", owner: slack, pid: 77)), .otherApp)
        XCTAssertEqual(miss(reach(600, 300, hit: nil, owner: slack)), .otherApp)
        XCTAssertEqual(miss(reach(120, 120, hit: "popup", owner: slack, pid: 77)), .otherApp, "over a listed control")
        XCTAssertEqual(miss(reach(600, 300, hit: "popup", owner: WindowOwner(pid: 9, name: "Voxt"))), .ownWindow)
        XCTAssertEqual(try reach(600, 300, hit: "popup", owner: macOS).get().labels, ["Pay"], "the app's own menu bar")
        XCTAssertEqual(miss(reach(600, 300, hit: "popup", owner: macOS, pid: 77)), .otherApp, "another app's icon in the menu bar")
        XCTAssertEqual(miss(reach(600, 300, hit: nil, owner: macOS)), .otherApp)
        XCTAssertTrue(try reach(120, 120, hit: "delete", owner: slack).get().listed, "a panel that macOS draws for the app")
    }

    func testWhereAScrollGoes() throws {
        let target = try XCTUnwrap(ScreenTarget(pid: 5, windows: [(id: 1, bounds: CGRect(x: 100, y: 100, width: 200, height: 200))], focused: nil,
                                                displays: [(id: 1, bounds: CGRect(x: 0, y: 0, width: 800, height: 600))]))
        let middle = CGPoint(x: 200, y: 200), inside = CGPoint(x: 110, y: 110)
        func goes(_ pointer: CGPoint?, to asked: CGPoint? = nil, _ owners: [CGPoint: Int]) -> Result<CGPoint?, ScreenMiss> {
            PointerRules.scrollPoint(asked: asked, pointer: pointer, target: target, owner: { owners[$0] ?? 5 })
        }
        XCTAssertEqual(goes(inside, [:]), .success(nil))
        XCTAssertEqual(goes(CGPoint(x: 700, y: 500), [:]), .success(middle), "outside the window")
        XCTAssertEqual(goes(inside, [inside: 9]), .success(middle), "over Voxt")
        XCTAssertEqual(goes(inside, [inside: 9, middle: 9]), .failure(.noScroll))
        XCTAssertEqual(goes(nil, [:]), .success(middle))
        let list = CGPoint(x: 280, y: 120)
        XCTAssertEqual(goes(inside, to: list, [:]), .success(list), "what was asked for, not what the pointer is on")
        XCTAssertEqual(goes(inside, to: list, [list: 9]), .failure(.notItsWindow), "another app is there")
    }

    // MARK: The pixels

    private func image(_ dots: [CGRect], gray: Double = 0) throws -> CGImage {
        let context = try XCTUnwrap(CGContext(data: nil, width: 400, height: 200, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 400, height: 200))
        context.setFillColor(red: gray, green: gray, blue: gray, alpha: 1)
        // From the top, as the screen counts.
        for dot in dots { context.fill(CGRect(x: dot.minX, y: 200 - dot.maxY, width: dot.width, height: dot.height)) }
        return try XCTUnwrap(context.makeImage())
    }

    /// The first act of a reply opened another page, and the second was planned on the page before.
    func testAPlaceIsComparedAlsoAfterAnActOfTheSameLook() throws {
        let page = try image([]), next = try image([CGRect(x: 40, y: 40, width: 20, height: 20)])
        func spot(_ x: CGFloat, listed: Bool) -> SpotFound<String> {
            SpotFound(labels: ["Send"], point: CGPoint(x: x - 800, y: 100), element: "send", listed: listed, presses: [])
        }
        func redrawn(_ now: CGImage?, _ spots: SpotFound<String>...) -> ScreenMiss? {
            PointerRules.redrawn(page, { now }, at: spots, display: CGRect(x: -800, y: 0, width: 800, height: 400))
        }
        XCTAssertNil(redrawn(next, spot(100, listed: true)), "its name was checked")
        XCTAssertEqual(redrawn(next, spot(100, listed: false)), .redrawn)
        XCTAssertNil(redrawn(next, spot(600, listed: false)), "the change is elsewhere")
        XCTAssertEqual(redrawn(next, spot(600, listed: false), spot(100, listed: false)), .redrawn, "the end of a drag")
        XCTAssertEqual(redrawn(nil, spot(600, listed: false)), .noPicture)
        XCTAssertNil(redrawn(nil, spot(100, listed: true)), "it needs no picture")
    }

    /// The picture has half as many pixels as the display has points.
    func testPixelsAroundAPoint() throws {
        let before = try image([])
        func same(_ dot: CGRect, gray: Double = 0, around point: CGPoint = CGPoint(x: 100, y: 100)) throws -> Bool {
            ScreenPixels.same(before, try image([dot], gray: gray), around: point, display: CGSize(width: 800, height: 400))
        }
        XCTAssertTrue(try same(.zero))
        XCTAssertFalse(try same(CGRect(x: 50, y: 50, width: 10, height: 10)))
        XCTAssertTrue(try same(CGRect(x: 50, y: 50, width: 1, height: 12)), "a caret")
        XCTAssertTrue(try same(CGRect(x: 50, y: 50, width: 10, height: 10), gray: 0.95), "the noise of a shadow")
        XCTAssertTrue(try same(CGRect(x: 80, y: 50, width: 40, height: 40)), "outside the box")
        XCTAssertTrue(try same(CGRect(x: 50, y: 140, width: 10, height: 10)), "below it, not above")
        XCTAssertFalse(try same(CGRect(x: 390, y: 190, width: 10, height: 10), around: CGPoint(x: 799, y: 399)), "in a corner")
    }

    // MARK: The events

    /// One act whose time passes only when it sleeps.
    private final class Run {
        lazy var gate = PressGate(prompt: { self.asks })
        /// macOS shows a dialog of its own.
        var asks = false
        var events: [PointerEvent] = []
        var answers: [ScreenActResult] = []
        var slept = 0.0
        var at: (Run) -> Void = { _ in }
        lazy var run = PointerRun(gate: gate, job: "a", post: { self.events.append($0) }, sleep: {
            self.slept += $0
            self.at(self)
        })

        init(_ at: @escaping (Run) -> Void = { _ in }) throws {
            self.at = at
            gate.watch(true)
            try gate.begin("a") { self.answers.append($0) }
        }

        func click(times: Int = 1, hold: Double? = nil, before: ((Int) -> Result<CGPoint, ScreenMiss>)? = nil) {
            let before = before ?? { _ in .success(self.p) }
            gate.finish("a", run.click(at: p, times: times, hold: hold, before: before))
        }
        func drag(_ strokes: [[CGPoint]], before: (Int) -> ScreenMiss? = { _ in nil }) { gate.finish("a", run.drag(strokes, before: before)) }
        var result: String? { answers.count == 1 ? answers[0].result : nil }
        var held: Bool {
            events.reduce(false) { held, event in
                switch event {
                case .down: true
                case .up: false
                default: held
                }
            }
        }
        let p = CGPoint(x: 10, y: 20)
    }

    private let a = CGPoint(x: 0, y: 0), b = CGPoint(x: 160, y: 0)

    func testClicks() throws {
        let one = try Run()
        one.click()
        XCTAssertEqual(one.events, [.move(one.p), .down(one.p, count: 1), .up(one.p, count: 1)])
        XCTAssertEqual(one.result, ScreenOutcome.done)
        XCTAssertEqual(one.slept, 0.23, accuracy: 0.001)

        let two = try Run()
        two.click(times: 2)
        XCTAssertEqual(two.events.dropFirst(), [.down(two.p, count: 1), .up(two.p, count: 1), .down(two.p, count: 2), .up(two.p, count: 2)])

        let long = try Run()
        long.click(hold: 1.5)
        XCTAssertEqual(long.slept, 1.65, accuracy: 0.001)
    }

    func testTheHoverIsCheckedAgain() throws {
        let covered = try Run()
        covered.click(before: { _ in .failure(.covered) })
        XCTAssertEqual(covered.events, [.move(covered.p)])
        XCTAssertEqual(covered.result, ScreenOutcome.viewChanged)
        let slid = try Run()
        slid.click(before: { _ in .success(self.b) })
        XCTAssertEqual(slid.events.last, .up(b, count: 1), "where the control is after the hover")
    }

    /// The first press of a double click can open a payment page with a button at the same place.
    func testTheSecondPressIsCheckedToo() throws {
        let run = try Run()
        run.click(times: 2, before: { $0 == 1 ? .success(run.p) : .failure(.relabelled) })
        XCTAssertEqual(run.events, [.move(run.p), .down(run.p, count: 1), .up(run.p, count: 1)])
        XCTAssertEqual(run.result, ScreenOutcome.unsure, "one press went out")
    }

    func testADrag() throws {
        let straight = try Run()
        straight.drag([[a, b]])
        XCTAssertEqual(straight.events.count, 19)
        XCTAssertEqual(Array(straight.events.prefix(3)), [.move(a), .down(a, count: 1), .drag(CGPoint(x: 10, y: 0))])
        XCTAssertEqual(Array(straight.events.suffix(2)), [.drag(b), .up(b, count: 1)])
        XCTAssertEqual(straight.result, ScreenOutcome.done)

        let drawing = try Run()
        drawing.drag([[a, b], [b, a]])
        XCTAssertEqual(drawing.events.filter { $0 == .up(b, count: 1) || $0 == .up(a, count: 1) }.count, 2)
        XCTAssertFalse(drawing.held)
        XCTAssertEqual(PointerRun.path(Array(repeating: a, count: 40)).count, 39, "a curve brings its own steps")
    }

    /// The button comes up as soon as macOS asks something, and the act says why.
    func testADialogOfMacOSLetsTheButtonGo() throws {
        let long = try Run { $0.asks = $0.slept > 0.5 }
        long.click(hold: 3)
        XCTAssertLessThan(long.slept, 0.65)
        let drag = try Run { $0.asks = $0.slept > 0.3 }
        drag.drag([[a, b]])
        XCTAssertLessThan(drag.events.count, 19)
        for run in [long, drag] {
            XCTAssertFalse(run.held)
            XCTAssertEqual(run.result, ScreenOutcome.unsure)
            XCTAssertEqual(run.answers.first?.reason, ScreenReason.systemPrompt)
        }
        let early = try Run { $0.asks = true }
        early.click()
        XCTAssertEqual(early.events, [.move(early.p)])
        XCTAssertEqual(early.result, ScreenOutcome.viewChanged)
        XCTAssertEqual(early.answers.first?.reason, ScreenReason.systemPrompt)
        let stopped = try Run { if $0.slept > 0.2 { $0.gate.cancel("a") } }
        stopped.click(hold: 1)
        XCTAssertNotEqual(stopped.answers.first?.reason, ScreenReason.systemPrompt)
    }

    /// The first stroke is on the screen, so the second one's miss is not "not done".
    func testAMissBetweenTwoStrokes() throws {
        let run = try Run()
        run.drag([[a, b], [b, a]], before: { $0 == 1 ? .relabelled : nil })
        XCTAssertEqual(run.result, ScreenOutcome.unsure)
        XCTAssertEqual(run.events.last, .move(b))
        XCTAssertFalse(run.held)
    }

    /// Whatever ends an act, and whenever: the button is up, nothing follows,
    /// and only an act that posted no press is refused.
    func testTheButtonAlwaysComesUp() throws {
        for (name, end) in [
            ("a stop", { _ = $0.gate.cancel("a") }), ("the user's input", { _ = $0.gate.userInput() }),
            ("the end of the watch", { $0.gate.watch(false) }), ("the helper's exit", { $0.gate.close() }),
        ] as [(String, (Run) -> Void)] {
            for (kind, start) in [
                ("click", { $0.click() }), ("double click", { $0.click(times: 2) }), ("long press", { $0.click(hold: 3) }),
                ("drag", { [a, b] in $0.drag([[a, b], [b, a]]) }),
            ] as [(String, (Run) -> Void)] {
                for sleep in 1...40 {
                    var sleeps = 0
                    var before = 0
                    let run = try Run { run in
                        sleeps += 1
                        guard sleeps == sleep else { return }
                        before = run.events.filter { if case .up = $0 { false } else { true } }.count
                        end(run)
                    }
                    start(run)
                    guard sleeps >= sleep else { break }
                    let where_ = "\(name) at sleep \(sleep) of a \(kind)"
                    XCTAssertFalse(run.held, where_)
                    XCTAssertEqual(run.events.filter { if case .up = $0 { false } else { true } }.count, before, "\(where_): nothing follows")
                    let pressed = run.events.contains { if case .down = $0 { true } else { false } }
                    XCTAssertEqual(run.events.filter { if case .down = $0 { true } else { false } }.count,
                                   run.events.filter { if case .up = $0 { true } else { false } }.count, where_)
                    let result = try XCTUnwrap(run.result, where_)
                    if pressed {
                        XCTAssertTrue([ScreenOutcome.unsure, ScreenOutcome.done].contains(result), where_)
                    } else {
                        XCTAssertTrue([ScreenOutcome.refused, ScreenOutcome.failed].contains(result), where_)
                    }
                }
            }
        }
    }

    func testAStopReleasesWhereTheDragIs() throws {
        let run = try Run { if $0.events.last == .drag(CGPoint(x: 50, y: 0)) { _ = $0.gate.cancel("a") } }
        run.drag([[a, b]])
        XCTAssertEqual(run.events.last, .up(CGPoint(x: 50, y: 0), count: 1))
    }

    func testAScroll() throws {
        let run = try Run()
        run.gate.finish("a", run.run.scroll(300, at: b) { point in
            XCTAssertEqual(point, self.b)
            XCTAssertEqual(run.events, [.move(self.b)], "checked after the hover")
            return nil
        })
        XCTAssertEqual(run.events, [.move(b), .scroll(300, at: b)])
        let covered = try Run()
        covered.gate.finish("a", covered.run.scroll(300, at: b) { _ in .notItsWindow })
        XCTAssertEqual(covered.events, [.move(b)], "the hover opened something of another app")
        XCTAssertEqual(covered.result, ScreenOutcome.failed)
        let here = try Run()
        here.gate.finish("a", here.run.scroll(300, at: nil) { _ in .notItsWindow })
        XCTAssertEqual(here.events, [.scroll(300, at: nil)], "where the pointer is already")
        let stopped = try Run()
        _ = stopped.gate.userInput()
        stopped.gate.finish("a", stopped.run.scroll(300, at: b) { _ in nil })
        XCTAssertEqual(stopped.events, [])
        XCTAssertEqual(stopped.result, ScreenOutcome.refused)
    }
}
