import CoreGraphics
import Foundation

// The pointer by position, pure so that it is tested. Ported from SGLive's Python driver
// (examples/sglive/gateway: desktop/macos.py, executor/checks.py and targets.py).

/// What a pointer action does, in global points.
public enum PointerPlan: Equatable, Sendable {
    /// hold is in seconds, nil for a plain click.
    case click(PointerSpot, times: Int, hold: Double?)
    case drag([[CGPoint]])
    /// Pixels, positive is down. at: what to scroll, nil for scrollPoint to choose.
    case scroll(Int, at: CGPoint?)

    /// Both ends of each are checked before the user is asked, and Chromium can take 200 ms for one.
    static let maxStrokes = 10
    static let maxPoints = 2048
    static let maxScroll = 100_000
    static let holdMs = 1...3000

    /// controls is how many the view lists.
    public init(_ p: ScreenTargetParams, controls: Int, display: CGRect) throws {
        guard p.ms == nil || p.action == ScreenAction.click else { throw RPCError(Code.badRequest, "Only a click takes ms") }
        switch p.action {
        case ScreenAction.click, ScreenAction.doubleClick:
            let hold = try p.ms.map { ms -> Double in
                guard Self.holdMs.contains(ms) else { throw RPCError(Code.badRequest, "ms must be 1 to 3000") }
                return Double(ms) / 1000
            }
            self = .click(try Self.spot(p, controls: controls, display: display), times: p.action == ScreenAction.click ? 1 : 2, hold: hold)
        case ScreenAction.drag:
            let strokes = p.strokes ?? []
            guard !strokes.isEmpty, strokes.count <= Self.maxStrokes, strokes.allSatisfy({ $0.count >= 2 }),
                  strokes.reduce(0, { $0 + $1.count }) <= Self.maxPoints else {
                throw RPCError(Code.badRequest, "A drag takes 1 to 10 strokes of at least 2 points, 2048 points in all")
            }
            self = .drag(try strokes.map { try $0.map { point in
                guard point.count == 2 else { throw RPCError(Code.badRequest, "A point is [x, y]") }
                return try Self.point(point[0], point[1], display)
            } })
        case ScreenAction.scroll:
            guard let dy = p.dy, dy != 0, (-Self.maxScroll...Self.maxScroll).contains(dy) else {
                throw RPCError(Code.badRequest, "A scroll takes dy, at most 100000 pixels up or down")
            }
            switch (p.control, p.x, p.y) {
            case (nil, nil, nil): self = .scroll(dy, at: nil)
            case (nil, let x?, let y?): self = .scroll(dy, at: try Self.point(x, y, display))
            default: throw RPCError(Code.badRequest, "A scroll takes x and y, or neither")
            }
        default:
            throw RPCError(Code.badRequest, "Unknown action")
        }
    }

    /// Whether the control's own press action does the same.
    public var isPlain: Bool {
        if case .click(.control, times: 1, hold: nil) = self { return true }
        return false
    }

    /// Whether the app judges the page under it: nobody does for a drag.
    public var presses: Bool {
        if case .click = self { return true }
        return false
    }

    /// Where the button goes down or up; of a drag, both ends of each stroke in turn.
    public var spots: [PointerSpot] {
        switch self {
        case .click(let spot, _, _): return [spot]
        case .drag(let strokes): return strokes.flatMap { [.point($0[0]), .point($0[$0.count - 1])] }
        case .scroll: return []
        }
    }

    private static func spot(_ p: ScreenTargetParams, controls: Int, display: CGRect) throws -> PointerSpot {
        switch (p.control, p.x, p.y) {
        case (let number?, nil, nil):
            guard number >= 1, number <= controls else { throw RPCError(Code.badRequest, "No such control in this view") }
            return .control(number - 1)
        case (nil, let x?, let y?):
            return .point(try point(x, y, display))
        default:
            throw RPCError(Code.badRequest, "A click takes control, or x and y")
        }
    }

    /// x and y are 0 to 1000 on the display.
    private static func point(_ x: Double, _ y: Double, _ display: CGRect) throws -> CGPoint {
        guard (0...1000).contains(x), (0...1000).contains(y) else { throw RPCError(Code.badRequest, "The point is outside the display") }
        return CGPoint(x: min(display.maxX - 1, display.minX + x * display.width / 1000),
                       y: min(display.maxY - 1, display.minY + y * display.height / 1000))
    }
}

public enum PointerSpot: Equatable, Sendable {
    /// Its place in the view's list, from 0.
    case control(Int)
    case point(CGPoint)
}

/// What a press at a spot reaches now.
public struct SpotFound<Element> {
    public var labels: [String]
    public var point: CGPoint
    /// ScreenVia.
    public var via: String
    /// nil: the app says nothing about the point, as a game does.
    public var element: Element?
    /// It is a control of the view's list, so the pixels around it do not matter.
    public var listed: Bool
    public var presses: [ScreenPressed]
    /// The text field that must have the focus after a click there.
    public var field: Element?

    public init(_ found: PressFound, element: Element) {
        labels = found.labels
        point = found.point
        via = found.via
        self.element = element
        listed = true
        field = found.field ? element : nil
        presses = found.presses
    }

    init(labels: [String], point: CGPoint, element: Element?, listed: Bool, field: Element? = nil, presses: [ScreenPressed]) {
        self.labels = labels
        self.point = point
        via = ScreenVia.mouse
        self.element = element
        self.listed = listed
        self.field = field
        self.presses = presses
    }
}

extension ScreenMiss {
    public static let redrawn = ScreenMiss(result: ScreenOutcome.viewChanged, message: "The screen changed at that point since the look")
    public static let ownWindow = ScreenMiss(result: ScreenOutcome.failed, message: "Voxt's own window is at that point")
    public static let otherApp = ScreenMiss(result: ScreenOutcome.failed, message: "Another app's window is at that point. Open that app first")
    static let password = ScreenMiss(result: ScreenOutcome.failed, message: "A password question is at that point")
    static let nobody = ScreenMiss(result: ScreenOutcome.failed, message: "No window takes a click at that point")
    static let noScroll = ScreenMiss(result: ScreenOutcome.failed, message: "The window in front cannot be scrolled: something is over its middle")
    public static let notItsWindow = ScreenMiss(result: ScreenOutcome.failed, message: "No window of the app in front is at that point")
    public static let noPicture = ScreenMiss(result: ScreenOutcome.failed, message: "The screen could not be compared with the look")
}

public enum PointerRules {
    /// The processes that ask for the user's password.
    static let passwordOwners: Set<String> = ["SecurityAgent", "coreautha", "loginwindow"]

    /// Why the window at a point must not get the pointer. hide is Voxt's process.
    public static func blocked(_ owner: WindowOwner?, hide: Int) -> ScreenMiss? {
        guard let owner else { return .nobody }
        if owner.pid == hide { return .ownWindow }
        return passwordOwners.contains(owner.name) ? .password : nil
    }

    /// What is at a place. acted: an act of this view may have changed the
    /// screen, so its pixels cannot tell whether something covers a control.
    /// pid: the app that an element belongs to.
    public static func reach<T: PressTree>(_ place: PointerPlace, _ listed: [ListedControl<T.Element>], acted: Bool, presses: Bool, in tree: T, display: CGRect,
                                           hit: (CGPoint) -> T.Element?, pid: (T.Element) -> Int?) -> Result<SpotFound<T.Element>, ScreenMiss> {
        if let miss = blocked(place.owner, hide: place.hide) { return .failure(miss) }
        let point = place.point, found = hit(point)
        // Note (Jiaxin Deng): the picture shows the whole display, but the user is asked about the app of the look.
        // Its menu bar is a window of macOS.
        let own = place.owner?.pid == place.app || place.owner?.name == "Window Server" && found.flatMap(pid) == place.app
        var labels: [String] = []
        let there = at(CGPoint(x: point.x - display.minX, y: point.y - display.minY), listed)
        let under = there.min { area($0) < area($1) }
        // Any button inside what the app answers with can be the one that takes the press, not only the smallest.
        let within = !presses ? [] : there.filter { entry in
            entry.control.role == "button" && found.map { PressRules.contains($0, entry.element, in: tree) } ?? false
        }
        let elements = [under?.element].compactMap { $0 } + within.map(\.element) + [found].compactMap { $0 }
        func pages() -> [ScreenPressed] { presses ? PageRules.pressed(elements, in: tree) : [] }
        if let under {
            guard let place = tree.rect(under.element), place.contains(point), PressRules.isNamed(under, in: tree) else { return .failure(.moved) }
            labels = ([under] + within).map { PressRules.fullLabel($0.element, in: tree) }
            if let found, PressRules.judge(found, under, in: tree) != nil {
                labels += PressRules.pressedLabels(found, in: tree)
                return .success(SpotFound(labels: PressRules.distinct(labels), point: point, element: under.element, listed: true,
                                          field: FieldRules.isText(under.element, in: tree) ? under.element : nil, presses: pages()))
            }
            guard !acted else { return .failure(.covered) }
        }
        guard own else { return .failure(.otherApp) }
        labels += found.map { PressRules.pressedLabels($0, in: tree) } ?? []
        return .success(SpotFound(labels: PressRules.distinct(labels), point: point, element: found, listed: false,
                                  field: found.flatMap { FieldRules.field(at: $0, in: tree) }, presses: pages()))
    }

    /// Whether now is what the app judged. nested: a web page can answer with
    /// a button first and then with the text in it (Chromium).
    public static func same<T: PressTree>(_ now: SpotFound<T.Element>, as then: SpotFound<T.Element>, nested: Bool, in tree: T) -> Bool {
        guard now.listed == then.listed, PressRules.judged(now.labels, by: then.labels),
              PressRules.judged(now.presses, by: then.presses) else { return false }
        guard let a = now.element, let b = then.element else { return now.element == nil && then.element == nil }
        if tree.same(a, b) { return true }
        return nested && !PressRules.isPage(a, in: tree) && !PressRules.isPage(b, in: tree)
            && (PressRules.contains(a, b, in: tree) || PressRules.contains(b, a, in: tree))
    }

    /// Whether the picture changed since the look around the spots that no listed
    /// control vouches for, also when an act of the same look changed it: what is there now, nobody planned on.
    public static func redrawn<Element>(_ then: CGImage, _ now: () -> CGImage?, at spots: [SpotFound<Element>], display: CGRect) -> ScreenMiss? {
        let points = spots.filter { !$0.listed }.map(\.point)
        guard !points.isEmpty else { return nil }
        guard let now = now() else { return .noPicture }
        let same = points.allSatisfy {
            ScreenPixels.same(then, now, around: CGPoint(x: $0.x - display.minX, y: $0.y - display.minY), display: display.size)
        }
        return same ? nil : .redrawn
    }

    /// Where a scroll goes: to the point that was asked for, else nil for the
    /// pointer's own place, or the middle of the window when the pointer is
    /// elsewhere or over another app's window.
    public static func scrollPoint(asked: CGPoint?, pointer: CGPoint?, target: ScreenTarget, owner: (CGPoint) -> Int?) -> Result<CGPoint?, ScreenMiss> {
        if let asked { return owner(asked) == target.pid ? .success(asked) : .failure(.notItsWindow) }
        if let pointer, target.bounds.contains(pointer), owner(pointer) == target.pid { return .success(nil) }
        let middle = CGPoint(x: target.bounds.midX, y: target.bounds.midY)
        guard target.window != 0, target.display.contains(middle), owner(middle) == target.pid else { return .failure(.noScroll) }
        return .success(middle)
    }

    private static func rect<Element>(_ entry: ListedControl<Element>) -> CGRect {
        let r = entry.control.rect
        return CGRect(x: r[0], y: r[1], width: r[2] - r[0], height: r[3] - r[1])
    }

    private static func area<Element>(_ entry: ListedControl<Element>) -> CGFloat { rect(entry).width * rect(entry).height }

    private static func at<Element>(_ point: CGPoint, _ listed: [ListedControl<Element>]) -> [ListedControl<Element>] {
        listed.filter { rect($0).contains(point) }
    }
}

/// Where the pointer goes for the app of a look, and whose window is there.
public struct PointerPlace {
    public var point: CGPoint
    public var owner: WindowOwner?
    /// The look's process.
    public var app: Int
    /// Voxt's process.
    public var hide: Int

    public init(point: CGPoint, owner: WindowOwner?, app: Int, hide: Int) {
        self.point = point
        self.owner = owner
        self.app = app
        self.hide = hide
    }
}

/// Whose window it is.
public struct WindowOwner: Equatable, Sendable {
    public var pid: Int
    public var name: String

    public init(pid: Int, name: String) {
        self.pid = pid
        self.name = name
    }
}

/// Compares the screen with the picture of the look.
public enum ScreenPixels {
    /// In points of the display: a relabelled button in small type changes 4%
    /// of a box this large, a caret 0.4%.
    static let side = 96.0
    static let levels = 24
    static let share = 0.01

    /// Whether the box around point, in points on the display, looks the same.
    public static func same(_ a: CGImage, _ b: CGImage, around point: CGPoint, display: CGSize) -> Bool {
        guard a.width == b.width, a.height == b.height else { return false }
        let scale = Double(a.width) / Double(display.width)
        let box = CGRect(x: ((point.x - side / 2) * scale).rounded(), y: ((point.y - side / 2) * scale).rounded(),
                         width: (side * scale).rounded(), height: (side * scale).rounded())
            .intersection(CGRect(x: 0, y: 0, width: a.width, height: a.height))
        guard !box.isEmpty, let old = a.cropping(to: box).flatMap(GreyPicture.init), let new = b.cropping(to: box).flatMap(GreyPicture.init) else { return false }
        let changed = zip(old.levels, new.levels).count { abs(Int($0) - Int($1)) > levels }
        return Double(changed) < share * Double(old.levels.count)
    }
}
