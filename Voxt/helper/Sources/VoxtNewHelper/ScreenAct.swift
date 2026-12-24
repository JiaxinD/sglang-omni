import AppKit
import ApplicationServices
import CoreGraphics
import Foundation
import VoxtNewHelperKit

/// The newest look, as a press needs it. It never leaves the helper.
/// (Unchecked: an AXUIElement may be used from any thread.)
struct SeenView: @unchecked Sendable {
    let id: String
    let target: ScreenTarget
    /// Voxt's process.
    let hide: Int
    let listed: [ListedControl<AXUIElement>]
    let picture: CGImage
    /// Where keys went then.
    let focus: AXUIElement?
}

/// screen.target and screen.act: what the pointer does to the newest look;
/// ScreenInput has the other actions. The rules are PressRules' and
/// PointerRules', and PressGate decides between a press, a cancel and the
/// user's input.
final class ScreenAct: @unchecked Sendable {
    typealias Spot = SpotFound<AXUIElement>

    /// What screen.target found, for one act.
    private struct Aim: @unchecked Sendable {
        let id: String
        let view: SeenView
        let plan: PointerPlan
        /// Of plan.spots.
        let found: [Spot]
        /// Only for a press through Accessibility: a mouse click takes it later, as its pointer colours the control first.
        let before: ScreenBefore?
    }

    let gate: PressGate
    let watch: InputWatch
    let input: ScreenInput
    private let front: FrontApps
    private let changes: ScreenCheck
    /// Where an act runs; a test holds it up.
    let queue = DispatchQueue(label: "voxtnew.screen.act", qos: .userInitiated, attributes: .concurrent)
    private let lock = NSLock()
    private(set) var view: SeenView?
    private var aim: Aim?
    /// Counts what makes a look out of date while it runs: each paste that is no act, twice, and each end of a watch.
    private var pastes = 0
    private var ends = 0
    /// The view that an act may have changed: its picture is out of date.
    private var actedOn: String?

    /// All checks of a request together; one Accessibility call may take AXTree.timeout more.
    static let checkMs = 5000.0
    /// After a slower check, screen.target takes no picture: the user waits for the answer.
    static let slowCheckMs = 500.0
    /// Chromium's hit test settles within 35 ms, and two answers settleStep apart must agree.
    static let settleMs = 200.0
    static let settleStep: UInt32 = 20_000
    /// An app may answer a press only after the menu it opened closes.
    static let pressTimeout: Float = 2

    init(front: FrontApps, textio: TextIO) {
        self.front = front
        changes = ScreenCheck(front: front)
        gate = PressGate(prompt: { ScreenWindow.systemAsks(front: front.cached) })
        watch = InputWatch(out: front.out, gate: gate)
        input = ScreenInput(front: front, textio: textio, gate: gate, watch: watch, changes: changes)
    }

    /// Keeps a new look; the one before and its target are gone. since: pasted
    /// from before the look. false: a paste came meanwhile, and nothing is kept.
    @discardableResult
    func see(_ seen: SeenView?, since: Int? = nil) -> Bool {
        lock.withLock {
            guard since == nil || since == pastes else { return false }
            keep(seen)
            return true
        }
    }

    var pasted: Int { lock.withLock { pastes } }
    /// Changes when a watch ends: a look that still runs is for nobody.
    var ended: Int { lock.withLock { ends } }

    /// The task is over, and with it the need for a picture of the screen, also for that of a look that still runs.
    func forget() {
        lock.withLock {
            ends += 1
            pastes += 1
            keep(nil)
        }
    }

    /// Runs a paste that is no act, such as a dictation. What was planned on
    /// the look before it, as Return in that field, needs a new look.
    func outdated<T>(by paste: () async throws -> T) async rethrows -> T {
        outdate()
        defer { outdate() }
        return try await paste()
    }

    private func outdate() {
        lock.withLock {
            pastes += 1
            keep(nil)
        }
    }

    /// Needs lock, so that input has the same look.
    private func keep(_ seen: SeenView?) {
        view = seen
        aim = nil
        input.see(seen)
    }

    // MARK: screen.target

    func target(_ p: ScreenTargetParams) async throws -> ScreenTargetResult {
        guard AXIsProcessTrusted() else {
            throw RPCError.denied(PermissionName.accessibility, "Voxt may not use Accessibility")
        }
        let newest = lock.withLock { () -> SeenView? in
            aim = nil
            return view
        }
        input.forget()
        if [ScreenAction.type, ScreenAction.key, ScreenAction.openApp].contains(p.action) { return try await input.target(p) }
        guard let seen = newest, seen.id == p.view else { return ScreenTargetResult(.anotherView) }
        let plan = try PointerPlan(p, controls: seen.listed.count, display: seen.target.display)
        let t0 = monotonicMs()
        let made = await withCheckedContinuation { (k: CheckedContinuation<Result<Aim, ScreenMiss>, Never>) in
            queue.async { [self] in
                k.resume(returning: check(seen, plan, plan.spots, goOn: { monotonicMs() < t0 + Self.checkMs }).map { found in
                    let quick = plan.isPlain && found[0].via == ScreenVia.ax && monotonicMs() - t0 < Self.slowCheckMs
                    return Aim(id: UUID().uuidString, view: seen, plan: plan, found: found, before: quick ? before(seen, found[0]) : nil)
                })
            }
        }
        let took = ms(monotonicMs() - t0)
        switch made {
        case .failure(let miss):
            front.out.logLine("debug", "screen.target: \(miss.result) in \(took): \(miss.message)")
            return ScreenTargetResult(miss)
        case .success(let made):
            let kept = lock.withLock { () -> Bool in
                guard view?.id == seen.id else { return false } // a new look came meanwhile
                aim = made
                return true
            }
            guard kept else { return ScreenTargetResult(.anotherView) }
            let result = ScreenTargetResult(target: made.id, made.found, drag: p.action == ScreenAction.drag)
            front.out.logLine("debug", "screen.target: \(p.action), \(result.labels?.count ?? 0) labels in \(took)")
            return result
        }
    }

    // MARK: screen.act

    /// Registers the job before it returns, on the reader thread; the job
    /// answers itself.
    func start(job: String, _ p: ScreenActParams) throws {
        guard watch.alive else { throw RPCError(Code.badRequest, "screen.act needs screen.watch on") }
        let out = front.out
        let t0 = monotonicMs()
        let (shown, taken) = lock.withLock { (view?.id, aim?.id == p.target ? aim : nil) }
        try gate.begin(job) { [self] r in
            if r.via != nil { lock.withLock { actedOn = shown } }
            out.logLine("debug", "screen.act: \(r.result) \(r.reason ?? r.via ?? "") \(r.checked ?? r.change ?? "") in \(ms(monotonicMs() - t0))")
            out.result(job, r)
        }
        guard let taken else {
            if !input.start(job: job, target: p.target) {
                queue.async { [gate] in gate.finish(job, ScreenActResult(.anotherView)) }
            }
            return
        }
        lock.withLock { if aim?.id == p.target { aim = nil } }
        queue.async { [self] in
            gate.finish(job, press(job, taken))
        }
    }

    /// Does what aim names, and says whether it changed the screen. A cancelled
    /// job was answered already: then the gate drops this result, and nothing
    /// more is posted.
    private func press(_ job: String, _ aim: Aim) -> ScreenActResult {
        let seen = aim.view
        /// These spots of the plan, if they are still what the app judged.
        func again(_ part: Range<Int>) -> Result<[Spot], ScreenMiss> {
            guard watch.alive else { return .failure(.notWatching) }
            let deadline = monotonicMs() + Self.checkMs
            return check(seen, aim.plan, Array(aim.plan.spots[part]), judged: Array(aim.found[part]),
                         goOn: { [gate] in gate.stopped(job) == nil && monotonicMs() < deadline })
        }
        // Every sample is older than the check that allows the press, never newer.
        var before = aim.before
        let hovers = aim.found.first.map { $0.via != ScreenVia.ax } ?? false
        if !hovers {
            let spot = aim.found.first
            before = ChangeRules.newest(before, taken: \.taken, now: monotonicMs()) { self.before(seen, spot) }
        }
        let found: [Spot]
        switch again(aim.found.indices) {
        case .failure(let miss): return ScreenActResult(miss)
        case .success(let now): found = now
        }
        if let spot = found.first, spot.via == ScreenVia.ax, let element = spot.element {
            let r = pressAX(job, element)
            return settled(job, aim, r, at: monotonicMs(), since: before, near: spot.point)
        }
        // Before the hover, which can highlight what is there.
        if let miss = redrawn(seen, found.filter { !$0.listed }.map(\.point)) { return ScreenActResult(miss) }
        guard let mouse = MouseEvents() else { return ScreenActResult(.noEvent) }
        let run = PointerRun(gate: gate, job: job, post: mouse.post)
        let r: ScreenActResult
        var near: CGPoint?
        switch aim.plan {
        case .click(_, let times, let hold):
            near = found[0].point
            r = run.click(at: found[0].point, times: times, hold: hold) { count in
                if count == 1 { before = self.before(seen, found[0]) }
                return again(0..<1).flatMap {
                    // What is there now takes a press of its own, which the click would land on.
                    guard $0[0].via == ScreenVia.mouse else { return .failure(.relabelled) }
                    near = $0[0].point
                    return .success($0[0].point)
                }
            }
        case .drag(let strokes):
            if let miss = crosses(strokes, hide: seen.hide) { return ScreenActResult(miss) }
            // No near: the pointer alone can colour what is under the end of a drag, or under a scroll.
            r = run.drag(strokes) { i in
                if i == 0 { before = self.before(seen, found[0], drag: true) }
                if case .failure(let miss) = again(2 * i..<2 * i + 2) { return miss }
                return nil
            }
        case .scroll(let dy, let asked):
            let pointer = CGEvent(source: nil)?.location
            switch PointerRules.scrollPoint(asked: asked, pointer: pointer, target: seen.target, owner: WindowAt.pid) {
            case .failure(let miss): return ScreenActResult(miss)
            case .success(let point):
                r = run.scroll(dy, at: point)
            }
        }
        return settled(job, aim, r, at: monotonicMs(), since: before, near: near)
    }

    /// spot: where the button goes down. A drag, or a press of nothing listed, compares no control.
    private func before(_ seen: SeenView, _ spot: Spot?, drag: Bool = false) -> ScreenBefore {
        changes.before(seen.target, hide: seen.hide, element: spot.flatMap { $0.listed && !drag ? $0.element : nil }, pressed: spot?.field ?? spot?.element)
    }

    /// r with the change that the act made, for which nothing is held any more.
    /// A stop or the user's input ends the comparison: what changes then may be
    /// the user's, and so may the focus.
    private func settled(_ job: String, _ aim: Aim, _ r: ScreenActResult, at time: Double, since before: ScreenBefore?, near: CGPoint?) -> ScreenActResult {
        if r.result == ScreenOutcome.done { gate.deliver(job, r) }
        let r = r.compared {
            before.flatMap { changes.change(since: $0, near: near, goOn: { gate.stopped(job) == nil }) }
        }
        guard r.via != nil, gate.stopped(job) == nil else { return r }
        switch aim.plan {
        case .click:
            let spot = aim.found[0]
            input.clicked(spot.field, at: time)
        case .drag: input.acted(settled: time + ScreenInput.clickSettleMs)
        case .scroll: break
        }
        return r
    }

    private func pressAX(_ job: String, _ element: AXUIElement) -> ScreenActResult {
        AXUIElementSetMessagingTimeout(element, Self.pressTimeout)
        defer { AXUIElementSetMessagingTimeout(element, AXTree.timeout) }
        if let why = gate.post(job, via: ScreenVia.ax, event: {}) { return why }
        let error = AXUIElementPerformAction(element, kAXPressAction as CFString)
        switch error {
        case .success:
            return ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.ax)
        case .apiDisabled, .illegalArgument:
            return ScreenActResult(result: ScreenOutcome.failed, message: "macOS refused the press (\(error.rawValue))")
        default:
            return ScreenActResult(result: ScreenOutcome.unsure, message: "The app did not confirm the press (\(error.rawValue))", via: ScreenVia.ax)
        }
    }

    /// Whether the screen changed around points since the look. An act of the
    /// same view changes it itself, so then nothing is compared.
    private func redrawn(_ seen: SeenView, _ points: [CGPoint]) -> ScreenMiss? {
        guard !points.isEmpty, lock.withLock({ actedOn }) != seen.id else { return nil }
        guard let now = ScreenWindow.displayNow(seen.target, hiding: pid_t(seen.hide)) else { return .noPicture }
        let display = seen.target.display
        let same = points.allSatisfy {
            ScreenPixels.same(seen.picture, now, around: CGPoint(x: $0.x - display.minX, y: $0.y - display.minY), display: display.size)
        }
        return same ? nil : .redrawn
    }

    /// Whether a drag passes over one of Voxt's windows, where a stop would drop it.
    private func crosses(_ strokes: [[CGPoint]], hide: Int) -> ScreenMiss? {
        let own = ScreenWindow.windows(pid: pid_t(hide), anyLevel: true).map(\.bounds)
        let path = strokes.flatMap { [$0[0]] + PointerRun.path($0) }
        return path.contains { p in own.contains { $0.contains(p) } && WindowAt.pid(p) == hide } ? .ownWindow : nil
    }

    // MARK: The checks (on the queue)

    /// What a press at spots reaches now. goOn is asked before each read, so
    /// that a stopped act ends soon. judged is what the app allowed there.
    private func check(_ seen: SeenView, _ plan: PointerPlan, _ spots: [PointerSpot], judged: [Spot]? = nil,
                       goOn: @escaping () -> Bool) -> Result<[Spot], ScreenMiss> {
        let there = front.comes({ $0 == seen.target.pid }, goOn: goOn)
        if ScreenWindow.systemAsks(front: front.cached) { return .failure(.systemPrompt) }
        guard there, changes.inFront(seen.target) else { return .failure(.anotherView) }
        let reader = PressReader(goOn: goOn)
        let tree = AXTree(read: { reader.attribute($0, $1) })
        let chromium = front.chromium(seen.target.pid)
        let acted = lock.withLock { actedOn } == seen.id
        var settled = true
        func hit(_ point: CGPoint) -> AXUIElement? {
            guard chromium else { return reader.hit(point) }
            let deadline = monotonicMs() + Self.settleMs
            let answer = PressRules.settled(in: tree, hit: { reader.hit(point) }, wait: {
                usleep(Self.settleStep)
                return !reader.unanswered && monotonicMs() < deadline
            })
            settled = settled && answer.sure
            return answer.hit
        }
        var found: [Spot] = []
        for (i, spot) in spots.enumerated() {
            let now: Result<Spot, ScreenMiss>
            switch spot {
            case .control(let index):
                let listed = seen.listed[index]
                now = PressRules.find(listed, in: tree, display: seen.target.display, mouse: !plan.isPlain, chromium: chromium, hit: hit).flatMap {
                    let free = $0.via == ScreenVia.ax || PointerRules.blocked(WindowAt.owner($0.point), hide: seen.hide) == nil
                    return free ? .success(Spot($0, element: listed.element)) : .failure(.covered)
                }
            case .point(let point):
                let place = PointerPlace(point: point, owner: WindowAt.owner(point), app: seen.target.pid, hide: seen.hide)
                now = PointerRules.reach(place, seen.listed, acted: acted, presses: plan.presses, in: tree, display: seen.target.display,
                                         hit: hit, pid: AXTree.pid)
            }
            // What was not read can neither be trusted nor judged by the app.
            guard !reader.unanswered else { return .failure(.unanswered) }
            guard settled else { return .failure(.unsettled) }
            switch now {
            case .failure(let miss): return .failure(miss)
            case .success(let now):
                if let judged, !PointerRules.same(now, as: judged[i], nested: chromium, in: tree) { return .failure(.relabelled) }
                found.append(now)
            }
        }
        return .success(found)
    }
}

/// Reads for one check: it stops when goOn says so, and remembers that an
/// app did not answer, which AXTree alone takes for "no value".
final class PressReader {
    private let goOn: () -> Bool
    private(set) var unanswered = false

    init(goOn: @escaping () -> Bool) { self.goOn = goOn }

    func attribute(_ e: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        return ask { AXUIElementCopyAttributeValue(e, name as CFString, &value) } ? value : nil
    }

    /// What the user would click at a point, whichever app it belongs to.
    func hit(_ point: CGPoint) -> AXUIElement? {
        guard let system = AXTree.timed(AXUIElementCreateSystemWide()) else { return nil }
        var found: AXUIElement?
        return ask { AXUIElementCopyElementAtPosition(system, Float(point.x), Float(point.y), &found) } ? AXTree.timed(found) : nil
    }

    /// Whether call got an answer with a value.
    func ask(_ call: () -> AXError) -> Bool {
        guard goOn() else {
            unanswered = true
            return false
        }
        let t0 = monotonicMs()
        let error = call()
        // Some elements answer cannotComplete at once for what they lack.
        if error == .cannotComplete, monotonicMs() - t0 >= Double(AXTree.timeout) * 900 { unanswered = true }
        return error == .success
    }
}

extension AXTree: PressTree {
    func parent(_ e: AXUIElement) -> AXUIElement? { Self.timed(Browser.element(read(e, kAXParentAttribute))) }

    /// The app that an element belongs to.
    static func pid(_ e: AXUIElement) -> Int? {
        var pid: pid_t = 0
        return AXUIElementGetPid(e, &pid) == .success ? Int(pid) : nil
    }

    func same(_ a: AXUIElement, _ b: AXUIElement) -> Bool { CFEqual(a, b) }

    func actions(_ e: AXUIElement) -> PressActions {
        var names: CFArray?
        switch AXUIElementCopyActionNames(e, &names) {
        case .success: return .names(names as? [String] ?? [])
        case .notImplemented: return .notImplemented
        default: return .unreadable
        }
    }

    func url(_ e: AXUIElement) -> String? { Browser.address(read(e, kAXURLAttribute)) }
}
