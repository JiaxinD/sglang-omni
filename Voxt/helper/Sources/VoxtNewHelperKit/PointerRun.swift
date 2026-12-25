import CoreGraphics
import Foundation

public enum PointerEvent: Equatable, Sendable {
    case move(CGPoint)
    case down(CGPoint, count: Int)
    case drag(CGPoint)
    case up(CGPoint, count: Int)
    /// nil: where the pointer is.
    case scroll(Int, at: CGPoint?)
}

/// Does the pointer's events of one act in the pace that apps need, each through
/// the PressGate, which also lets the button go when the act or the helper ends.
public final class PointerRun {
    // Note (Jiaxin Deng): games read input once a frame and drop a press and release that land in the same one.
    static let hoverSeconds = 0.15
    static let holdSeconds = 0.08
    static let stepSeconds = 0.01
    /// Of a stroke, however few points it has.
    static let steps = 16
    /// How soon a held button notices the user's input.
    static let pollSeconds = 0.02
    /// After so many of these polls it also asks for a dialog of macOS, which takes longer.
    static let pollsPerPrompt = 5

    private let gate: PressGate
    private let job: String
    private let post: (PointerEvent) -> Void
    private let sleep: (Double) -> Void
    /// Where the button comes up. Changed and read only under the gate's lock.
    private var last = CGPoint.zero
    private var pressed = false

    public init(gate: PressGate, job: String, post: @escaping (PointerEvent) -> Void,
                sleep: @escaping (Double) -> Void = { Thread.sleep(forTimeInterval: $0) }) {
        self.gate = gate
        self.job = job
        self.post = post
        self.sleep = sleep
    }

    /// before runs ahead of each press, as the hover or the press before can
    /// change what is there, and says where to press.
    public func click(at point: CGPoint, times: Int, hold: Double?, before: (Int) -> Result<CGPoint, ScreenMiss>) -> ScreenActResult {
        if let why = hover(point) { return why }
        for count in 1...times {
            switch before(count) {
            case .failure(let miss):
                return ended(ScreenActResult(miss))
            case .success(let now):
                if let why = press(now, count) ?? wait(hold ?? Self.holdSeconds) { return ended(why) }
                gate.letGo(job)
            }
        }
        return Self.done
    }

    /// before runs after the hover at the start of each stroke.
    public func drag(_ strokes: [[CGPoint]], before: (Int) -> ScreenMiss?) -> ScreenActResult {
        for (i, stroke) in strokes.enumerated() {
            if let why = hover(stroke[0]) ?? before(i).map({ ScreenActResult($0) }) ?? press(stroke[0], 1) ?? wait(Self.holdSeconds) {
                return ended(why)
            }
            for point in Self.path(stroke) {
                if let why = gate.post(job, event: { last = point; post(.drag(point)) }) { return ended(why) }
                sleep(Self.stepSeconds)
            }
            gate.letGo(job)
        }
        return Self.done
    }

    /// point: nil where the pointer is, else the pointer goes there first, and
    /// before runs after that.
    public func scroll(_ dy: Int, at point: CGPoint?, before: (CGPoint) -> ScreenMiss?) -> ScreenActResult {
        // Note (Jiaxin Deng): nothing says that macOS scrolls what is at the place in the event and not what is under the pointer.
        if let point, let why = hover(point) ?? before(point).map({ ScreenActResult($0) }) { return why }
        return gate.post(job, via: ScreenVia.mouse, event: { post(.scroll(dy, at: point)) }) ?? Self.done
    }

    /// The points of a stroke after its first, close enough for an app to follow.
    public static func path(_ stroke: [CGPoint]) -> [CGPoint] {
        let parts = max(1, (steps + stroke.count - 2) / max(1, stroke.count - 1))
        return zip(stroke, stroke.dropFirst()).flatMap { a, b in
            (1...parts).map { i in
                let t = CGFloat(i) / CGFloat(parts)
                return CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)
            }
        }
    }

    private static let done = ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.mouse)

    private func hover(_ point: CGPoint) -> ScreenActResult? {
        gate.post(job, event: { post(.move(point)) }) ?? wait(Self.hoverSeconds)
    }

    private func press(_ point: CGPoint, _ count: Int) -> ScreenActResult? {
        let why = gate.post(job, via: ScreenVia.mouse, release: { [self] in post(.up(last, count: count)) }, event: {
            last = point
            post(.down(point, count: count))
        })
        if why == nil { pressed = true }
        return why
    }

    private func wait(_ seconds: Double) -> ScreenActResult? {
        let polls = Int((seconds / Self.pollSeconds).rounded(.up))
        for i in 0..<polls {
            if let why = gate.stopped(job) { return why }
            if i % Self.pollsPerPrompt == Self.pollsPerPrompt - 1, gate.prompted { return ScreenActResult(.systemPrompt) }
            sleep(seconds / Double(polls))
        }
        return gate.stopped(job)
    }

    /// After a press went out, nothing is certain any more.
    private func ended(_ why: ScreenActResult) -> ScreenActResult {
        guard pressed else { return why }
        let prompt = ScreenMiss.systemPrompt
        let asks = why.reason == prompt.actReason
        return ScreenActResult(result: ScreenOutcome.unsure, reason: asks ? why.reason : nil,
                               message: "Stopped after the mouse button went down" + (asks ? ". " + prompt.message : ""), via: ScreenVia.mouse)
    }
}
