import AetherLibavcodec
import AetherLibavutil

/// Gives the first TrueHD unit after a Matroska seek its own time.
///
/// A seek lands between two major syncs. FFmpeg's `mlp_parser` skips the units up to the next one, and the
/// first unit it hands out still carries the stamp of the first unit it skipped. That is up to a whole sync
/// interval early (128 units, 107 ms at 48 kHz), and an audio clock that starts on it stays early. The unit
/// behind it has its own stamp, so the first one is held until that arrives and is placed one unit before it.
///
/// Packets of other streams that arrive in between are held too, so the order never changes. Holds no more
/// than `maxHeld` packets. The caller owns every packet it gets back, `drain()` included.
struct TrueHDSeekStampRepair {
    typealias Packet = UnsafeMutablePointer<AVPacket>

    static let maxHeld = 64
    /// A smaller step is the container's rounding (Matroska stamps in milliseconds).
    static let minJumpSeconds = 0.004
    /// A larger step is a hole in the file: the longest sync interval is 107 ms.
    static let maxJumpSeconds = 0.150

    private var queue: [Packet] = []
    /// The time base in seconds and the length of one unit, per stream still waiting for its first two units.
    private var waiting: [Int32: (tick: Double, unit: Double)] = [:]
    /// The held first unit of a waiting stream.
    private var firsts: [Int32: Packet] = [:]

    /// False once every watched stream is settled and nothing is held: packets then go past it.
    var isActive: Bool { !waiting.isEmpty || !queue.isEmpty }

    /// Seconds one access unit lasts: 40 samples at 44.1 or 48 kHz, 80 at twice the rate, 160 at four times.
    static func unitSeconds(sampleRate: Int32) -> Double {
        40 / (sampleRate > 0 && sampleRate % 44_100 == 0 ? 44_100 : 48_000)
    }

    /// Starts over behind a reposition. Call `drain()` first.
    mutating func arm(streams: [Int32: (tick: Double, unit: Double)]) {
        waiting = streams
        firsts.removeAll()
    }

    mutating func ingest(_ packet: Packet) {
        queue.append(packet)
        let index = packet.pointee.stream_index
        if let timing = waiting[index] {
            if let first = firsts.removeValue(forKey: index) {
                Self.place(first, before: packet, tick: timing.tick, unit: timing.unit)
                waiting[index] = nil
            } else {
                firsts[index] = packet
            }
        }
        if queue.count >= Self.maxHeld { giveUp() }
    }

    /// The next packet in the order they came, nil while a first unit still waits. `atEnd`: no more will come.
    mutating func next(atEnd: Bool = false) -> Packet? {
        if atEnd { giveUp() }
        guard firsts.isEmpty, !queue.isEmpty else { return nil }
        return queue.removeFirst()
    }

    /// Everything held, for the caller to free.
    mutating func drain() -> [Packet] {
        defer { queue.removeAll(); firsts.removeAll(); waiting.removeAll() }
        return queue
    }

    /// The held first units keep the stamps they came with.
    private mutating func giveUp() {
        for index in firsts.keys { waiting[index] = nil }
        firsts.removeAll()
    }

    private static func place(_ first: Packet, before second: Packet, tick: Double, unit: Double) {
        let none = Int64.min
        guard tick > 0, first.pointee.pts != none, second.pointee.pts != none else { return }
        let (step, overflow) = second.pointee.pts.subtractingReportingOverflow(first.pointee.pts)
        guard !overflow else { return }
        let jump = Double(step) * tick - unit
        guard jump > minJumpSeconds, jump < maxJumpSeconds else { return }
        let shift = step - Int64((unit / tick).rounded())
        first.pointee.pts += shift
        if first.pointee.dts != none { first.pointee.dts &+= shift }
    }
}
