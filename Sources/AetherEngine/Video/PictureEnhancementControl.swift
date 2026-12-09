import Foundation

/// What the per-frame picture stages (deband, upscale) check on the decoder's thread before they touch a
/// frame. Read per frame under a lock, written from the main actor, so a stage can be switched to
/// pass-through and back without a reload.
final class PictureEnhancementSwitches: @unchecked Sendable {
    private let lock = NSLock()
    private var enhancementsOn = true
    private var debandBitrateKnown = true

    /// `AetherEngine.setPictureEnhancementsEnabled`: false makes every stage pass frames through as decoded.
    var enhancementsEnabled: Bool {
        get { lock.lock(); defer { lock.unlock() }; return enhancementsOn }
        set { lock.lock(); enhancementsOn = newValue; lock.unlock() }
    }

    /// False while a deband plan waits for its bitrate measurement (and for good when the measurement says
    /// the source needs no debanding).
    var debandBitrateSettled: Bool {
        get { lock.lock(); defer { lock.unlock() }; return debandBitrateKnown }
        set { lock.lock(); debandBitrateKnown = newValue; lock.unlock() }
    }

    var upscaleRuns: Bool { enhancementsEnabled }

    var debandRuns: Bool {
        lock.lock(); defer { lock.unlock() }
        return enhancementsOn && debandBitrateKnown
    }
}

/// Estimates a video stream's bitrate from the packets the demuxer delivers, for a source that declares
/// none (a live MPEG-TS from a tuner, a stream whose container has no rate). Pure over `(size, pts)` samples.
enum VideoBitrateEstimator {
    struct Sample: Equatable, Sendable {
        /// Compressed packet size in bytes.
        var size: Int
        /// Presentation time in seconds.
        var pts: Double

        init(size: Int, pts: Double) {
            self.size = size
            self.pts = pts
        }
    }

    struct Measurement: Equatable, Sendable {
        var kbps: Double
        /// Packets per second over the window: the coded frame rate.
        var framesPerSecond: Double
        /// The window the sizes were summed over.
        var seconds: Double
        var packets: Int
    }

    /// Stream time the sizes are summed over.
    static let windowSeconds = 4.0
    /// A step in the presentation time larger than this is a seek or a seam, not the reordering of B-frames:
    /// the measurement starts again after it.
    static let maxGapSeconds = 2.0

    /// The sum of the sizes of the samples in the first `window` seconds of stream time after the last
    /// discontinuity, as kbps; nil until the samples span `window` seconds. A sample without a finite
    /// presentation time or without bytes is ignored.
    static func measure(_ samples: [Sample], window: Double = windowSeconds) -> Measurement? {
        guard window > 0 else { return nil }
        let usable = samples.filter { $0.pts.isFinite && $0.size > 0 }
        var start = 0
        for index in usable.indices.dropFirst() where abs(usable[index].pts - usable[index - 1].pts) > maxGapSeconds {
            start = index
        }
        let run = usable[start...]
        guard let first = run.map(\.pts).min(), let last = run.map(\.pts).max(), last - first >= window else {
            return nil
        }
        let inWindow = run.filter { $0.pts < first + window }
        let bytes = inWindow.reduce(0) { $0 + $1.size }
        guard bytes > 0 else { return nil }
        return Measurement(kbps: Double(bytes) * 8 / 1000 / window,
                           framesPerSecond: Double(inWindow.count) / window,
                           seconds: window, packets: inWindow.count)
    }
}

/// Feeds `VideoBitrateEstimator` from the demux thread and reports once. Unarmed or finished, `observe`
/// returns at once, so it costs a packet nothing after the first seconds.
final class VideoBitrateMeter: @unchecked Sendable {
    private let lock = NSLock()
    private var streamIndex: Int32 = -1
    private var timeBase = 0.0
    private var armed = false
    private var samples: [VideoBitrateEstimator.Sample] = []
    private var lowest = Double.nan
    private var highest = Double.nan
    private var lastPts = Double.nan
    private var onMeasurement: (@Sendable (VideoBitrateEstimator.Measurement) -> Void)?

    /// More samples than any window at any real frame rate holds; a stream that never completes the span
    /// (stuck timestamps) stops being measured here.
    private static let sampleLimit = 20_000

    /// Starts measuring the video stream `streamIndex`, whose packet times are in `timeBase` seconds.
    func arm(streamIndex: Int32, timeBase: Double, onMeasurement: @escaping @Sendable (VideoBitrateEstimator.Measurement) -> Void) {
        lock.lock()
        self.streamIndex = streamIndex
        self.timeBase = timeBase
        self.onMeasurement = onMeasurement
        samples.removeAll()
        lowest = .nan
        highest = .nan
        lastPts = .nan
        armed = timeBase > 0
        lock.unlock()
    }

    func disarm() {
        lock.lock()
        armed = false
        samples.removeAll()
        onMeasurement = nil
        lock.unlock()
    }

    var isArmed: Bool { lock.lock(); defer { lock.unlock() }; return armed }

    /// One source packet, on the demux thread. `dts` stands in for a packet without a presentation time.
    func observe(streamIndex index: Int32, size: Int, pts: Int64, dts: Int64) {
        lock.lock()
        guard armed, index == streamIndex, size > 0 else { lock.unlock(); return }
        let raw = pts != Int64.min ? pts : dts
        guard raw != Int64.min else { lock.unlock(); return }
        let seconds = Double(raw) * timeBase
        if lastPts.isFinite, abs(seconds - lastPts) > VideoBitrateEstimator.maxGapSeconds {
            samples.removeAll()
            lowest = .nan
            highest = .nan
        }
        lastPts = seconds
        samples.append(VideoBitrateEstimator.Sample(size: size, pts: seconds))
        lowest = lowest.isNaN ? seconds : min(lowest, seconds)
        highest = highest.isNaN ? seconds : max(highest, seconds)
        guard highest - lowest >= VideoBitrateEstimator.windowSeconds else {
            if samples.count > Self.sampleLimit { armed = false; samples.removeAll() }
            lock.unlock()
            return
        }
        let measurement = VideoBitrateEstimator.measure(samples)
        let report = onMeasurement
        armed = false
        samples.removeAll()
        onMeasurement = nil
        lock.unlock()
        if let measurement { report?(measurement) }
    }
}
