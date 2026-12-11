import Foundation
import AetherLibavcodec

/// The codec family a source's bitrate is judged against. Newer codecs spend fewer bits for the same
/// picture, so their "low" is lower.
enum DebandCodec: String, Equatable, Sendable {
    case h264, mpeg2, vc1, mpeg4, hevc, vp9, av1
    /// Any other codec.
    case other

    init(codecID: AVCodecID) {
        switch codecID {
        case AV_CODEC_ID_H264: self = .h264
        case AV_CODEC_ID_MPEG2VIDEO: self = .mpeg2
        case AV_CODEC_ID_VC1: self = .vc1
        case AV_CODEC_ID_MPEG4: self = .mpeg4
        case AV_CODEC_ID_HEVC: self = .hevc
        case AV_CODEC_ID_VP9: self = .vp9
        case AV_CODEC_ID_AV1: self = .av1
        default: self = .other
        }
    }

    /// Bits per pixel per frame below which `DebandMode.lowBitrate` takes a source. The one place the
    /// numbers live. They are tuned so that a 1080p24 H.264 WEB rip near 10 Mbps (0.20 bpp) debands and a
    /// 1080p Blu-ray at 25 Mbps or more (0.5 bpp) does not; HEVC, VP9 and AV1 get about half, as they need
    /// about half the bits for the same quality.
    var bitsPerPixelThreshold: Double {
        switch self {
        case .hevc, .vp9, .av1: return 0.13
        case .h264, .mpeg2, .vc1, .mpeg4, .other: return 0.25
        }
    }
}

/// What the deband stage runs for one source. libplacebo's defaults are fixed in the shader
/// (`DebandShaderSource`), so the plan only carries what the log and the status need.
struct DebandPlan: Equatable, Sendable {
    var width: Int
    var height: Int
    var codec: DebandCodec
    var mode: DebandMode
    /// Video bits per pixel per frame; nil when no bitrate or frame rate was known (`.always` only), or
    /// while `pendingMeasurement`.
    var bitsPerPixel: Double?
    /// `.lowBitrate` with no bitrate from the stream, the container or the host: the software host
    /// measures it from the first seconds of packets (`VideoBitrateEstimator`), frames pass through
    /// undebanded until then, and the engine turns the stage on, or drops the plan, from the result.
    var pendingMeasurement = false
    /// An HDR10 (PQ) source debanded under `LoadOptions.debandsHDR`: the stage takes 10-bit planes, adds
    /// the lighter HDR grain, and runs whatever `mode` says (an HDR plan always carries `.always`, there is
    /// no bitrate rule for it). SDR plans leave it false.
    var hdr = false

    /// The plan a rebuild of the session hands its next software host, or nil. An SDR plan needs
    /// `debanding` still on, an HDR plan needs `debandsHDR` still on, and neither survives a stage that
    /// switched itself off.
    static func forRebuild(_ plan: DebandPlan?, options: LoadOptions, stageDisabled: Bool) -> DebandPlan? {
        guard let plan, !stageDisabled else { return nil }
        let stillWanted = plan.hdr ? options.debandsHDR : options.debanding != .off
        return stillWanted ? plan : nil
    }
}

/// Where a source's video bitrate comes from, in order: the video stream's own declared rate, the
/// container's rate minus the audio streams' rates, the host's hint.
enum DebandBitrate {
    /// Bits per second, or nil when none of the three is usable. A container rate that the audio rates
    /// use up (or exceed) is no video rate and falls through to the hint. Audio streams that declare no
    /// rate count as 0, so such a container rate can read too high (subtitles and unlabelled audio are in
    /// it): that errs towards not debanding.
    static func resolve(videoStreamBitsPerSecond: Int64, containerBitsPerSecond: Int64,
                        audioStreamBitsPerSecond: [Int64], hostHintKbps: Int?) -> Int64? {
        if videoStreamBitsPerSecond > 0 { return videoStreamBitsPerSecond }
        if containerBitsPerSecond > 0 {
            let remaining = containerBitsPerSecond - audioStreamBitsPerSecond.reduce(0) { $0 + max(0, $1) }
            if remaining > 0 { return remaining }
        }
        if let kbps = hostHintKbps, kbps > 0 { return Int64(kbps) * 1000 }
        return nil
    }

    /// Video bitrate divided by pixels per second. nil for a size, rate or bitrate that is not positive.
    static func bitsPerPixelPerFrame(bitsPerSecond: Int64, width: Int, height: Int, frameRate: Double) -> Double? {
        guard bitsPerSecond > 0, width > 0, height > 0, frameRate.isFinite, frameRate > 0 else { return nil }
        return Double(bitsPerSecond) / (Double(width) * Double(height) * frameRate)
    }
}

/// Whether a load runs the deband stage, and if not, why. Pure so every exit is unit-testable; the load
/// asks it once and logs `logLine`.
enum DebandRouteDecision: Equatable {

    case taken(DebandPlan)
    case notTaken(Reason)

    /// Every reason the stage is not taken, in the order the checks run.
    enum Reason: Equatable {
        case preferenceOff
        /// The OS or build has no stage (the same gate as the upscale stage).
        case unsupportedOS
        case hdrOrDolbyVision
        case notEightBit420
        case geometryUnknown
        /// `.lowBitrate` only: no bitrate from the stream, the container or the host.
        case bitrateUnknown
        /// `.lowBitrate` only: the bitrate is known but the frame rate is not, so no bits per pixel.
        case frameRateUnknown
        /// `.lowBitrate` only: the source has enough bits for its codec.
        case bitrateHighEnough
        case wirelessAirPlayRoute
        case demuxedAudioLive
        case stageFailedEarlier
    }

    static func decide(
        mode: DebandMode, osSupportsStage: Bool,
        width: Int, height: Int, codec: DebandCodec,
        isSDR: Bool, isDolbyVision: Bool, isEightBit420: Bool,
        videoBitsPerSecond: Int64?, frameRate: Double?,
        wirelessAirPlayRoute: Bool, demuxedAudioLive: Bool, stageFailedEarlier: Bool,
        measuresUnknownBitrate: Bool = false,
        debandsHDR: Bool = false, isHDR10: Bool = false
    ) -> DebandRouteDecision {
        // `isHDR10`: PQ, 10-bit 4:2:0, the caller's reading of the codecpar. Dolby Vision of any profile
        // is refused here as well, whatever the caller says.
        let takesHDR10 = debandsHDR && isHDR10 && !isDolbyVision
        guard mode != .off || takesHDR10 else { return .notTaken(.preferenceOff) }
        guard osSupportsStage else { return .notTaken(.unsupportedOS) }
        if !takesHDR10 {
            guard isSDR, !isDolbyVision else { return .notTaken(.hdrOrDolbyVision) }
            guard isEightBit420 else { return .notTaken(.notEightBit420) }
        }
        guard width > 0, height > 0 else { return .notTaken(.geometryUnknown) }
        let bpp = videoBitsPerSecond.flatMap { bits in
            frameRate.flatMap { DebandBitrate.bitsPerPixelPerFrame(bitsPerSecond: bits, width: width, height: height,
                                                                   frameRate: $0) }
        }
        var pending = false
        // HDR10 has no bitrate rule: it is taken like `.always`.
        if mode == .lowBitrate, !takesHDR10 {
            if let videoBitsPerSecond, videoBitsPerSecond > 0 {
                guard let bpp else { return .notTaken(.frameRateUnknown) }
                guard bpp < codec.bitsPerPixelThreshold else { return .notTaken(.bitrateHighEnough) }
            } else {
                guard measuresUnknownBitrate else { return .notTaken(.bitrateUnknown) }
                pending = true
            }
        }
        guard !wirelessAirPlayRoute else { return .notTaken(.wirelessAirPlayRoute) }
        guard !demuxedAudioLive else { return .notTaken(.demuxedAudioLive) }
        guard !stageFailedEarlier else { return .notTaken(.stageFailedEarlier) }
        return .taken(DebandPlan(width: width, height: height, codec: codec, mode: takesHDR10 ? .always : mode,
                                 bitsPerPixel: bpp, pendingMeasurement: pending, hdr: takesHDR10))
    }

    /// The decision for a `pendingMeasurement` plan once the software host measured the video bitrate: the
    /// same bits-per-pixel rule as at load, on the measured rate. `frameRate` is the stream's declared rate,
    /// else the measured packet rate. The checks the load already made (HDR, route, memory) are not asked
    /// again.
    static func decideMeasured(_ plan: DebandPlan, measuredBitsPerSecond: Int64, frameRate: Double?) -> DebandRouteDecision {
        // SDR only: an HDR plan is never pending a measurement, and keeps its plan if one asks.
        if plan.hdr { return .taken(plan) }
        return decide(
            mode: plan.mode, osSupportsStage: true, width: plan.width, height: plan.height, codec: plan.codec,
            isSDR: true, isDolbyVision: false, isEightBit420: true,
            videoBitsPerSecond: measuredBitsPerSecond, frameRate: frameRate,
            wirelessAirPlayRoute: false, demuxedAudioLive: false, stageFailedEarlier: false)
    }

    var plan: DebandPlan? {
        if case let .taken(plan) = self { return plan }
        return nil
    }

    /// The one diagnostic line for a load, or nil when the preference is off.
    var logLine: String? {
        switch self {
        case .notTaken(.preferenceOff):
            return nil
        case let .taken(plan):
            let size = "\(plan.width)x\(plan.height), codec \(plan.codec.rawValue)"
            if plan.hdr {
                return "[Deband] taken: \(size), HDR10, libplacebo defaults, HDR grain "
                    + String(format: "%.2f", Double(DebandReference.hdrGrainParameter))
            }
            if plan.pendingMeasurement {
                return "[Deband] taken: \(size), video bitrate unknown, measuring it over the first "
                    + String(format: "%.1f", VideoBitrateEstimator.windowSeconds)
                    + " s, frames pass through until then"
            }
            switch (plan.mode, plan.bitsPerPixel) {
            case (.lowBitrate, let bpp?):
                return "[Deband] taken: \(size), " + String(format: "%.2f", bpp)
                    + " bpp (threshold " + String(format: "%.2f", plan.codec.bitsPerPixelThreshold)
                    + "), libplacebo defaults"
            case (_, let bpp?):
                return "[Deband] taken: \(size), always, " + String(format: "%.2f", bpp) + " bpp, libplacebo defaults"
            default:
                return "[Deband] taken: \(size), always, bitrate unknown, libplacebo defaults"
            }
        case let .notTaken(reason):
            return "[Deband] not taken (\(reason.text))"
        }
    }
}

extension DebandRouteDecision.Reason {
    var text: String {
        switch self {
        case .preferenceOff: return "debanding is off"
        case .unsupportedOS: return "needs OS 26"
        case .hdrOrDolbyVision: return "HDR and Dolby Vision are never debanded"
        case .notEightBit420: return "not 8-bit 4:2:0"
        case .geometryUnknown: return "source size unknown"
        case .bitrateUnknown: return "video bitrate unknown"
        case .frameRateUnknown: return "frame rate unknown"
        case .bitrateHighEnough: return "bitrate is high enough for its codec"
        case .wirelessAirPlayRoute: return "wireless AirPlay route"
        case .demuxedAudioLive: return "live stream with separately delivered audio"
        case .stageFailedEarlier: return "the stage failed earlier in this session"
        }
    }
}

/// Sizes and rates at which the stage disabled itself earlier in this process (an overrun or repeated
/// failures), so a later load of the same kind of source does not move to the software path for a stage
/// that will switch itself off again. Same idea as `UpscaleFailureMemory`.
enum DebandFailureMemory {
    private struct Entry: Hashable {
        let width: Int
        let height: Int
        let frameRate: Double?
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var failed: Set<Entry> = []

    static func record(width: Int, height: Int, frameRate: Double?) {
        lock.lock(); failed.insert(Entry(width: width, height: height, frameRate: frameRate)); lock.unlock()
    }

    /// A source at least as large and at least as fast (1% slack, so 23.976 counts as 24) as one that failed.
    static func contains(width: Int, height: Int, frameRate: Double?) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return failed.contains { entry in
            guard width >= entry.width, height >= entry.height else { return false }
            guard let failedAt = entry.frameRate, let frameRate else { return true }
            return frameRate >= failedAt * 0.99
        }
    }

    static func reset() {
        lock.lock(); failed.removeAll(); lock.unlock()
    }
}
