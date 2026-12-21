import Foundation

/// What the picture processing does for one source (#957): the tone curve from the source's declared
/// peak to the target, and the values it was built from. A Dolby Vision Profile 5 source (`ipt`) is first
/// reconstructed from IPT to PQ BT.2020 RGB; its curve is nil when its peak is at or below the target.
struct VideoProcessingPlan: Equatable, Sendable {
    var width: Int
    var height: Int
    /// The source's declared HDR10 metadata, the stand-in for a frame that carries none.
    var source: HDR10StaticMetadata
    var sourcePeak: ToneMapSourcePeak
    /// The peak the picture is mapped to (`VideoProcessingOptions.targetPeakNits`); the curve's own when it has one.
    var targetPeakNits: Double
    /// Nil only for an `ipt` plan whose peak is at or below the target (the reconstruction alone runs).
    var curve: BT2390ToneCurve?
    /// True for a Dolby Vision Profile 5 source: IPT-PQ-c2 frames are reconstructed to PQ before the curve.
    var ipt = false
    /// True for a Dolby Vision Profile 8.x source: its HDR10-compatible base layer is tone mapped like an
    /// HDR10 title and presented as HDR10.
    var profile8 = false
    /// For an `ipt` plan with a curve: each frame maps from its own Dolby Vision Level 1 peak, the curve's
    /// source peak being the most any frame can have (`VideoProcessingOptions.followsDolbyVisionLevel1`).
    var followsLevel1 = false

    init(width: Int, height: Int, source: HDR10StaticMetadata, sourcePeak: ToneMapSourcePeak,
         targetPeakNits: Double? = nil, curve: BT2390ToneCurve?, ipt: Bool = false, profile8: Bool = false,
         followsLevel1: Bool = false) {
        self.width = width
        self.height = height
        self.source = source
        self.sourcePeak = sourcePeak
        self.targetPeakNits = targetPeakNits ?? curve?.targetPeakNits ?? 0
        self.curve = curve
        self.ipt = ipt
        self.profile8 = profile8
        self.followsLevel1 = followsLevel1
    }

    /// The peak the tone map starts from, in nit: the curve's, else the one the source declares.
    var sourcePeakNits: Double {
        curve?.sourcePeakNits
            ?? ToneMapSourcePeak.choose(masteringPeakNits: source.masteringPeakNits, maxCLL: source.maxCLL)?.nits ?? 0
    }
}

/// One frame's Dolby Vision Profile 5 parameters, as `FrameToneMapper.begin` takes them. Opaque so the
/// signatures compile with the `DualLayerDolbyVision` trait off, where `DolbyVisionIPTParams` does not
/// exist; only a build with the trait can make one from real parameters.
struct FrameIPTParams: @unchecked Sendable {
    let payload: Any
    /// The brightest the source gets, in nit (`DolbyVisionIPTParams.sourcePeakNits`), for the route decision.
    let sourcePeakNits: Double

    init(payload: Any, sourcePeakNits: Double) {
        self.payload = payload
        self.sourcePeakNits = sourcePeakNits
    }

    #if DualLayerDolbyVision
    init(_ params: DolbyVisionIPTParams) { self.init(payload: params, sourcePeakNits: params.sourcePeakNits) }
    #endif
}

/// Whether a load takes the picture processing route (#957), and if not, why. Pure so every exit is
/// unit-testable; the load asks it once and logs `logLine`.
enum VideoProcessingRouteDecision: Equatable {

    case taken(VideoProcessingPlan)
    case notTaken(Reason)

    /// Every reason the route is not taken, in the order the checks run.
    enum Reason: Equatable {
        case preferenceOff
        case unsupportedOS
        case dolbyVision
        case notHDR10
        case hdr10Plus
        case displayNotHDR10
        case noStaticMetadata
        case peakAtOrBelowTarget(sourcePeakNits: Double, targetPeakNits: Double)
        /// The target is below a third of the source peak on the PQ scale, where BT.2390's knee would be
        /// negative (`BT2390ToneCurve`).
        case targetTooLow(sourcePeakNits: Double, targetPeakNits: Double)
        case notFourTwoZero
        case geometryUnknown
        case wirelessAirPlayRoute
        /// A Dolby Vision Profile 5 source VideoToolbox does not prove it can hardware-decode.
        case hardwareHEVCDecodeUnavailable
        /// A Dolby Vision Profile 5 source the host leaves to Apple's decoder
        /// (`VideoProcessingOptions.convertsDolbyVisionProfile5` false).
        case profile5LeftToApple
        /// A Dolby Vision Profile 8.x source the host leaves to Apple's decoder
        /// (`VideoProcessingOptions.convertsDolbyVisionProfile8` false).
        case profile8LeftToApple
        /// An HDR10 source the host leaves to the display (`VideoProcessingOptions.tonemapsHDR10` false).
        case hdr10LeftToDisplay
        case demuxedAudioLive
        case stageFailedEarlier
    }

    static func decide(
        options: VideoProcessingOptions?, osSupportsStage: Bool, isPQ: Bool, isDolbyVision: Bool,
        carriesHDR10Plus: Bool, displayTakesHDR10: Bool, declared: HDR10StaticMetadata?,
        width: Int, height: Int, isFourTwoZero: Bool, wirelessAirPlayRoute: Bool, demuxedAudioLive: Bool,
        isDolbyVisionProfile5: Bool = false, isDolbyVisionProfile8: Bool = false,
        dolbyVisionIPT: FrameIPTParams? = nil,
        hardwareDecodesHEVC: Bool = true, displayTakesDolbyVision: Bool = false,
        stageFailedEarlier: (VideoProcessingPlan) -> Bool = { _ in false }
    ) -> VideoProcessingRouteDecision {
        guard let options else { return .notTaken(.preferenceOff) }
        guard osSupportsStage else { return .notTaken(.unsupportedOS) }
        // Dolby Vision first: a Profile 8.1 source is PQ too, and Apple's Dolby Vision is the better picture.
        // Two exceptions on a display that takes HDR10 but not Dolby Vision: Profile 5 has no base layer,
        // so the engine reconstructs it itself (the load sets the flag only when it can), and Profile 8.x
        // has an HDR10-compatible base layer the engine tone maps like any HDR10 title.
        if isDolbyVision {
            if isDolbyVisionProfile5 {
                guard options.convertsDolbyVisionProfile5 else { return .notTaken(.profile5LeftToApple) }
                guard !displayTakesDolbyVision else { return .notTaken(.dolbyVision) }
                guard displayTakesHDR10 else { return .notTaken(.displayNotHDR10) }
                // VideoToolbox decodes it: the tap and the 10-bit 4:2:0 frames this route reads are the
                // hardware decoder's.
                guard hardwareDecodesHEVC else { return .notTaken(.hardwareHEVCDecodeUnavailable) }
                // The load found no usable first RPU: nothing to say what the picture is, so it plays native.
                guard let dolbyVisionIPT, dolbyVisionIPT.sourcePeakNits > 0 else { return .notTaken(.noStaticMetadata) }
                let peak = dolbyVisionIPT.sourcePeakNits
                let target = options.targetPeakNits
                var curve: BT2390ToneCurve?
                if peak > target {
                    guard let built = BT2390ToneCurve(sourcePeakNits: peak, targetPeakNits: target) else {
                        return .notTaken(.targetTooLow(sourcePeakNits: peak, targetPeakNits: target))
                    }
                    curve = built
                }
                guard isFourTwoZero else { return .notTaken(.notFourTwoZero) }
                guard width > 0, height > 0 else { return .notTaken(.geometryUnknown) }
                guard !wirelessAirPlayRoute else { return .notTaken(.wirelessAirPlayRoute) }
                guard !demuxedAudioLive else { return .notTaken(.demuxedAudioLive) }
                // The stand-in for a frame's metadata: a Profile 5 stream declares no HDR10 values of its own.
                let source = HDR10StaticMetadata(maxCLL: Int(peak.rounded()), maxFALL: 0,
                                                 masteringPeakNits: peak, masteringMinNits: 0.0001)
                // A plan with no curve has nothing to follow: the whole title is at or below the target.
                let follows = options.followsDolbyVisionLevel1 && curve != nil
                let plan = VideoProcessingPlan(width: width, height: height, source: source,
                                               sourcePeak: follows ? .dolbyVisionL1 : .mastering,
                                               targetPeakNits: target, curve: curve, ipt: true,
                                               followsLevel1: follows)
                guard !stageFailedEarlier(plan) else { return .notTaken(.stageFailedEarlier) }
                return .taken(plan)
            }
            // A Profile 8.2 source (SDR base layer) carries no HDR10 picture, so it keeps Apple's route;
            // 8.1 / 8.4 with an HLG base are refused by the isPQ check below.
            guard isDolbyVisionProfile8 else { return .notTaken(.dolbyVision) }
            // A display that takes Dolby Vision keeps Apple's decoder whatever the host asked for.
            guard !displayTakesDolbyVision else { return .notTaken(.dolbyVision) }
            guard options.convertsDolbyVisionProfile8 else { return .notTaken(.profile8LeftToApple) }
            guard displayTakesHDR10 else { return .notTaken(.displayNotHDR10) }
            guard hardwareDecodesHEVC else { return .notTaken(.hardwareHEVCDecodeUnavailable) }
            guard isPQ else { return .notTaken(.notHDR10) }
            guard !carriesHDR10Plus else { return .notTaken(.hdr10Plus) }
            guard let declared,
                  let peak = ToneMapSourcePeak.choose(masteringPeakNits: declared.masteringPeakNits,
                                                      maxCLL: declared.maxCLL)
            else { return .notTaken(.noStaticMetadata) }
            let target = options.targetPeakNits
            guard peak.nits > target else {
                return .notTaken(.peakAtOrBelowTarget(sourcePeakNits: peak.nits, targetPeakNits: target))
            }
            guard let curve = BT2390ToneCurve(sourcePeakNits: peak.nits, targetPeakNits: target) else {
                return .notTaken(.targetTooLow(sourcePeakNits: peak.nits, targetPeakNits: target))
            }
            guard isFourTwoZero else { return .notTaken(.notFourTwoZero) }
            guard width > 0, height > 0 else { return .notTaken(.geometryUnknown) }
            guard !wirelessAirPlayRoute else { return .notTaken(.wirelessAirPlayRoute) }
            guard !demuxedAudioLive else { return .notTaken(.demuxedAudioLive) }
            let plan = VideoProcessingPlan(width: width, height: height, source: declared,
                                           sourcePeak: peak.from, curve: curve, profile8: true)
            guard !stageFailedEarlier(plan) else { return .notTaken(.stageFailedEarlier) }
            return .taken(plan)
        }
        guard isPQ else { return .notTaken(.notHDR10) }
        // A host that asked for the Profile 5 conversion alone leaves HDR10 to the display.
        guard options.tonemapsHDR10 else { return .notTaken(.hdr10LeftToDisplay) }
        guard !carriesHDR10Plus else { return .notTaken(.hdr10Plus) }
        guard displayTakesHDR10 else { return .notTaken(.displayNotHDR10) }
        guard let declared,
              let peak = ToneMapSourcePeak.choose(masteringPeakNits: declared.masteringPeakNits,
                                                  maxCLL: declared.maxCLL)
        else { return .notTaken(.noStaticMetadata) }
        let target = options.targetPeakNits
        guard peak.nits > target else {
            return .notTaken(.peakAtOrBelowTarget(sourcePeakNits: peak.nits, targetPeakNits: target))
        }
        guard let curve = BT2390ToneCurve(sourcePeakNits: peak.nits, targetPeakNits: target) else {
            return .notTaken(.targetTooLow(sourcePeakNits: peak.nits, targetPeakNits: target))
        }
        guard isFourTwoZero else { return .notTaken(.notFourTwoZero) }
        guard width > 0, height > 0 else { return .notTaken(.geometryUnknown) }
        // Any wireless AirPlay route, as for the upscaler: the software path sends the receiver the sound alone.
        guard !wirelessAirPlayRoute else { return .notTaken(.wirelessAirPlayRoute) }
        guard !demuxedAudioLive else { return .notTaken(.demuxedAudioLive) }
        let plan = VideoProcessingPlan(width: width, height: height, source: declared, sourcePeak: peak.from,
                                       curve: curve)
        guard !stageFailedEarlier(plan) else { return .notTaken(.stageFailedEarlier) }
        return .taken(plan)
    }

    /// What an in-session rebuild hands the next software host, and the status it republishes before that
    /// host's first frame. The option turned off builds no stage and publishes nothing; processing that
    /// disabled itself stays off for the session and keeps its disabled status.
    static func forRebuild(
        sessionPlan: VideoProcessingPlan?, optionOn: Bool, disabled: VideoProcessingStatus?
    ) -> (plan: VideoProcessingPlan?, status: VideoProcessingStatus?) {
        guard optionOn, let sessionPlan else { return (nil, nil) }
        if let disabled { return (nil, disabled) }
        return (sessionPlan, nil)
    }

    var plan: VideoProcessingPlan? {
        if case let .taken(plan) = self { return plan }
        return nil
    }

    /// The one diagnostic line for a load, or nil when the option is off.
    var logLine: String? {
        switch self {
        case .notTaken(.preferenceOff):
            return nil
        case let .taken(plan):
            guard let curve = plan.curve else {
                return String(format: "[VideoProcessing] taken: %dx%d, Dolby Vision Profile 5 to PQ, no tone map "
                              + "(peak %g nit is at or below the %g nit target)",
                              plan.width, plan.height, plan.sourcePeakNits, plan.targetPeakNits)
            }
            let tail = String(format: "tone map %g nit (%@) to %g nit, knee at %.0f nit",
                              curve.sourcePeakNits, plan.sourcePeak.rawValue, curve.targetPeakNits, curve.kneeNits)
            return String(format: "[VideoProcessing] taken: %dx%d, ", plan.width, plan.height)
                + (plan.ipt ? "Dolby Vision Profile 5 to PQ, " + (plan.followsLevel1 ? "per-scene L1, " : "") : "")
                + (plan.profile8 ? "Dolby Vision Profile 8.x base layer, " : "")
                + tail
        case let .notTaken(reason):
            return "[VideoProcessing] not taken (\(reason.text))"
        }
    }
}

extension VideoProcessingRouteDecision.Reason {
    var text: String {
        switch self {
        case .preferenceOff: return "videoProcessing is off"
        case .unsupportedOS: return "needs OS 26"
        case .dolbyVision: return "Dolby Vision source"
        case .notHDR10: return "source is not HDR10 (PQ)"
        case .hdr10Plus: return "HDR10+ source"
        case .displayNotHDR10: return "the display does not take HDR10"
        case .noStaticMetadata: return "the source declares no mastering display and no MaxCLL"
        case let .peakAtOrBelowTarget(source, target):
            return String(format: "source peak %g nit is at or below the %g nit target", source, target)
        case let .targetTooLow(source, target):
            return String(format: "the %g nit target is below a third of the %g nit source peak in PQ", target, source)
        case .notFourTwoZero: return "source is not 8 or 10-bit 4:2:0"
        case .geometryUnknown: return "source size unknown"
        case .wirelessAirPlayRoute: return "a wireless AirPlay receiver holds the audio route"
        case .hardwareHEVCDecodeUnavailable: return "VideoToolbox does not hardware-decode this stream"
        case .profile5LeftToApple: return "Dolby Vision Profile 5 is left to Apple's decoder by the host"
        case .profile8LeftToApple: return "Dolby Vision Profile 8.x is left to Apple's decoder by the host"
        case .hdr10LeftToDisplay: return "the host leaves HDR10 tone mapping to the display"
        case .demuxedAudioLive: return "live stream with demuxed audio"
        case .stageFailedEarlier: return "the processing disabled itself for this title earlier in this process"
        }
    }
}

/// The plans whose processing disabled itself, remembered for the process so the reload that returns the
/// session to the native path, or a later load of the same title, stays there. Keyed with the frame rate
/// for an overrun (a slower title may keep up) and without one for HDR10+, which no rate changes. An
/// unknown rate on either side counts as a match.
enum VideoProcessingFailureMemory {
    private struct Entry: Equatable {
        let plan: VideoProcessingPlan
        let frameRate: Double?
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var failed: [Entry] = []

    static func record(_ plan: VideoProcessingPlan, frameRate: Double?) {
        lock.lock(); defer { lock.unlock() }
        let entry = Entry(plan: plan, frameRate: frameRate)
        if !failed.contains(entry) { failed.append(entry) }
    }

    /// 1% slack, so 23.976 counts as at least as fast as 24.
    static func contains(_ plan: VideoProcessingPlan, frameRate: Double?) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return failed.contains { entry in
            guard entry.plan == plan else { return false }
            guard let failedAt = entry.frameRate, let frameRate else { return true }
            return frameRate >= failedAt * 0.99
        }
    }

    static func reset() {
        lock.lock(); failed.removeAll(); lock.unlock()
    }
}
