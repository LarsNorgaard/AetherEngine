import Foundation

/// What the FEL-to-HDR10 path does for one source: every composed frame is tone mapped to the
/// target peak and presented as HDR10, with the Dolby Vision attachments removed.
struct DualLayerHDR10Plan: Equatable, Sendable {
    var width: Int
    var height: Int
    /// The display's peak luminance in nit, from `VideoProcessingOptions.targetPeakNits`.
    var targetPeakNits: Double
    /// Send each composed frame unmapped with HDR10+ metadata generated for it, and leave the tone map to
    /// the display (`VideoProcessingOptions.generatesHDR10Plus`). A frame it cannot describe is mapped.
    var generatesHDR10Plus = false
}

/// Whether a Profile 7 FEL load takes the FEL-to-HDR10 path (compose both layers, tone map to the
/// configured target, present HDR10) or keeps the Dolby Vision output, and if not, why. Pure so
/// every exit is unit-testable; the load asks it once and logs `logLine`.
///
/// Unlike the HDR10 picture processing, the plan never depends on the source peak: the peak is
/// per-frame RPU L1, and a frame at or below the target takes the no-curve handoff (stripped,
/// HDR10 metadata, HDR10 route) rather than refusing the route.
enum DualLayerHDR10RouteDecision: Equatable {

    case taken(DualLayerHDR10Plan)
    case notTaken(Reason)

    /// Every reason the path is not taken, in the order the checks run.
    enum Reason: Equatable {
        case preferenceOff
        case unsupportedOS
        case notDualLayerRoute
        case avPlayerOutputRoute
        case displayTakesDolbyVision
        case displayNotHDR10
        case hdr10Plus
        case notFourTwoZero
        case geometryUnknown
        case wirelessAirPlayRoute
        case demuxedAudioLive
    }

    static func decide(
        options: VideoProcessingOptions?, osSupportsStage: Bool, dualLayerTaken: Bool,
        avPlayerOutputRoute: Bool, displayTakesDolbyVision: Bool, displayTakesHDR10: Bool,
        carriesHDR10Plus: Bool, width: Int, height: Int, isFourTwoZero: Bool,
        wirelessAirPlayRoute: Bool, demuxedAudioLive: Bool
    ) -> DualLayerHDR10RouteDecision {
        guard let options else { return .notTaken(.preferenceOff) }
        guard osSupportsStage else { return .notTaken(.unsupportedOS) }
        guard dualLayerTaken else { return .notTaken(.notDualLayerRoute) }
        guard !avPlayerOutputRoute else { return .notTaken(.avPlayerOutputRoute) }
        // A display that takes Dolby Vision keeps the composed Dolby Vision output.
        guard !displayTakesDolbyVision else { return .notTaken(.displayTakesDolbyVision) }
        guard displayTakesHDR10 else { return .notTaken(.displayNotHDR10) }
        guard !carriesHDR10Plus else { return .notTaken(.hdr10Plus) }
        guard isFourTwoZero else { return .notTaken(.notFourTwoZero) }
        guard width > 0, height > 0 else { return .notTaken(.geometryUnknown) }
        // Any wireless AirPlay route, as for the upscaler: the software path sends the receiver the sound alone.
        guard !wirelessAirPlayRoute else { return .notTaken(.wirelessAirPlayRoute) }
        guard !demuxedAudioLive else { return .notTaken(.demuxedAudioLive) }
        return .taken(DualLayerHDR10Plan(width: width, height: height,
                                         targetPeakNits: options.targetPeakNits,
                                         generatesHDR10Plus: options.generatesHDR10Plus))
    }

    /// What an in-session rebuild hands the next software host. The option turned off builds no
    /// stage; a disable latches the decoder to the base layer instead (never a native return), so
    /// the plan stays for the session and the rebuilt host re-arms the stage.
    static func forRebuild(
        sessionPlan: DualLayerHDR10Plan?, optionOn: Bool
    ) -> DualLayerHDR10Plan? {
        guard optionOn else { return nil }
        return sessionPlan
    }

    var plan: DualLayerHDR10Plan? {
        if case let .taken(plan) = self { return plan }
        return nil
    }

    /// The one diagnostic line for a load, or nil when the option is off.
    var logLine: String? {
        switch self {
        case .notTaken(.preferenceOff):
            return nil
        case let .taken(plan) where plan.generatesHDR10Plus:
            return "[DualLayerHDR10] taken: \(plan.width)x\(plan.height), composed FEL with generated HDR10+, "
                + "no tone map, strip RPU, present HDR10"
        case let .taken(plan):
            return String(format: "[DualLayerHDR10] taken: %dx%d, tone map composed FEL to %g nit, strip RPU, present HDR10",
                          plan.width, plan.height, plan.targetPeakNits)
        case let .notTaken(reason):
            return "[DualLayerHDR10] not taken (\(reason.text))"
        }
    }
}

extension DualLayerHDR10RouteDecision.Reason {
    var text: String {
        switch self {
        case .preferenceOff: return "videoProcessing is off"
        case .unsupportedOS: return "needs OS 26"
        case .notDualLayerRoute: return "the dual-layer route was not taken"
        case .avPlayerOutputRoute: return "the AVPlayer-output route presents the picture"
        case .displayTakesDolbyVision: return "the display takes Dolby Vision"
        case .displayNotHDR10: return "the display does not take HDR10"
        case .hdr10Plus: return "HDR10+ source"
        case .notFourTwoZero: return "source is not 8 or 10-bit 4:2:0"
        case .geometryUnknown: return "source size unknown"
        case .wirelessAirPlayRoute: return "a wireless AirPlay receiver holds the audio route"
        case .demuxedAudioLive: return "live stream with demuxed audio"
        }
    }
}
