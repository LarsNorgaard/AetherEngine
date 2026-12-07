import Foundation
import AetherLibavcodec
import Testing
@testable import AetherEngine

/// `LoadOptions.videoProcessing` takes a Dolby Vision Profile 5 source when the display takes HDR10 but not
/// Dolby Vision and the load read the first RPU. A Dolby Vision display keeps Apple's Dolby Vision, and every
/// other Dolby Vision profile keeps its route.
@Suite("Picture processing takes Dolby Vision Profile 5 as HDR10")
struct VideoProcessingRouteTakesProfile5Tests {

    private static let target = VideoProcessingOptions(targetPeakNits: 1000)

    private static func ipt(peak: Double) -> FrameIPTParams {
        FrameIPTParams(payload: 0, sourcePeakNits: peak)
    }

    private static func decide(
        options: VideoProcessingOptions? = target, isProfile5: Bool = true,
        params: FrameIPTParams? = ipt(peak: 4000), displayTakesHDR10: Bool = true,
        displayTakesDolbyVision: Bool = false, isFourTwoZero: Bool = true,
        wirelessAirPlayRoute: Bool = false, stageFailedEarlier: @escaping (VideoProcessingPlan) -> Bool = { _ in false }
    ) -> VideoProcessingRouteDecision {
        VideoProcessingRouteDecision.decide(
            options: options, osSupportsStage: true, isPQ: false, isDolbyVision: true,
            carriesHDR10Plus: false, displayTakesHDR10: displayTakesHDR10, declared: nil,
            width: 3840, height: 2160, isFourTwoZero: isFourTwoZero, wirelessAirPlayRoute: wirelessAirPlayRoute,
            demuxedAudioLive: false, isDolbyVisionProfile5: isProfile5, dolbyVisionIPT: params,
            displayTakesDolbyVision: displayTakesDolbyVision, stageFailedEarlier: stageFailedEarlier)
    }

    @Test func profile5OnAnHDR10DisplayIsTakenWithATonemap() throws {
        let plan = try #require(Self.decide().plan)
        #expect(plan.ipt)
        #expect(plan.sourcePeakNits == 4000)
        #expect(plan.targetPeakNits == 1000)
        #expect(plan.curve == BT2390ToneCurve(sourcePeakNits: 4000, targetPeakNits: 1000))
        #expect(plan.width == 3840 && plan.height == 2160)
    }

    @Test func profile5AtOrBelowTheTargetIsReconstructedWithoutACurve() throws {
        let plan = try #require(Self.decide(params: Self.ipt(peak: 1000)).plan)
        #expect(plan.ipt)
        #expect(plan.curve == nil)
        #expect(plan.sourcePeakNits == 1000)
    }

    @Test func profile5OnADolbyVisionDisplayKeepsAppleDolbyVision() {
        #expect(Self.decide(displayTakesDolbyVision: true) == .notTaken(.dolbyVision))
    }

    @Test func profile5OnADisplayWithoutHDR10IsNotTaken() {
        #expect(Self.decide(displayTakesHDR10: false) == .notTaken(.displayNotHDR10))
    }

    @Test func profile5WithNoReadableRPUPlaysNative() {
        #expect(Self.decide(params: nil) == .notTaken(.noStaticMetadata))
        #expect(Self.decide(params: Self.ipt(peak: 0)) == .notTaken(.noStaticMetadata))
    }

    @Test func profile5KeepsTheOtherExits() {
        #expect(Self.decide(options: nil) == .notTaken(.preferenceOff))
        #expect(Self.decide(isFourTwoZero: false) == .notTaken(.notFourTwoZero))
        #expect(Self.decide(wirelessAirPlayRoute: true) == .notTaken(.wirelessAirPlayRoute))
        #expect(Self.decide(params: Self.ipt(peak: 4000), stageFailedEarlier: { _ in true })
                == .notTaken(.stageFailedEarlier))
        // The target below a third of the peak on the PQ scale has no knee.
        #expect(Self.decide(options: VideoProcessingOptions(targetPeakNits: 1), params: Self.ipt(peak: 4000))
                == .notTaken(.targetTooLow(sourcePeakNits: 4000, targetPeakNits: 1)))
    }

    /// Profile 20, AV1 Profile 10 and Profile 7 / 8 reach the decision as Dolby Vision without the flag.
    @Test func everyOtherDolbyVisionProfileIsUnchanged() {
        #expect(Self.decide(isProfile5: false) == .notTaken(.dolbyVision))
        #expect(Self.decide(isProfile5: false, params: nil, displayTakesDolbyVision: true) == .notTaken(.dolbyVision))
    }

    @Test func theLogLineSaysProfile5() throws {
        let line = try #require(Self.decide().logLine)
        #expect(line.contains("Dolby Vision Profile 5 to PQ"))
        #expect(line.contains("tone map 4000 nit"))
    }

    @Test func aProfile5PlanIsNotRepresentedOnTheSoftwarePathOnlyWithoutTheRoute() {
        #expect(VideoRoutingPolicy.softwarePathCannotRepresent(
            codecID: AV_CODEC_ID_HEVC, dvProfile: 5, dvBlCompatID: 0))
        #expect(!VideoRoutingPolicy.softwarePathCannotRepresent(
            codecID: AV_CODEC_ID_HEVC, dvProfile: 5, dvBlCompatID: 0, reconstructsDolbyVisionProfile5: true))
    }
}
