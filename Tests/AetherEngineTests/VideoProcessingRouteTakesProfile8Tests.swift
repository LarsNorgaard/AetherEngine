import Foundation
import AetherLibavcodec
import Testing
@testable import AetherEngine

/// `LoadOptions.videoProcessing` takes a Dolby Vision Profile 8.x source when the display takes HDR10 but not
/// Dolby Vision: the HDR10-compatible base layer is tone mapped like an HDR10 title and presented as HDR10.
/// A Dolby Vision display keeps Apple's Dolby Vision, an SDR-base Profile 8.2 stays native, and every other
/// Dolby Vision profile keeps its route.
@Suite("Picture processing takes Dolby Vision Profile 8.x as HDR10")
struct VideoProcessingRouteTakesProfile8Tests {

    private static let target = VideoProcessingOptions(targetPeakNits: 1000)

    private static let declared = HDR10StaticMetadata(maxCLL: 4000, maxFALL: 400,
                                                      masteringPeakNits: 4000, masteringMinNits: 0.0001)

    private static func decide(
        options: VideoProcessingOptions? = target, isProfile8: Bool = true,
        isPQ: Bool = true, displayTakesHDR10: Bool = true, displayTakesDolbyVision: Bool = false,
        carriesHDR10Plus: Bool = false, declared: HDR10StaticMetadata? = declared,
        isFourTwoZero: Bool = true, hardwareDecodesHEVC: Bool = true,
        wirelessAirPlayRoute: Bool = false, demuxedAudioLive: Bool = false,
        stageFailedEarlier: @escaping (VideoProcessingPlan) -> Bool = { _ in false }
    ) -> VideoProcessingRouteDecision {
        VideoProcessingRouteDecision.decide(
            options: options, osSupportsStage: true, isPQ: isPQ, isDolbyVision: true,
            carriesHDR10Plus: carriesHDR10Plus, displayTakesHDR10: displayTakesHDR10, declared: declared,
            width: 3840, height: 2160, isFourTwoZero: isFourTwoZero, wirelessAirPlayRoute: wirelessAirPlayRoute,
            demuxedAudioLive: demuxedAudioLive, isDolbyVisionProfile8: isProfile8,
            hardwareDecodesHEVC: hardwareDecodesHEVC,
            displayTakesDolbyVision: displayTakesDolbyVision, stageFailedEarlier: stageFailedEarlier)
    }

    @Test func profile8OnAnHDR10DisplayIsTakenWithATonemap() throws {
        let plan = try #require(Self.decide().plan)
        #expect(plan.profile8)
        #expect(!plan.ipt)
        #expect(plan.sourcePeakNits == 4000)
        #expect(plan.targetPeakNits == 1000)
        #expect(plan.curve == BT2390ToneCurve(sourcePeakNits: 4000, targetPeakNits: 1000))
        #expect(plan.sourcePeak == .mastering)
        #expect(plan.width == 3840 && plan.height == 2160)
    }

    @Test func profile8UsesMaxCLLWhenItIsBelowTheMasteringPeak() throws {
        let low = HDR10StaticMetadata(maxCLL: 1500, maxFALL: 100, masteringPeakNits: 4000, masteringMinNits: 0.0001)
        let plan = try #require(Self.decide(declared: low).plan)
        #expect(plan.sourcePeak == .maxCLL)
        #expect(plan.sourcePeakNits == 1500)
        #expect(plan.curve == BT2390ToneCurve(sourcePeakNits: 1500, targetPeakNits: 1000))
    }

    @Test func profile8WithTheConversionOffIsLeftToAppleDecoder() {
        let off = VideoProcessingOptions(targetPeakNits: 1000, convertsDolbyVisionProfile8: false)
        #expect(Self.decide(options: off) == .notTaken(.profile8LeftToApple))
        #expect(Self.decide().plan != nil)
    }

    @Test func profile8OnADolbyVisionDisplayKeepsAppleDolbyVision() {
        #expect(Self.decide(displayTakesDolbyVision: true) == .notTaken(.dolbyVision))
        let off = VideoProcessingOptions(targetPeakNits: 1000, convertsDolbyVisionProfile8: false)
        #expect(Self.decide(options: off, displayTakesDolbyVision: true) == .notTaken(.dolbyVision))
    }

    @Test func profile8OnADisplayWithoutHDR10IsNotTaken() {
        #expect(Self.decide(displayTakesHDR10: false) == .notTaken(.displayNotHDR10))
    }

    @Test func profile8WithAnSDRBaseLayerIsNotTaken() {
        // Profile 8.2: the base layer is SDR, so there is no HDR10 picture to map.
        #expect(Self.decide(isPQ: false) == .notTaken(.notHDR10))
    }

    @Test func profile8CarryingHDR10PlusIsNotTaken() {
        #expect(Self.decide(carriesHDR10Plus: true) == .notTaken(.hdr10Plus))
    }

    @Test func profile8WithoutDeclaredMetadataIsNotTaken() {
        #expect(Self.decide(declared: nil) == .notTaken(.noStaticMetadata))
    }

    @Test func profile8AtOrBelowTheTargetIsNotTaken() {
        let dim = HDR10StaticMetadata(maxCLL: 800, maxFALL: 100, masteringPeakNits: 800, masteringMinNits: 0.0001)
        #expect(Self.decide(declared: dim)
                == .notTaken(.peakAtOrBelowTarget(sourcePeakNits: 800, targetPeakNits: 1000)))
    }

    @Test func profile8KeepsTheOtherExits() {
        #expect(Self.decide(options: nil) == .notTaken(.preferenceOff))
        #expect(Self.decide(isFourTwoZero: false) == .notTaken(.notFourTwoZero))
        #expect(Self.decide(hardwareDecodesHEVC: false) == .notTaken(.hardwareHEVCDecodeUnavailable))
        #expect(Self.decide(wirelessAirPlayRoute: true) == .notTaken(.wirelessAirPlayRoute))
        #expect(Self.decide(demuxedAudioLive: true) == .notTaken(.demuxedAudioLive))
        #expect(Self.decide(stageFailedEarlier: { _ in true }) == .notTaken(.stageFailedEarlier))
        // The target below a third of the peak on the PQ scale has no knee.
        #expect(Self.decide(options: VideoProcessingOptions(targetPeakNits: 1))
                == .notTaken(.targetTooLow(sourcePeakNits: 4000, targetPeakNits: 1)))
    }

    /// The Profile 5 flag does not take a Profile 8 source and the other way round; every other Dolby Vision
    /// profile is unchanged.
    @Test func theFlagsAreProfileSpecific() {
        #expect(Self.decide(isProfile8: false) == .notTaken(.dolbyVision))
        let p5Only = VideoProcessingOptions(targetPeakNits: 1000, convertsDolbyVisionProfile8: false)
        #expect(Self.decide(options: p5Only) == .notTaken(.profile8LeftToApple))
        let p8Only = VideoProcessingOptions(targetPeakNits: 1000, convertsDolbyVisionProfile5: false)
        #expect(Self.decide(options: p8Only).plan?.profile8 == true)
    }

    /// An HDR10 title is still tone mapped with the Profile 8 conversion off.
    @Test func anHDR10TitleIsStillToneMappedWithTheProfile8ConversionOff() {
        let off = VideoProcessingOptions(targetPeakNits: 1000, convertsDolbyVisionProfile8: false)
        let decision = VideoProcessingRouteDecision.decide(
            options: off, osSupportsStage: true, isPQ: true, isDolbyVision: false,
            carriesHDR10Plus: false, displayTakesHDR10: true, declared: Self.declared,
            width: 3840, height: 2160, isFourTwoZero: true, wirelessAirPlayRoute: false, demuxedAudioLive: false)
        #expect(decision.plan != nil)
        #expect(decision.plan?.profile8 == false)
    }

    @Test func theLogLineSaysProfile8() throws {
        let line = try #require(Self.decide().logLine)
        #expect(line.contains("Dolby Vision Profile 8.x base layer"))
        #expect(line.contains("tone map 4000 nit"))
    }

    @Test func theLogLineNamesTheAppleLeave() throws {
        let off = VideoProcessingOptions(targetPeakNits: 1000, convertsDolbyVisionProfile8: false)
        let line = try #require(Self.decide(options: off).logLine)
        #expect(line.contains("left to Apple's decoder"))
    }

    @Test func theVerdictLineSaysWhichWayProfile8Went() {
        let taken = AetherEngine.dolbyVisionProfile8VerdictLine(isHEVCProfile8: true, conversionAsked: true,
                                                                decision: Self.decide())
        #expect(taken?.contains("[DV P8] own tone map taken") == true)
        let left = AetherEngine.dolbyVisionProfile8VerdictLine(
            isHEVCProfile8: true,
            conversionAsked: false,
            decision: .notTaken(.profile8LeftToApple))
        #expect(left?.contains("[DV P8] native dvh1 path") == true)
        #expect(AetherEngine.dolbyVisionProfile8VerdictLine(isHEVCProfile8: false, conversionAsked: true,
                                                             decision: Self.decide()) == nil)
    }
}
