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
        wirelessAirPlayRoute: Bool = false, hardwareDecodesHEVC: Bool = true,
        stageFailedEarlier: @escaping (VideoProcessingPlan) -> Bool = { _ in false }
    ) -> VideoProcessingRouteDecision {
        VideoProcessingRouteDecision.decide(
            options: options, osSupportsStage: true, isPQ: false, isDolbyVision: true,
            carriesHDR10Plus: false, displayTakesHDR10: displayTakesHDR10, declared: nil,
            width: 3840, height: 2160, isFourTwoZero: isFourTwoZero, wirelessAirPlayRoute: wirelessAirPlayRoute,
            demuxedAudioLive: false, isDolbyVisionProfile5: isProfile5, dolbyVisionIPT: params,
            hardwareDecodesHEVC: hardwareDecodesHEVC,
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

    @Test func profile5WithTheConversionOffIsLeftToAppleDecoder() {
        let off = VideoProcessingOptions(targetPeakNits: 1000, convertsDolbyVisionProfile5: false)
        #expect(Self.decide(options: off) == .notTaken(.profile5LeftToApple))
        #expect(Self.decide(options: off, params: nil) == .notTaken(.profile5LeftToApple))
        #expect(Self.decide().plan != nil)
    }

    @Test func anHDR10TitleIsStillToneMappedWithTheProfile5ConversionOff() {
        let off = VideoProcessingOptions(targetPeakNits: 1000, convertsDolbyVisionProfile5: false)
        let declared = HDR10StaticMetadata(maxCLL: 4000, maxFALL: 400, masteringPeakNits: 4000, masteringMinNits: 0.0001)
        let decision = VideoProcessingRouteDecision.decide(
            options: off, osSupportsStage: true, isPQ: true, isDolbyVision: false,
            carriesHDR10Plus: false, displayTakesHDR10: true, declared: declared,
            width: 3840, height: 2160, isFourTwoZero: true, wirelessAirPlayRoute: false, demuxedAudioLive: false)
        #expect(decision.plan != nil)
        #expect(decision.plan?.ipt == false)
    }

    @Test func theProfile5ConversionAloneLeavesHDR10ToTheDisplay() {
        let p5Only = VideoProcessingOptions(targetPeakNits: 1000, tonemapsHDR10: false)
        let declared = HDR10StaticMetadata(maxCLL: 4000, maxFALL: 400, masteringPeakNits: 4000, masteringMinNits: 0.0001)
        let hdr10 = VideoProcessingRouteDecision.decide(
            options: p5Only, osSupportsStage: true, isPQ: true, isDolbyVision: false,
            carriesHDR10Plus: false, displayTakesHDR10: true, declared: declared,
            width: 3840, height: 2160, isFourTwoZero: true, wirelessAirPlayRoute: false, demuxedAudioLive: false)
        #expect(hdr10 == .notTaken(.hdr10LeftToDisplay))
        #expect(Self.decide(options: p5Only).plan?.ipt == true)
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

    @Test func theLogLineNamesTheAppleLeave() throws {
        let off = VideoProcessingOptions(targetPeakNits: 1000, convertsDolbyVisionProfile5: false)
        let line = try #require(Self.decide(options: off).logLine)
        #expect(line.contains("left to Apple's decoder"))
    }

    @Test func aProfile5PlanIsNotRepresentedOnTheSoftwarePathOnlyWithoutTheRoute() {
        #expect(VideoRoutingPolicy.softwarePathCannotRepresent(
            codecID: AV_CODEC_ID_HEVC, dvProfile: 5, dvBlCompatID: 0))
        #expect(!VideoRoutingPolicy.softwarePathCannotRepresent(
            codecID: AV_CODEC_ID_HEVC, dvProfile: 5, dvBlCompatID: 0, reconstructsDolbyVisionProfile5: true))
    }

    @Test func profile5WithoutAHardwareHEVCDecoderIsNotTaken() {
        #expect(Self.decide(hardwareDecodesHEVC: false) == .notTaken(.hardwareHEVCDecodeUnavailable))
        #expect(Self.decide(hardwareDecodesHEVC: true).plan != nil)
    }

    /// The load-level gate: URL sources only, HEVC Profile 5 only, and only where the panel can be observed.
    @Test func theLoadMayTakeTheRouteOnlyForAUrlProfile5OnAnObservablePanel() {
        func may(on: Bool = true, opened: Bool = true, url: Bool = true, hevc: Bool = true, profile: Int? = 5,
                 observable: Bool = true, software: Bool = false) -> Bool {
            AetherEngine.videoProcessingMayTakeDolbyVisionProfile5(
                processingOn: on, probeOpened: opened, isURLSource: url, isHEVC: hevc, profile: profile,
                capabilitiesObservable: observable, routedSoftware: software)
        }
        #expect(may())
        #expect(!may(on: false))
        #expect(!may(opened: false))
        #expect(!may(url: false))        // a custom reader's rebuild would hand its host no plan
        #expect(!may(hevc: false))
        #expect(!may(profile: 8))
        #expect(!may(profile: 20))
        #expect(!may(software: true))    // routing chose software already: no native return to fall back to
        #expect(!may(observable: false)) // macOS: a Dolby Vision panel cannot be told from one without
    }

    /// Every software host: a Profile 5 source without a Profile 5 plan is refused.
    @Test func aSoftwareHostForProfile5WithoutAPlanIsRefused() {
        func cannot(codec: AVCodecID = AV_CODEC_ID_HEVC, profile: Int? = 5, rpu: Int? = nil, compat: Int? = 0,
                    baseLayerOnly: Bool = false, presentable: Bool = false, plan: Bool) -> Bool {
            AetherEngine.softwareHostCannotRepresentDolbyVision(
                codecID: codec, sourceDVProfile: profile, rpuProfile: rpu, blCompatID: compat,
                baseLayerOnly: baseLayerOnly, baseLayerPresentable: presentable, hostPlanIsProfile5: plan)
        }
        #expect(cannot(plan: false))
        #expect(!cannot(plan: true))
        #expect(!cannot(profile: 8, compat: 1, plan: false))
        #expect(!cannot(rpu: 8, plan: false))                                   // the RPU corrects the record
        #expect(!cannot(baseLayerOnly: true, presentable: true, plan: false))
        #expect(!cannot(codec: AV_CODEC_ID_H264, plan: false))
    }

    @Test func switchingTheOptionOffInPlaceIsRefusedForAProfile5Session() {
        var on = LoadOptions(); on.videoProcessing = Self.target
        let off = LoadOptions()
        #expect(SessionOptionCorrection.videoProcessingRouteRefusal(
            isCustomSource: true, current: on, proposed: off, sessionPlanIsProfile5: true)
            == .videoProcessingRouteNeedsFreshLoad)
        #expect(SessionOptionCorrection.videoProcessingRouteRefusal(
            isCustomSource: true, current: on, proposed: off) == nil)
    }

    /// An in-band parameter set source (empty hvcC) is unclassifiable to the strict verdict, so the load
    /// completes the probe's record before asking it. Only for a Profile 5 the route may take.
    @Test func anInBandProfile5SourceHasItsRecordCompletedBeforeTheHardwareCheck() {
        func completes(p5: Bool = true, hdr10: Bool = true, dv: Bool = false, opened: Bool = true,
                       video: Bool = true, live: Bool = false, seekable: Bool = true) -> Bool {
            AetherEngine.videoProcessingCompletesInBandRecord(
                isDolbyVisionProfile5: p5, displayTakesHDR10: hdr10, effectiveFormatIsDolbyVision: dv,
                probeOpened: opened, hasVideoStream: video, isLive: live, sourceSeekable: seekable)
        }
        #expect(completes())
        #expect(!completes(p5: false))
        #expect(!completes(hdr10: false))
        #expect(!completes(dv: true))
        #expect(!completes(opened: false))
        #expect(!completes(video: false))
        #expect(!completes(live: true))
        #expect(!completes(seekable: false))
    }
}
