import Testing
@testable import AetherEngine

/// The FEL-to-HDR10 route: `LoadOptions.videoProcessing` takes a Profile 7 FEL load the dual-layer
/// route took onto the tone-mapping stage only on a display that takes HDR10 but not Dolby Vision.
/// Everything else keeps its route, and the load says why in one line. The peak never refuses the
/// route: it is per-frame RPU L1, and a frame at or below the target takes the no-curve handoff.
@Suite("FEL-to-HDR10 takes only dual-layer Profile 7 on an HDR10-only display", .serialized)
struct DualLayerHDR10RouteDecisionTests {

    private static let target = VideoProcessingOptions(targetPeakNits: 800)

    private static func decide(
        options: VideoProcessingOptions? = target, osSupportsStage: Bool = true,
        dualLayerTaken: Bool = true, avPlayerOutputRoute: Bool = false,
        displayTakesDolbyVision: Bool = false, displayTakesHDR10: Bool = true,
        carriesHDR10Plus: Bool = false, width: Int = 3840, height: Int = 2160,
        isFourTwoZero: Bool = true, wirelessAirPlayRoute: Bool = false, demuxedAudioLive: Bool = false
    ) -> DualLayerHDR10RouteDecision {
        DualLayerHDR10RouteDecision.decide(
            options: options, osSupportsStage: osSupportsStage, dualLayerTaken: dualLayerTaken,
            avPlayerOutputRoute: avPlayerOutputRoute, displayTakesDolbyVision: displayTakesDolbyVision,
            displayTakesHDR10: displayTakesHDR10, carriesHDR10Plus: carriesHDR10Plus,
            width: width, height: height, isFourTwoZero: isFourTwoZero,
            wirelessAirPlayRoute: wirelessAirPlayRoute, demuxedAudioLive: demuxedAudioLive)
    }

    private static func plan() throws -> DualLayerHDR10Plan {
        try #require(decide().plan)
    }

    @Test func aDualLayerLoadOnAnHDR10OnlyDisplayIsTaken() throws {
        let plan = try Self.plan()
        #expect(plan.width == 3840 && plan.height == 2160)
        #expect(plan.targetPeakNits == 800)
        #expect(Self.decide().logLine
                == "[DualLayerHDR10] taken: 3840x2160, tone map composed FEL to 800 nit, strip RPU, present HDR10")
    }

    /// Off unless the host asks: tvOS does not say whether the display supports HDR10+.
    @Test func generatedHDR10PlusFollowsTheOption() throws {
        #expect(try Self.plan().generatesHDR10Plus == false)
        let asked = Self.decide(options: VideoProcessingOptions(targetPeakNits: 800, generatesHDR10Plus: true))
        #expect(asked.plan?.generatesHDR10Plus == true)
        #expect(asked.logLine == "[DualLayerHDR10] taken: 3840x2160, composed FEL with generated HDR10+, "
                + "no tone map, strip RPU, present HDR10")
        #expect(Self.decide(options: VideoProcessingOptions(targetPeakNits: 800, generatesHDR10Plus: true),
                            carriesHDR10Plus: true) == .notTaken(.hdr10Plus))
    }

    /// Each exit, with every earlier check passing, so the order is pinned too.
    @Test func everyOtherLoadKeepsItsRoute() {
        typealias R = DualLayerHDR10RouteDecision.Reason
        let cases: [(DualLayerHDR10RouteDecision, R)] = [
            (Self.decide(options: nil), .preferenceOff),
            (Self.decide(osSupportsStage: false), .unsupportedOS),
            (Self.decide(dualLayerTaken: false), .notDualLayerRoute),
            (Self.decide(avPlayerOutputRoute: true), .avPlayerOutputRoute),
            (Self.decide(displayTakesDolbyVision: true), .displayTakesDolbyVision),
            (Self.decide(displayTakesHDR10: false), .displayNotHDR10),
            (Self.decide(carriesHDR10Plus: true), .hdr10Plus),
            (Self.decide(isFourTwoZero: false), .notFourTwoZero),
            (Self.decide(width: 0), .geometryUnknown),
            (Self.decide(wirelessAirPlayRoute: true), .wirelessAirPlayRoute),
            (Self.decide(demuxedAudioLive: true), .demuxedAudioLive),
        ]
        for (decision, reason) in cases {
            #expect(decision == .notTaken(reason))
            if reason == .preferenceOff {
                #expect(decision.logLine == nil, "the option off logs nothing")
            } else {
                #expect(decision.logLine == "[DualLayerHDR10] not taken (\(reason.text))")
            }
        }
        #expect(R.displayTakesDolbyVision.text == "the display takes Dolby Vision")
        #expect(R.avPlayerOutputRoute.text == "the AVPlayer-output route presents the picture")
    }

    /// AE#348's gate runs beside a VOD load, so the panel may not be settled where the route is
    /// chosen. An opted-in dual-layer load settles it first, and an unsettled or SDR panel never
    /// takes the route. No format gate: a Profile 7 source reads `.dolbyVision`.
    @Test func theRouteReadsOnlyASettledHDRPanel() {
        #expect(AetherEngine.dualLayerHDR10SettlesPanelFirst(processingOn: true, dualLayerTaken: true))
        #expect(!AetherEngine.dualLayerHDR10SettlesPanelFirst(processingOn: false, dualLayerTaken: true),
                "the option off keeps the overlap")
        #expect(!AetherEngine.dualLayerHDR10SettlesPanelFirst(processingOn: true, dualLayerTaken: false),
                "no dual-layer route, nothing to settle for")

        func takes(settled: Bool, hdr: Bool) -> Bool {
            AetherEngine.dualLayerHDR10DisplayTakesHDR10(panelRoutingSettled: settled, routingPanelHDR: hdr)
        }
        #expect(!takes(settled: false, hdr: false), "an unsettled panel is no answer")
        #expect(!takes(settled: true, hdr: false), "a panel left in SDR would map the picture again")
        #expect(takes(settled: true, hdr: true))
        #expect(Self.decide(displayTakesHDR10: takes(settled: true, hdr: false)) == .notTaken(.displayNotHDR10))
    }

    @Test func aRebuildKeepsThePlanWhileTheOptionIsOn() throws {
        let plan = try Self.plan()
        #expect(DualLayerHDR10RouteDecision.forRebuild(sessionPlan: plan, optionOn: true) == plan)
        #expect(DualLayerHDR10RouteDecision.forRebuild(sessionPlan: plan, optionOn: false) == nil)
        #expect(DualLayerHDR10RouteDecision.forRebuild(sessionPlan: nil, optionOn: true) == nil)
    }

    @Test func aDisableKeepsWhatWasPublishedAndAddsTheReason() throws {
        let plan = try Self.plan()
        let ran = VideoProcessingStatus(stages: [.toneMap], sourcePeakNits: 1000, sourcePeak: .l1Max,
                                        targetPeakNits: plan.targetPeakNits)
        #expect(VideoProcessingStatus.afterProcessedFrame(ran, current: nil) == ran)
        let disabled = try #require(VideoProcessingStatus.afterFELDisable(reason: "over budget", current: ran))
        #expect(disabled.sourcePeakNits == 1000 && disabled.sourcePeak == .l1Max)
        #expect(disabled.targetPeakNits == plan.targetPeakNits)
        #expect(disabled.disabledReason == "over budget")
        #expect(VideoProcessingStatus.afterProcessedFrame(ran, current: disabled) == disabled,
                "a disable is not undone")
        #expect(VideoProcessingStatus.afterFELDisable(reason: "HDR10+", current: nil) == nil,
                "no measured peak yet, no honest status")
    }
}
