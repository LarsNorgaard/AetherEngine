import Foundation
import Testing
@testable import AetherEngine

/// A measured scene peak (`VideoProcessingOptions.measuresHDR10ScenePeak`) picks the HDR10 tone map the way
/// Level 1 picks a Profile 5 one: a scene above the target gets the curve for its peak, one at or below it
/// passes unchanged, and the title's curve is the ceiling. Pure CPU code.
@Suite("Measured scene peak picks the tone map")
struct MeasuredScenePeakPicksTheToneMapTests {

    /// 4000 nit title, 600 nit display.
    private static let titleCurve = BT2390ToneCurve(sourcePeakNits: 4000, targetPeakNits: 600)!

    private static func selector() -> SceneToneMapSelector {
        SceneToneMapSelector(curve: titleCurve, followsLevel1: false)
    }

    private static func pq(_ nits: Double) -> Double { BT2390ToneCurve.pq(nits: nits) }

    @Test func aMeasuredPeakAboveTheTargetGivesTheCurveFromThatPeak() throws {
        var s = Self.selector()
        let selection = s.select(measuredPeakPQ: Self.pq(1200)).selection
        #expect(selection.toneMaps)
        #expect(abs(selection.scenePeakNits - 1200) < 2)
        let curve = try #require(BT2390ToneCurve(sourcePeakNits: selection.scenePeakNits, targetPeakNits: 600))
        #expect(selection.params == FrameChainToneMapParams(curve))
        #expect(selection.params != FrameChainToneMapParams(Self.titleCurve))
    }

    @Test func aMeasuredPeakAtOrBelowTheTargetPassesUnchanged() {
        var s = Self.selector()
        for nits in [100.0, 500.0, 599.0] {
            let selection = s.select(measuredPeakPQ: Self.pq(nits)).selection
            #expect(selection.params == .identity && !selection.toneMaps, "\(nits) nit")
        }
        let black = s.select(measuredPeakPQ: 0).selection
        #expect(black.params == .identity && !black.toneMaps)
    }

    @Test func aMeasuredPeakAboveTheTitlePeakGetsTheTitleCurve() {
        var s = Self.selector()
        for pq in [Self.pq(4000), Self.pq(8000), 1.0, 3.0] {
            let selection = s.select(measuredPeakPQ: pq).selection
            #expect(selection.params == FrameChainToneMapParams(Self.titleCurve), "\(pq)")
            #expect(selection.scenePeakNits == 4000 && selection.toneMaps)
        }
    }

    @Test func aValueThatIsNotANumberGetsTheTitleCurve() {
        var s = Self.selector()
        #expect(s.select(measuredPeakPQ: .nan).selection.params == FrameChainToneMapParams(Self.titleCurve))
    }

    @Test func theParamsAreRebuiltOnlyWhenThePeakMovesByAPQCode() {
        var s = Self.selector()
        let base = 700.0 / 1023
        #expect(s.select(measuredPeakPQ: base).changed)
        #expect(!s.select(measuredPeakPQ: base).changed)
        #expect(!s.select(measuredPeakPQ: base + 0.2 / 1023).changed)
        #expect(!s.select(measuredPeakPQ: base - 0.2 / 1023).changed)
        #expect(s.select(measuredPeakPQ: base + 1.0 / 1023).changed)
    }

    @Test func theLevel1ChoiceIsNotAffected() {
        var s = SceneToneMapSelector(curve: Self.titleCurve, followsLevel1: true)
        #expect(s.select(l1MaxPQ: 0.7518).changed)
        #expect(!s.select(l1MaxPQ: 0.7518).changed)
        #expect(s.select(l1MaxPQ: 0.5081).selection.params == .identity)
    }

    // MARK: Plan

    private static let master = HDR10StaticMetadata(maxCLL: 4000, maxFALL: 400, masteringPeakNits: 4000,
                                                    masteringMinNits: 0.005)

    private static func decision(options: VideoProcessingOptions, profile5: Bool = false,
                                 hdr10Plus: Bool = false) -> VideoProcessingRouteDecision {
        VideoProcessingRouteDecision.decide(
            options: options, osSupportsStage: true, isPQ: !profile5, isDolbyVision: profile5,
            carriesHDR10Plus: hdr10Plus, displayTakesHDR10: true, declared: profile5 ? nil : master,
            width: 3840, height: 2160, isFourTwoZero: true, wirelessAirPlayRoute: false, demuxedAudioLive: false,
            isDolbyVisionProfile5: profile5,
            dolbyVisionIPT: profile5 ? FrameIPTParams(payload: 0, sourcePeakNits: 4000) : nil)
    }

    @Test func theOptionIsOffByDefault() {
        #expect(!VideoProcessingOptions(targetPeakNits: 600).measuresHDR10ScenePeak)
        #expect(VideoProcessingOptions(targetPeakNits: 600) != VideoProcessingOptions(targetPeakNits: 600,
                                                                                      measuresHDR10ScenePeak: true))
    }

    @Test func theOptionSetsThePlanFlagForAnHDR10PlanWithACurve() throws {
        let plan = try #require(Self.decision(options: VideoProcessingOptions(targetPeakNits: 600,
                                                                              measuresHDR10ScenePeak: true)).plan)
        #expect(plan.measuresScenePeak && plan.curve != nil && !plan.ipt)
        #expect(plan.sourcePeak == .measured)
        let status = VideoProcessingStatus(plan: plan)
        #expect(status.sourcePeak == .measured && status.sourcePeakNits == 4000)
    }

    @Test func withTheOptionOffThePlanIsAsBefore() throws {
        let plan = try #require(Self.decision(options: VideoProcessingOptions(targetPeakNits: 600)).plan)
        #expect(!plan.measuresScenePeak)
        #expect(plan.sourcePeak == .mastering)
    }

    @Test func aProfile5PlanNeverMeasures() throws {
        let plan = try #require(Self.decision(options: VideoProcessingOptions(targetPeakNits: 600,
                                                                              measuresHDR10ScenePeak: true),
                                              profile5: true).plan)
        #expect(plan.ipt && !plan.measuresScenePeak)
        #expect(plan.sourcePeak == .dolbyVisionL1)
    }

    @Test func aTitleAtOrBelowTheTargetAndHDR10PlusAreNotTaken() {
        let options = VideoProcessingOptions(targetPeakNits: 4000, measuresHDR10ScenePeak: true)
        #expect(Self.decision(options: options).plan == nil)
        let on = VideoProcessingOptions(targetPeakNits: 600, measuresHDR10ScenePeak: true)
        #expect(Self.decision(options: on, hdr10Plus: true).plan == nil)
    }
}
