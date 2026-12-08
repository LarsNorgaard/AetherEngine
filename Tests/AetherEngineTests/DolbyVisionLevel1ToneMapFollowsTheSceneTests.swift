import Foundation
import Testing
@testable import AetherEngine

/// A Dolby Vision Profile 5 frame maps from its scene's own peak (RPU Level 1 `max_pq`) when
/// `VideoProcessingOptions.followsDolbyVisionLevel1` is on: a scene at or below the target passes unchanged,
/// a brighter one gets the curve for its peak, and the title's curve is the ceiling. All of it is pure CPU
/// code: the GPU only receives the params this picks.
@Suite("Dolby Vision Level 1 follows the scene's peak")
struct DolbyVisionLevel1ToneMapFollowsTheSceneTests {

    /// 4000 nit title, 600 nit display.
    private static let titleCurve = BT2390ToneCurve(sourcePeakNits: 4000, targetPeakNits: 600)!

    private static func selector(follows: Bool = true) -> SceneToneMapSelector {
        SceneToneMapSelector(curve: titleCurve, followsLevel1: follows)
    }

    // MARK: Scene peak

    @Test func scenePeakWithoutLevel1IsTheTitlePeak() {
        #expect(BT2390ToneCurve.scenePeakNits(l1MaxPQ: nil, titlePeakNits: 4000) == 4000)
        #expect(BT2390ToneCurve.scenePeakNits(l1MaxPQ: 0, titlePeakNits: 4000) == 4000)
    }

    @Test func scenePeakIsNeverAboveTheTitlePeak() {
        // PQ 0.9 is far above 1000 nit and 1.0 is 10000 nit: both clamp to a 1000 nit title.
        #expect(BT2390ToneCurve.scenePeakNits(l1MaxPQ: 0.9, titlePeakNits: 1000) == 1000)
        #expect(BT2390ToneCurve.scenePeakNits(l1MaxPQ: 1.0, titlePeakNits: 1000) == 1000)
    }

    @Test func scenePeakIsTheLevel1PeakInNit() {
        #expect(abs(BT2390ToneCurve.scenePeakNits(l1MaxPQ: 0.5081, titlePeakNits: 4000) - 100) < 1)
        #expect(abs(BT2390ToneCurve.scenePeakNits(l1MaxPQ: 0.7518, titlePeakNits: 4000) - 1000) < 1)
    }

    // MARK: Identity params

    @Test func identityParamsReturnEveryValueUnchanged() {
        let identity = FrameChainToneMapParams.identity
        #expect(identity.kneePQ >= 1)
        for e: Float in [0, 0.001, 0.25, 0.5, 0.7518, 0.9, 1.0, 1.05] {
            #expect(identity.apply(e) == e, "\(e)")
        }
    }

    @Test func theCPUMirrorOfTheShaderMatchesTheCurve() throws {
        let curve = Self.titleCurve
        let params = FrameChainToneMapParams(curve)
        for i in 0 ... 1023 {
            let e = Float(i) / 1023
            #expect(abs(params.apply(e) - Float(curve.map(pq: Double(e)))) * 1023 < 0.1, "\(e)")
        }
    }

    // MARK: Per-scene choice

    @Test func aSceneAtOrBelowTheTargetPassesUnchanged() {
        var s = Self.selector()
        // 0.5081 PQ is about 100 nit, below the 600 nit target.
        let dim = s.select(l1MaxPQ: 0.5081).selection
        #expect(dim.params == .identity)
        #expect(!dim.toneMaps)
        #expect(abs(dim.scenePeakNits - 100) < 1)
        // Just under the target is still a pass-through (the PQ round trip is not exact at the target itself).
        let atTarget = s.select(l1MaxPQ: BT2390ToneCurve.pq(nits: 599)).selection
        #expect(atTarget.params == .identity && !atTarget.toneMaps)
    }

    @Test func aBrighterSceneGetsTheCurveForItsOwnPeak() throws {
        var s = Self.selector()
        let l1 = 0.7518 // about 1000 nit
        let bright = s.select(l1MaxPQ: l1).selection
        let expectedPeak = BT2390ToneCurve.scenePeakNits(l1MaxPQ: l1, titlePeakNits: 4000)
        let curve = try #require(BT2390ToneCurve(sourcePeakNits: expectedPeak, targetPeakNits: 600))
        #expect(bright.toneMaps)
        #expect(bright.params == FrameChainToneMapParams(curve))
        #expect(bright.params != FrameChainToneMapParams(Self.titleCurve))
        #expect(abs(bright.scenePeakNits - 1000) < 1)
    }

    @Test func aSceneAboveTheTitlePeakGetsTheTitleCurve() {
        var s = Self.selector()
        let top = s.select(l1MaxPQ: 1.0).selection
        #expect(top.params == FrameChainToneMapParams(Self.titleCurve))
        #expect(top.scenePeakNits == 4000 && top.toneMaps)
    }

    @Test func aFrameWithoutLevel1GetsTheTitleCurve() {
        var s = Self.selector()
        #expect(s.select(l1MaxPQ: nil).selection.params == FrameChainToneMapParams(Self.titleCurve))
        #expect(s.select(l1MaxPQ: 0).selection.params == FrameChainToneMapParams(Self.titleCurve))
    }

    @Test func theParamsAreRebuiltOnlyWhenLevel1Changes() {
        var s = Self.selector()
        #expect(s.select(l1MaxPQ: 0.7518).changed)
        #expect(!s.select(l1MaxPQ: 0.7518).changed)
        #expect(!s.select(l1MaxPQ: 0.7518).changed)
        #expect(s.select(l1MaxPQ: 0.5081).changed)
        #expect(!s.select(l1MaxPQ: 0.5081).changed)
        // Two dim scenes with different Level 1 are both "no tone map" but still named separately for the log.
        #expect(s.select(l1MaxPQ: 0.4).changed)
    }

    @Test func withTheOptionOffEveryFrameGetsTheStaticCurve() {
        var s = Self.selector(follows: false)
        let staticParams = FrameChainToneMapParams(Self.titleCurve)
        for l1 in [nil, 0.0, 0.3, 0.5081, 0.7518, 1.0] as [Double?] {
            let r = s.select(l1MaxPQ: l1)
            #expect(r.selection.params == staticParams)
            #expect(r.selection.toneMaps && r.selection.scenePeakNits == 4000)
            #expect(!r.changed)
        }
    }

    // MARK: Option and plan

    @Test func theOptionDefaultsOn() {
        #expect(VideoProcessingOptions(targetPeakNits: 600).followsDolbyVisionLevel1)
        #expect(!VideoProcessingOptions(targetPeakNits: 600, followsDolbyVisionLevel1: false)
            .followsDolbyVisionLevel1)
        #expect(VideoProcessingOptions(targetPeakNits: 600)
            != VideoProcessingOptions(targetPeakNits: 600, followsDolbyVisionLevel1: false))
    }

    private static func plan(options: VideoProcessingOptions, peak: Double = 4000) -> VideoProcessingPlan? {
        let decision = VideoProcessingRouteDecision.decide(
            options: options, osSupportsStage: true, isPQ: false, isDolbyVision: true,
            carriesHDR10Plus: false, displayTakesHDR10: true, declared: nil,
            width: 3840, height: 2160, isFourTwoZero: true, wirelessAirPlayRoute: false,
            demuxedAudioLive: false, isDolbyVisionProfile5: true,
            dolbyVisionIPT: FrameIPTParams(payload: 0, sourcePeakNits: peak))
        if case let .taken(plan) = decision { return plan }
        return nil
    }

    @Test func aProfile5PlanFollowsLevel1AndKeepsTheTitlePeakInItsStatus() throws {
        let plan = try #require(Self.plan(options: VideoProcessingOptions(targetPeakNits: 600)))
        #expect(plan.followsLevel1)
        #expect(plan.sourcePeak == .dolbyVisionL1)
        let status = VideoProcessingStatus(plan: plan)
        #expect(status.sourcePeak == .dolbyVisionL1 && status.sourcePeakNits == 4000)
    }

    @Test func withTheOptionOffTheProfile5PlanIsAsBefore() throws {
        let plan = try #require(Self.plan(options: VideoProcessingOptions(targetPeakNits: 600,
                                                                          followsDolbyVisionLevel1: false)))
        #expect(!plan.followsLevel1)
        #expect(plan.sourcePeak == .mastering)
    }

    @Test func aTitleAtOrBelowTheTargetHasNothingToFollow() throws {
        let plan = try #require(Self.plan(options: VideoProcessingOptions(targetPeakNits: 1000), peak: 800))
        #expect(plan.curve == nil)
        #expect(!plan.followsLevel1 && plan.sourcePeak == .mastering)
    }
}

#if DualLayerDolbyVision
@Suite("Dolby Vision Profile 5 parameters carry Level 1")
struct DolbyVisionIPTParamsCarryLevel1Tests {
    @Test func theFixtureRPUsLevel1PeakIsAPQFraction() throws {
        let params = try #require(DolbyVisionIPTFixture.params())
        // Not every RPU has Level 1; when it does, max_pq / 4095 is in 0...1 and not above the title's range.
        if let l1 = params.l1MaxPQ {
            #expect(l1 >= 0 && l1 <= 1)
        }
    }

    @Test func level1IsPartOfTheParametersEquality() throws {
        var a = try #require(DolbyVisionIPTFixture.params())
        let b = a
        a.l1MaxPQ = (b.l1MaxPQ ?? 0) + 0.1
        #expect(a != b)
    }
}
#endif
