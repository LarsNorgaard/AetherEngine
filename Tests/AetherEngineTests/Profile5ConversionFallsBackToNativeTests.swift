import Foundation
import Testing
@testable import AetherEngine

/// A Dolby Vision Profile 5 conversion that switches itself off, or whose frames keep lacking RPU parameters,
/// hands the session to the native route: the plan is remembered as failed, so the reload's route decision
/// is `.stageFailedEarlier`.
@Suite("Profile 5 conversion falls back to the native route")
struct Profile5ConversionFallsBackToNativeTests {

    private static let target = VideoProcessingOptions(targetPeakNits: 1000)

    /// The failure memory is a process-wide global and suites run in parallel: no `reset()`, and a geometry no
    /// other test uses, so the entries here never meet another test's.
    private static let width = 3841, height = 2161

    private static func iptPlan(peak: Double = 4000) -> VideoProcessingPlan {
        let source = HDR10StaticMetadata(maxCLL: Int(peak), maxFALL: 0, masteringPeakNits: peak, masteringMinNits: 0.0001)
        return VideoProcessingPlan(
            width: width, height: height, source: source, sourcePeak: .mastering, targetPeakNits: 1000,
            curve: BT2390ToneCurve(sourcePeakNits: peak, targetPeakNits: 1000), ipt: true)
    }

    private static func hdr10Plan() -> VideoProcessingPlan {
        let source = HDR10StaticMetadata(maxCLL: 4000, maxFALL: 0, masteringPeakNits: 4000, masteringMinNits: 0.0001)
        return VideoProcessingPlan(
            width: 3840, height: 2160, source: source, sourcePeak: .mastering, targetPeakNits: 1000,
            curve: BT2390ToneCurve(sourcePeakNits: 4000, targetPeakNits: 1000))
    }

    private static func decide(stageFailedEarlier: @escaping (VideoProcessingPlan) -> Bool) -> VideoProcessingRouteDecision {
        VideoProcessingRouteDecision.decide(
            options: target, osSupportsStage: true, isPQ: false, isDolbyVision: true,
            carriesHDR10Plus: false, displayTakesHDR10: true, declared: nil,
            width: width, height: height, isFourTwoZero: true, wirelessAirPlayRoute: false,
            demuxedAudioLive: false, isDolbyVisionProfile5: true,
            dolbyVisionIPT: FrameIPTParams(payload: 0, sourcePeakNits: 4000),
            hardwareDecodesHEVC: true, displayTakesDolbyVision: false, stageFailedEarlier: stageFailedEarlier)
    }

    @Test func aDisabledIPTPlanFallsBack() {
        #expect(AetherEngine.profile5FallbackNeeded(plan: Self.iptPlan(), disabled: true, framesWithoutParams: 0))
    }

    @Test func iptFramesWithoutParametersFallBackAtTheLimit() {
        let plan = Self.iptPlan()
        #expect(AetherEngine.profile5FallbackNeeded(plan: plan, disabled: false, framesWithoutParams: 48))
        #expect(AetherEngine.profile5FallbackNeeded(plan: plan, disabled: false, framesWithoutParams: 500))
        #expect(!AetherEngine.profile5FallbackNeeded(plan: plan, disabled: false, framesWithoutParams: 47))
        #expect(!AetherEngine.profile5FallbackNeeded(plan: plan, disabled: false, framesWithoutParams: 0))
    }

    @Test func aNonIPTPlanNeverTakesThisFallback() {
        let plan = Self.hdr10Plan()
        #expect(!AetherEngine.profile5FallbackNeeded(plan: plan, disabled: true, framesWithoutParams: 0))
        #expect(!AetherEngine.profile5FallbackNeeded(plan: plan, disabled: false, framesWithoutParams: 1000))
    }

    @Test func aRecordedIPTPlanIsNotTakenAgain() throws {
        let plan = try #require(Self.decide(stageFailedEarlier: { _ in false }).plan)
        #expect(plan.ipt)
        VideoProcessingFailureMemory.record(plan, frameRate: 23.976)
        let again = Self.decide(stageFailedEarlier: { VideoProcessingFailureMemory.contains($0, frameRate: 23.976) })
        #expect(again == .notTaken(.stageFailedEarlier))
        // Another frame rate at or above the failed one is refused too; a slower one is not.
        #expect(VideoProcessingFailureMemory.contains(plan, frameRate: 24))
        #expect(!VideoProcessingFailureMemory.contains(plan, frameRate: 12))
    }
}
