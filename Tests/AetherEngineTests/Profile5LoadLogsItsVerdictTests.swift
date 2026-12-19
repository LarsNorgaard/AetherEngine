import Foundation
import Testing
@testable import AetherEngine

/// A Dolby Vision Profile 5 load logs one `[DV P5]` line that says which route it took, so a device log
/// answers "own conversion or Apple's decoder" without reading the route decision.
@Suite("Profile 5 load logs its verdict")
struct Profile5LoadLogsItsVerdictTests {

    private static func iptPlan(curve: Bool, followsLevel1: Bool) -> VideoProcessingPlan {
        let source = HDR10StaticMetadata(maxCLL: 4000, maxFALL: 0, masteringPeakNits: 4000, masteringMinNits: 0.0001)
        return VideoProcessingPlan(
            width: 3840, height: 2160, source: source, sourcePeak: followsLevel1 ? .dolbyVisionL1 : .mastering,
            targetPeakNits: 1000, curve: curve ? BT2390ToneCurve(sourcePeakNits: 4000, targetPeakNits: 1000) : nil,
            ipt: true, followsLevel1: followsLevel1)
    }

    @Test func aTakenIPTPlanLogsTheOwnConversion() throws {
        let line = try #require(AetherEngine.dolbyVisionProfile5VerdictLine(
            isHEVCProfile5: true, conversionAsked: true, conversionBuilt: true,
            decision: .taken(Self.iptPlan(curve: true, followsLevel1: true))))
        #expect(line.hasPrefix("[DV P5] own conversion taken"))
        #expect(line.contains("per-scene L1"))
        #expect(!line.contains("native dvh1 path"))
    }

    @Test func aPlanWithoutCurveSaysNoToneMap() throws {
        let line = try #require(AetherEngine.dolbyVisionProfile5VerdictLine(
            isHEVCProfile5: true, conversionAsked: true, conversionBuilt: true,
            decision: .taken(Self.iptPlan(curve: false, followsLevel1: false))))
        #expect(line.contains("no tone map"))
    }

    @Test func theAppleChoiceLogsTheNativePath() throws {
        let line = try #require(AetherEngine.dolbyVisionProfile5VerdictLine(
            isHEVCProfile5: true, conversionAsked: false, conversionBuilt: true,
            decision: .notTaken(.profile5LeftToApple)))
        #expect(line.hasPrefix("[DV P5] native dvh1 path"))
        #expect(line.contains("Apple's decoder"))
    }

    @Test func aRefusedRouteLogsItsReason() throws {
        let line = try #require(AetherEngine.dolbyVisionProfile5VerdictLine(
            isHEVCProfile5: true, conversionAsked: true, conversionBuilt: true,
            decision: .notTaken(.dolbyVision)))
        #expect(line.hasPrefix("[DV P5] native dvh1 path"))
        #expect(line.contains(VideoProcessingRouteDecision.Reason.dolbyVision.text))
    }

    @Test func otherSourcesLogNothing() {
        #expect(AetherEngine.dolbyVisionProfile5VerdictLine(
            isHEVCProfile5: false, conversionAsked: true, conversionBuilt: true,
            decision: .notTaken(.dolbyVision)) == nil)
    }
}
