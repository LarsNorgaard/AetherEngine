// The tone mapper taking Dolby Vision Profile 5 frames: needs the Profile 5 GPU input.
#if DualLayerDolbyVision && !targetEnvironment(simulator)
import CoreMedia
import CoreVideo
import Foundation
import Metal
import Testing
@testable import AetherEngine

private enum Profile5Gate {
    static var gpuAvailable: Bool {
        guard #available(macOS 26, iOS 26, tvOS 26, visionOS 26, *) else { return false }
        return MTLCreateSystemDefaultDevice() != nil
    }
}

/// A Profile 5 plan reconstructs each frame from its own RPU parameters, tone maps it when the plan has a
/// curve, and drops a frame that has no parameters. A plan that is not Profile 5 behaves as before.
@Suite("Picture processing converts Dolby Vision Profile 5", .serialized, .offCooperativePoolOneLane,
       .timeLimit(.minutes(20)), .enabled(if: Profile5Gate.gpuAvailable))
struct FrameToneMapperConvertsProfile5Tests {

    private static let master = HDR10StaticMetadata(maxCLL: 1000, maxFALL: 400, masteringPeakNits: 1000,
                                                    masteringMinNits: 0.005)
    private static let size = 64

    private struct Failure: Error {}

    /// A Profile 5 plan; `targetPeakNits` at or above the 1000 nit source gives no curve.
    private static func iptPlan(targetPeakNits: Double) -> VideoProcessingPlan {
        VideoProcessingPlan(width: size, height: size, source: master, sourcePeak: .mastering,
                            targetPeakNits: targetPeakNits,
                            curve: BT2390ToneCurve(sourcePeakNits: 1000, targetPeakNits: targetPeakNits),
                            ipt: true)
    }

    /// A flat 10-bit full-range P010 buffer with no PQ tag, as a Profile 5 decode gives.
    private static func iptFrame() throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                      kCVPixelBufferIOSurfacePropertiesKey: [String: Any]()]
        guard CVPixelBufferCreate(kCFAllocatorDefault, size, size, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                                  attrs as CFDictionary, &pb) == kCVReturnSuccess, let pb else { throw Failure() }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        for plane in 0..<2 {
            let base = CVPixelBufferGetBaseAddressOfPlane(pb, plane)!
            let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, plane)
            let rows = CVPixelBufferGetHeightOfPlane(pb, plane)
            let words = stride / 2
            for y in 0..<rows {
                let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt16.self)
                for x in 0..<words { row[x] = UInt16(512) << 6 }
            }
        }
        return pb
    }

    private static func tag(_ pb: CVPixelBuffer, _ key: CFString) -> String? {
        CVBufferCopyAttachment(pb, key, nil) as? String
    }

    @Test("a Profile 5 plan without a curve delivers a PQ BT.2020 frame and says it converts")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func issueP5PlanWithoutACurveDeliversPQ() throws {
        let params = try #require(DolbyVisionIPTFixture.params())
        let plan = Self.iptPlan(targetPeakNits: 1000)
        #expect(plan.curve == nil)
        let stage = FrameToneMapper(plan: plan, frameInterval: 1.0 / 24)
        let output = try #require(stage.process(try Self.iptFrame(), pts: .zero, carriesHDR10Plus: false,
                                                ipt: FrameIPTParams(params)))
        #expect(Self.tag(output, kCVImageBufferTransferFunctionKey)
                == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String)
        #expect(Self.tag(output, kCVImageBufferColorPrimariesKey) == kCVImageBufferColorPrimaries_ITU_R_2020 as String)
        let delivered = try #require(stage.delivered)
        #expect(delivered.convertsDolbyVisionProfile5)
        #expect(delivered.stages.isEmpty)
        #expect(stage.disabledReason == nil)
    }

    @Test("a Profile 5 plan with a curve tone maps and publishes both facts")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func issueP5PlanWithACurveToneMaps() throws {
        let params = try #require(DolbyVisionIPTFixture.params())
        let stage = FrameToneMapper(plan: Self.iptPlan(targetPeakNits: 600), frameInterval: 1.0 / 24)
        let output = try #require(stage.process(try Self.iptFrame(), pts: .zero, carriesHDR10Plus: false,
                                                ipt: FrameIPTParams(params)))
        #expect(Self.tag(output, kCVImageBufferTransferFunctionKey)
                == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String)
        let delivered = try #require(stage.delivered)
        #expect(delivered.convertsDolbyVisionProfile5)
        #expect(delivered.stages == [.toneMap])
        #expect(delivered.targetPeakNits == 600)
    }

    @Test("a Profile 5 frame without parameters is dropped and is no failure")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func issueP5FrameWithoutParametersIsDropped() throws {
        let stage = FrameToneMapper(plan: Self.iptPlan(targetPeakNits: 600), frameInterval: 1.0 / 24)
        for _ in 0..<(FrameToneMapper.maxConsecutiveFailures + 1) {
            switch stage.begin(try Self.iptFrame(), pts: .zero, carriesHDR10Plus: false, ipt: nil) {
            case .drop: break
            default: Issue.record("a frame without parameters must deliver nothing")
            }
        }
        #expect(stage.stats.failures == 0)
        #expect(stage.disabledReason == nil)
    }

    @Test("a Profile 5 frame the stage cannot take is dropped, never passed through, and is no GPU failure")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func issueP5FrameTheStageCannotTakeIsDropped() throws {
        let params = try #require(DolbyVisionIPTFixture.params())
        let stage = FrameToneMapper(plan: Self.iptPlan(targetPeakNits: 600), frameInterval: 1.0 / 24)
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                      kCVPixelBufferIOSurfacePropertiesKey: [String: Any]()]
        #expect(CVPixelBufferCreate(kCFAllocatorDefault, Self.size, Self.size,
                                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, attrs as CFDictionary,
                                    &pb) == kCVReturnSuccess)
        let eightBit = try #require(pb)
        switch stage.begin(eightBit, pts: .zero, carriesHDR10Plus: false, ipt: FrameIPTParams(params)) {
        case .drop: break
        default: Issue.record("a frame the stage cannot take must deliver nothing")
        }
        #expect(stage.stats.failures == 0, "a frame the stage cannot take is no GPU failure")
    }

    @Test("HDR10+ does not switch off a Profile 5 plan")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func issueP5PlanIgnoresHDR10Plus() throws {
        let params = try #require(DolbyVisionIPTFixture.params())
        let stage = FrameToneMapper(plan: Self.iptPlan(targetPeakNits: 600), frameInterval: 1.0 / 24)
        #expect(stage.process(try Self.iptFrame(), pts: .zero, carriesHDR10Plus: true,
                              ipt: FrameIPTParams(params)) != nil)
        #expect(stage.disabledReason == nil)
    }

    @Test("a plan that is not Profile 5 ignores the parameters and does not convert")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func issueP5ParametersAreIgnoredByAnHDR10Plan() throws {
        let plan = try #require(VideoProcessingRouteDecision.decide(
            options: VideoProcessingOptions(targetPeakNits: 600), osSupportsStage: true, isPQ: true,
            isDolbyVision: false, carriesHDR10Plus: false, displayTakesHDR10: true, declared: Self.master,
            width: Self.size, height: Self.size, isFourTwoZero: true, wirelessAirPlayRoute: false,
            demuxedAudioLive: false).plan)
        #expect(!plan.ipt)
        let stage = FrameToneMapper(plan: plan, frameInterval: 1.0 / 24)
        let frame = try Self.iptFrame()
        CVBufferSetAttachment(frame, kCVImageBufferTransferFunctionKey,
                              kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, .shouldPropagate)
        #expect(stage.process(frame, pts: .zero, carriesHDR10Plus: false, ipt: nil) != nil)
        #expect(stage.delivered?.convertsDolbyVisionProfile5 == false)
        #expect(stage.delivered?.stages == [.toneMap])
    }
}
#endif
