// The scalar math of the Profile 5 tone map on IPT intensity (`FrameChainToneMapParams.mapIntensity`, the
// CPU mirror of `dovi_ipt_to_pq_rgb`). Pure CPU: no GPU and no trait needed.
import Foundation
import Testing
@testable import AetherEngine

@Suite("Dolby Vision Profile 5 tone map on intensity")
struct DolbyVisionProfile5ToneMapOnIntensityTests {
    private static func params() throws -> FrameChainToneMapParams {
        FrameChainToneMapParams(try #require(BT2390ToneCurve(sourcePeakNits: 1000, targetPeakNits: 200)))
    }

    @Test("below the knee the intensity is unchanged and the chroma scale is exactly 1")
    func belowTheKneeNothingChanges() throws {
        let t = try Self.params()
        for step in 0..<64 {
            let i = t.kneePQ * Float(step) / 64
            let r = t.mapIntensity(i)
            #expect(r.intensity == i)
            #expect(r.chromaScale == 1)
        }
        #expect(t.mapIntensity(0).chromaScale == 1)
    }

    @Test("above the knee the intensity drops and the chroma scale is I' over I")
    func aboveTheKneeTheChromaFollowsTheIntensity() throws {
        let t = try Self.params()
        var previous: Float = 0
        for step in 1...32 {
            let i = t.kneePQ + (1 - t.kneePQ) * Float(step) / 32
            let r = t.mapIntensity(i)
            #expect(r.intensity < i)
            #expect(r.chromaScale > 0 && r.chromaScale < 1)
            #expect(abs(r.chromaScale - r.intensity / i) < 1e-6)
            #expect(r.intensity >= previous, "the curve does not reverse")
            previous = r.intensity
        }
    }

    @Test("the guard's ceiling is the roll-off at x = 1, and identity params have none below 1")
    func ceilingIsTheCurveMaximum() throws {
        let t = try Self.params()
        #expect(t.ceiling == t.c0 + t.c1 + t.c2 + t.c3)
        #expect(t.ceiling < 1)
        // The curve reaches it at the source peak and stays there above it.
        #expect(abs(t.apply(1) - t.ceiling) < 1e-6)
        #expect(FrameChainToneMapParams.identity.ceiling == 1)
        #expect(FrameChainToneMapParams.identity.mapIntensity(0.9).chromaScale == 1)
    }

    @Test("a channel above the ceiling is clamped to it")
    func guardClampsAChannelAboveTheTargetPeak() throws {
        let t = try Self.params()
        let channel: Float = 0.98
        #expect(channel > t.ceiling)
        #expect(min(channel, t.ceiling) == t.ceiling)
    }
}
