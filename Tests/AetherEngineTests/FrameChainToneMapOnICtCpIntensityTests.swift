// The HDR10 (PQ BT.2020) tone map on ICtCp intensity: `FrameChainToneMapParams.mapRGB`, the CPU mirror of the
// shader's `frameChainToneMap`. Pure CPU: no GPU and no trait needed.
import Foundation
import Testing
@testable import AetherEngine

@Suite("HDR10 tone map on ICtCp intensity")
struct FrameChainToneMapOnICtCpIntensityTests {
    private static func params() throws -> FrameChainToneMapParams {
        FrameChainToneMapParams(try #require(BT2390ToneCurve(sourcePeakNits: 1000, targetPeakNits: 200)))
    }

    /// The chroma angle of a PQ RGB triple in ICtCp, in degrees.
    private static func chromaAngle(_ e: SIMD3<Float>) -> Float {
        let lin = SIMD3(FrameChainToneMapParams.pqEOTF(e.x), FrameChainToneMapParams.pqEOTF(e.y),
                        FrameChainToneMapParams.pqEOTF(e.z))
        let lms = ICtCpMatrices.rgbToLMS * lin
        let lp = SIMD3(FrameChainToneMapParams.pqOETF(lms.x), FrameChainToneMapParams.pqOETF(lms.y),
                       FrameChainToneMapParams.pqOETF(lms.z))
        let ictcp = ICtCpMatrices.lmsPQToICtCp * lp
        return atan2(ictcp.z, ictcp.y) * 180 / .pi
    }

    @Test("below the knee in every channel the triple comes back exactly as it went in")
    func belowTheKneeNothingChanges() throws {
        let t = try Self.params()
        let top = t.kneePQ.nextDown
        for r: Float in stride(from: 0, through: top, by: top / 8) {
            for g: Float in stride(from: 0, through: top, by: top / 8) {
                for b: Float in stride(from: 0, through: top, by: top / 8) {
                    let e = SIMD3<Float>(r, g, b)
                    #expect(t.mapRGB(e) == e)
                }
            }
        }
        // Params that leave every value as it is pass anything.
        let e = SIMD3<Float>(0.99, 0.2, 0.7)
        #expect(FrameChainToneMapParams.identity.mapRGB(e) == e)
    }

    @Test("a neutral grey above the knee maps as the per-channel curve maps it")
    func greyMatchesThePerChannelCurve() throws {
        let t = try Self.params()
        for step in 0...24 {
            let g = t.kneePQ + (1 - t.kneePQ) * Float(step) / 24
            let out = t.mapRGB(SIMD3(repeating: g))
            let expected = t.apply(g)
            #expect(abs(out.x - expected) < 2e-3, "\(g)")
            #expect(abs(out.y - expected) < 2e-3 && abs(out.z - expected) < 2e-3, "\(g)")
        }
    }

    @Test("a colour whose channels stay under the ceiling keeps its chroma angle")
    func hueHolds() throws {
        let t = try Self.params()
        // Above the knee in intensity, saturated enough to show a hue, with no channel reaching the ceiling
        // (a channel at the ceiling is limited, which is the one thing that moves the angle).
        for e in [SIMD3<Float>(0.6, 0.6, 0.5), SIMD3<Float>(0.5, 0.6, 0.58)] {
            let out = t.mapRGB(e)
            #expect(out != e, "\(e) is mapped")
            #expect(max(out.x, out.y, out.z) < t.ceiling, "\(e) stays under the ceiling")
            #expect(abs(Self.chromaAngle(out) - Self.chromaAngle(e)) < 0.5, "\(e)")
        }
    }

    @Test("a saturated colour never exceeds the ceiling and is no brighter than the curve's top")
    func ceilingHolds() throws {
        let t = try Self.params()
        for e in [SIMD3<Float>(0.95, 0.2, 0.1), SIMD3<Float>(0.1, 0.95, 0.2), SIMD3<Float>(0.15, 0.1, 0.98),
                  SIMD3<Float>(1, 1, 1), SIMD3<Float>(1, 0, 0), SIMD3<Float>(0.9, 0.55, 0.45)] {
            let out = t.mapRGB(e)
            #expect(max(out.x, out.y, out.z) <= t.ceiling, "\(e)")
            #expect(min(out.x, out.y, out.z) >= 0, "\(e)")
        }
    }

    @Test("the inverse matrices undo the forward ones to 1e-5")
    func matrixRoundTrip() {
        let pairs: [(ICtCpMatrices.Matrix3, ICtCpMatrices.Matrix3)] = [
            (ICtCpMatrices.lmsToRGB, ICtCpMatrices.rgbToLMS),
            (ICtCpMatrices.ictcpToLMSPQ, ICtCpMatrices.lmsPQToICtCp),
        ]
        let basis: [SIMD3<Float>] = [SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)]
        for (inverse, forward) in pairs {
            for (k, unit) in basis.enumerated() {
                let r = inverse * (forward * unit)
                for c in 0..<3 {
                    #expect(abs(r[c] - unit[c]) < 1e-5, "column \(k) component \(c)")
                }
            }
        }
    }
}
