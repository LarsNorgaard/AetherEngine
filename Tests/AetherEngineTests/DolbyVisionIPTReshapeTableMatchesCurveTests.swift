// The per-frame reshaping table the Profile 5 kernel reads in place of evaluating a polynomial curve.
#if DualLayerDolbyVision && !targetEnvironment(simulator)
import Foundation
import Testing
@testable import AetherEngine

@Suite("Dolby Vision Profile 5 reshaping table")
struct DolbyVisionIPTReshapeTableMatchesCurveTests {
    @available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
    private static func table(_ curve: DoviPolynomialParams, blMax: UInt32) -> [Float]? {
        var out = [Float](repeating: -1, count: DolbyVisionIPTInput.lutCodes)
        let ok = out.withUnsafeMutableBufferPointer {
            DolbyVisionIPTInput.fillReshapeLut($0.baseAddress!, curve: curve, blMax: blMax)
        }
        return ok ? out : nil
    }

    @available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
    @Test("the table equals the CPU reference's curve for every code of the fixture's polynomial components")
    func tableMatchesReference() throws {
        let params = try #require(DolbyVisionIPTFixture.params())
        let r = params.reshaping
        let hi = Double(r.vdrMax) / (Double(r.blMax + 1) * Double(r.vdrScale))
        var checked = 0
        for (component, curve) in [r.polyY, r.polyCb, r.polyCr].enumerated() {
            guard let table = Self.table(curve, blMax: r.blMax) else { continue }
            checked += 1
            for code in 0..<DolbyVisionIPTInput.lutCodes {
                var c = SIMD3<Double>(repeating: 0.5)
                c[component] = Double(code) / Double(r.blMax)
                let expected = params.reshape(c)[component]
                let got = min(max(Double(table[code]), 0), hi)
                #expect(abs(got - expected) < 1e-5, "component \(component) code \(code): \(got) against \(expected)")
            }
        }
        #expect(checked >= 1)
    }

    @available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
    @Test("an MMR curve, an inverted pivot range and a code range past the table are not tabulated")
    func unusableCurvesAreRefused() {
        var mmr = DoviPolynomialParams()
        mmr.numPivots = 2
        mmr.pivots[1] = 1023
        mmr.method[0] = DoviMapping.mmr.rawValue
        #expect(Self.table(mmr, blMax: 1023) == nil)

        var inverted = DoviPolynomialParams()
        inverted.numPivots = 2
        inverted.pivots[0] = 900
        inverted.pivots[1] = 100
        #expect(Self.table(inverted, blMax: 1023) == nil)

        #expect(Self.table(DoviPolynomialParams(), blMax: 4095) == nil)
    }

    @available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
    @Test("a curve with no usable pivots is the identity, code over bl_max + 1")
    func identityCurve() throws {
        let table = try #require(Self.table(DoviPolynomialParams(), blMax: 1023))
        #expect(table[0] == 0)
        #expect(table[512] == 0.5)
        #expect(table[1023] == 1023.0 / 1024.0)
    }
}
#endif
