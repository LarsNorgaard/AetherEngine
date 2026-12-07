#if DualLayerDolbyVision
import Testing
@testable import AetherEngine

struct DolbyVisionIPTParamsTests {
    func fixtureParams() -> DolbyVisionIPTParams? {
        DolbyVisionIPTFixture.rpu.withUnsafeBufferPointer {
            DolbyVisionIPTParams.parse(rpuNAL: $0.baseAddress!, length: $0.count)
        }
    }

    @Test("a real Profile 5 RPU parses into reconstruction parameters")
    func parsesRealRPU() throws {
        let p = try #require(fixtureParams())
        #expect(p.blBitDepth == 10)
        #expect(p.sourceMaxPQ > p.sourceMinPQ)
        #expect(p.sourcePeakNits >= 100 && p.sourcePeakNits <= 10000)
    }

    @Test("the RPU's colour matrices are the standard IPTPQc2 ones")
    func standardMatrices() throws {
        let p = try #require(fixtureParams())
        // DoviDmDigest's reference record: ycc_to_rgb 9574,0,13802,... over 8192; rgb_to_lms 7222,8771,390,... over 16384.
        #expect(abs(p.yccToRGB[0, 0] - 9574.0 / 8192) < 1e-6)
        #expect(abs(p.rgbToLMS[0, 0] - 7222.0 / 16384) < 1e-6)
    }

    @Test("neutral IPT stays neutral and black stays black")
    func neutralAndBlack() throws {
        let p = try #require(fixtureParams())
        let grey = p.reconstructPQ(SIMD3(0.5, 0.5, 0.5))
        #expect(abs(grey.x - grey.y) < 5e-3 && abs(grey.y - grey.z) < 5e-3)
        let black = p.reconstructPQ(SIMD3(0, 0.5, 0.5))
        #expect(max(black.x, black.y, black.z) < 0.02)
    }

    @Test("PQ OETF inverts the EOTF")
    func pqRoundTrip() {
        for x in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            #expect(abs(DolbyVisionIPTParams.pqOETF(DolbyVisionIPTParams.pqEOTF(x)) - x) < 1e-9)
        }
    }

    @Test("a truncated RPU is refused")
    func refusesTruncated() {
        let bytes = Array(DolbyVisionIPTFixture.rpu.prefix(40))
        let p = bytes.withUnsafeBufferPointer { DolbyVisionIPTParams.parse(rpuNAL: $0.baseAddress!, length: $0.count) }
        #expect(p == nil)
    }
}
#endif
