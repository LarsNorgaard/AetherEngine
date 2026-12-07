#if DualLayerDolbyVision
import Testing
@testable import AetherEngine

struct DolbyVisionIPTParamsTests {
    func fixtureParams() -> DolbyVisionIPTParams? {
        DolbyVisionIPTFixture.params()
    }

    @Test("a real Profile 5 RPU parses into reconstruction parameters")
    func parsesRealRPU() throws {
        let p = try #require(fixtureParams())
        #expect(p.blBitDepth == 10)
        #expect(p.sourceMaxPQ > p.sourceMinPQ)
        #expect(p.sourcePeakNits >= 100 && p.sourcePeakNits <= 10000)
    }

    @Test("the RPU's colour matrices are the IPTPQc2 ones, read and scaled")
    func standardMatrices() throws {
        let p = try #require(fixtureParams())
        // Profile 5 carries IPT to LMS as its ycc_to_rgb (8192 over 8192 first) and its own
        // rgb_to_lms. The 9574/8192 and 7222/16384 values are Profile 8's BT.2020 ones.
        #expect(abs(p.yccToRGB[0, 0] - 1) < 1e-6)
        // rgb_to_lms carries the RPU's crosstalk (697 over 16384 off 1.0 on the diagonal of this sample), so it is
        // checked as read and scaled, not against a fixed value.
        let lms00 = p.rgbToLMS[0, 0] * 16384
        #expect(abs(lms00 - lms00.rounded()) < 1e-9)
        #expect(p.rgbToLMS[0, 0] > 0.5 && p.rgbToLMS[0, 0] < 1.5)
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
            // PQ's own floor: the OETF of 0 is c1^m2, about 7.3e-7.
            #expect(abs(DolbyVisionIPTParams.pqOETF(DolbyVisionIPTParams.pqEOTF(x)) - x) < 1e-6)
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
