import Testing
@testable import AetherEngine

/// The CPU reference of libplacebo's debanding. The expected numbers were computed independently (Python,
/// 32-bit wrap-around integers, from `sh_prng` and `pl_shader_deband` as published in libplacebo master
/// bd819969), so they pin the generator and the arithmetic the Metal kernels are ported from.
@Suite("Deband reference")
struct DebandReferenceTests {

    @Test func defaultsAreLibplacebosAtUnitScale() {
        #expect(DebandReference.iterations == 1)
        #expect(DebandReference.radius == 16)
        #expect(DebandReference.threshold == Float(3.0 / 1000))
        #expect(DebandReference.grain == Float(4.0 / 1000))
        #expect(DebandReference.neutralVideoRangeLuma == Float(16.0 / 255))
        #expect(DebandReference.neutralChroma == Float(128.0 / 255))
        #expect(DebandReference.neutralFullRangeLuma == 0)
    }

    @Test func theGeneratorMatchesKnownAnswers() {
        var a = DebandReference.State(x: 5, y: 7, frame: 3)
        let a1 = DebandReference.next(&a)
        #expect([a1.x, a1.y, a1.z] == [4001527, 7661261, 3561446])
        let a2 = DebandReference.next(&a)
        #expect([a2.x, a2.y, a2.z] == [14281321, 15488498, 9205659])

        var b = DebandReference.State(x: 0, y: 0, frame: 0)
        let b1 = DebandReference.next(&b)
        #expect([b1.x, b1.y, b1.z] == [10203095, 11069578, 4134216])

        var c = DebandReference.State(x: 1919, y: 1079, frame: 255)
        let c1 = DebandReference.next(&c)
        #expect([c1.x, c1.y, c1.z] == [6645156, 14627506, 16478230])
    }

    @Test func theGeneratorStaysBelowOne() {
        #expect(DebandReference.unit(16_777_215) < 1)
        #expect(DebandReference.unit(0) == 0)
    }

    @Test func theFrameIndexChangesTheGrain() {
        var a = DebandReference.State(x: 10, y: 10, frame: 1)
        var b = DebandReference.State(x: 10, y: 10, frame: 2)
        #expect(DebandReference.next(&a).x != DebandReference.next(&b).x)
    }

    private func plane(fill: Float, at index: Int, with value: Float, side: Int = 64) -> [Float] {
        var p = [Float](repeating: fill, count: side * side)
        p[index] = value
        return p
    }

    /// A sample a hair off its flat surroundings (below the threshold) is pulled onto them: the four
    /// neighbours at this pixel's random offset (4.0 and 8.1 samples away) are all 0.2.
    @Test func aSampleWithinTheThresholdTakesTheAverage() {
        let p = plane(fill: 0.2, at: 32 * 64 + 32, with: 0.202)
        let out = DebandReference.pixel(plane: p, width: 64, height: 64, x: 32, y: 32, frame: 1, neutral: 0.0627)
        #expect(abs(out - 0.19977750) < 1e-5)
    }

    @Test func aSampleBeyondTheThresholdKeepsItsValue() {
        let p = plane(fill: 0.2, at: 32 * 64 + 32, with: 0.8)
        let out = DebandReference.pixel(plane: p, width: 64, height: 64, x: 32, y: 32, frame: 1, neutral: 0.0627)
        #expect(abs(out - 0.79977750) < 1e-5)
    }

    @Test func grainIsBoundedAndSkipsTheNeutralValue() {
        let flat = [Float](repeating: 0.5, count: 64 * 64)
        for frame in UInt32(1)...8 {
            let out = DebandReference.pixel(plane: flat, width: 64, height: 64, x: 20, y: 30, frame: frame,
                                            neutral: 0.0627)
            #expect(abs(out - 0.5) <= DebandReference.grain / 2 + 1e-6)
        }
        let atNeutral = [Float](repeating: 0.25, count: 64 * 64)
        #expect(DebandReference.pixel(plane: atNeutral, width: 64, height: 64, x: 20, y: 30, frame: 4,
                                      neutral: 0.25) == 0.25)
    }

    @Test func theEdgesAreClampedNotWrapped() {
        // A corner sample reads outside the plane; every read is clamped to a real sample of the flat plane.
        let flat = [Float](repeating: 0.4, count: 16 * 16)
        let out = DebandReference.pixel(plane: flat, width: 16, height: 16, x: 0, y: 0, frame: 1, neutral: 0.0627)
        #expect(abs(out - 0.4) <= DebandReference.grain / 2 + 1e-6)
    }
}
