import Foundation
import Testing
@testable import AetherEngine

/// The measured scene peak (`ScenePeakFilter`): the first value is taken, a rising peak is followed fast and a
/// falling one slowly, and a jump in mean brightness restarts it. Pure CPU code.
@Suite("Scene peak filter")
struct ScenePeakFilterSmoothsTheMeasuredPeakTests {

    /// The PQ value of a mean brightness in nit.
    private static func pq(_ nits: Double) -> Double { BT2390ToneCurve.pq(nits: nits) }

    /// A filter that has seen one frame: peak 0.7 PQ, mean 50 nit.
    private static func steady() -> ScenePeakFilter {
        var f = ScenePeakFilter()
        f.update(framePeakPQ: 0.7, frameMeanPQ: pq(50))
        return f
    }

    private static func nits(plusDB db: Double, to base: Double = 50) -> Double { base * pow(10, db / 20) }

    @Test func theFirstMeasurementIsTakenAsItIs() {
        var f = ScenePeakFilter()
        #expect(f.peakPQ == nil && f.meanPQ == nil)
        #expect(f.update(framePeakPQ: 0.6, frameMeanPQ: 0.3) == 0.6)
        #expect(f.peakPQ == 0.6 && f.meanPQ == 0.3)
    }

    @Test func aRisingPeakIsFollowedWithinAFewFrames() {
        var f = Self.steady()
        var peak = 0.0
        for _ in 0 ..< 4 { peak = f.update(framePeakPQ: 0.8, frameMeanPQ: Self.pq(50)) }
        // One period of four frames closes about 68% of the gap.
        #expect(peak > 0.7 + 0.1 * 0.6 && peak < 0.8)
        for _ in 0 ..< 8 { peak = f.update(framePeakPQ: 0.8, frameMeanPQ: Self.pq(50)) }
        #expect(abs(peak - 0.8) < 0.01)
    }

    @Test func aFallingPeakIsFollowedSlowly() {
        var f = Self.steady()
        var peak = 0.0
        for _ in 0 ..< 4 { peak = f.update(framePeakPQ: 0.6, frameMeanPQ: Self.pq(50)) }
        #expect(peak > 0.67, "four frames after the drop: \(peak)")
        for _ in 0 ..< 16 { peak = f.update(framePeakPQ: 0.6, frameMeanPQ: Self.pq(50)) }
        #expect(peak > 0.62 && peak < 0.66, "twenty frames after the drop: \(peak)")
    }

    @Test func aMeanChangeOfThreeDecibelsOrMoreRestartsThePeak() {
        var f = Self.steady()
        let peak = f.update(framePeakPQ: 0.55, frameMeanPQ: Self.pq(Self.nits(plusDB: 4)))
        #expect(abs(peak - 0.55) < 1e-9)
        #expect(abs((f.meanPQ ?? 0) - Self.pq(Self.nits(plusDB: 4))) < 1e-9)
        // A drop by as much restarts it as well.
        var g = Self.steady()
        #expect(abs(g.update(framePeakPQ: 0.5, frameMeanPQ: Self.pq(Self.nits(plusDB: -4))) - 0.5) < 1e-9)
    }

    @Test func aMeanChangeOfOneDecibelOrLessIsSmoothed() {
        var f = Self.steady()
        let peak = f.update(framePeakPQ: 0.9, frameMeanPQ: Self.pq(Self.nits(plusDB: 0.5)))
        #expect(abs(peak - (0.7 + 0.2 / ScenePeakFilter.risePeriodFrames)) < 1e-3)
    }

    @Test func aChangeInTheBandBlendsSmoothingAndRestart() {
        var f = Self.steady()
        // 2 dB is halfway between 1 and 3: halfway between the smoothed 0.75 and the frame's 0.9.
        let peak = f.update(framePeakPQ: 0.9, frameMeanPQ: Self.pq(Self.nits(plusDB: 2)))
        #expect(abs(peak - 0.825) < 2e-3, "\(peak)")
    }

    @Test func resetForgetsTheScene() {
        var f = Self.steady()
        f.reset()
        #expect(f.peakPQ == nil && f.meanPQ == nil)
        #expect(f.update(framePeakPQ: 0.3, frameMeanPQ: 0.2) == 0.3)
    }

    @Test func blackAndBadValuesStaySane() throws {
        var f = ScenePeakFilter()
        #expect(f.update(framePeakPQ: 0, frameMeanPQ: 0) == 0)
        #expect(f.update(framePeakPQ: 0, frameMeanPQ: 0) == 0)
        // Black to a lit frame is a scene cut: the floor of the dB comparison keeps it finite.
        #expect(abs(f.update(framePeakPQ: 0.6, frameMeanPQ: 0.3) - 0.6) < 1e-9)
        #expect(f.update(framePeakPQ: .nan, frameMeanPQ: .infinity).isFinite)
        #expect(f.update(framePeakPQ: 7, frameMeanPQ: -1) <= 1)
        let peak = try #require(f.peakPQ)
        #expect(peak >= 0 && peak <= 1)
    }

    @Test func theMeanNeverExceedsThePeak() {
        var f = ScenePeakFilter()
        f.update(framePeakPQ: 0.2, frameMeanPQ: 0.9)
        #expect(f.meanPQ == 0.2)
    }
}
