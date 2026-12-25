import Foundation
import Testing
@testable import AetherEngine

/// The CM2.9 Level 2 creative trim CB1's LLDV→HDR10 output shapes a software tone map with
/// (`DoviL2TrimShape`): the signed curve holds black, the target peak and both end tangents, never folds
/// the range, and leaves a picture without trims bit-identical. The selection follows CB1's rule: anchors
/// bracketing the target blend by PQ distance, a target below them all takes the lowest one, and above
/// them all the highest one fades to neutral at the master's peak.
@Suite("Dolby Vision L2 trims shape the FEL-to-HDR10 tone map (CB1)")
struct DolbyVisionL2TrimShapesTheToneMapTests {

    private static let curve = BT2390ToneCurve(sourcePeakNits: 1000, targetPeakNits: 600)!

    /// Words like a real RPU's L2 block: modest moves around the 2048 neutral.
    private static let trim = DoviL2TrimShape(slopeTrim: 80.0 / 2048, offsetTrim: -100.0 / 2048,
                                              powerTrim: 40.0 / 2048)

    // MARK: - The shape

    @Test(arguments: [
        DoviL2TrimShape(slopeTrim: 1, offsetTrim: 1, powerTrim: -1),
        DoviL2TrimShape(slopeTrim: -1, offsetTrim: 0.75, powerTrim: 0.5),
        DoviL2TrimShape(slopeTrim: 0.25, offsetTrim: -0.9, powerTrim: -1),
        DolbyVisionL2TrimShapesTheToneMapTests.trim,
    ])
    func theShapeHoldsBlackAndTheTargetPeak(shape: DoviL2TrimShape) {
        #expect(shape.apply(0) == 0)
        #expect(shape.apply(1) == 1)
        // The end tangents stay 1: the bend term vanishes to second order at both ends.
        let h = 1e-6
        #expect(abs((shape.apply(h) - 0) / h - 1) < 1e-4)
        #expect(abs((shape.apply(1) - shape.apply(1 - h)) / h - 1) < 1e-4)
    }

    /// Over the whole word cube — far beyond anything a stream carries — the shape stays monotone, so no
    /// guard is needed before it runs on the GPU.
    @Test func theShapeNeverFoldsTheRange() {
        for si in stride(from: -1.0, through: 1.0, by: 0.5) {
            for oi in stride(from: -1.0, through: 1.0, by: 0.5) {
                for gi in stride(from: -1.0, through: 1.0, by: 0.5) {
                    let shape = DoviL2TrimShape(slopeTrim: si, offsetTrim: oi, powerTrim: gi)
                    var previous = 0.0
                    for k in 1...32 {
                        let x = Double(k) / 32
                        let now = shape.apply(x)
                        #expect(now >= previous, "\(shape) at \(x)")
                        previous = now
                    }
                    #expect(previous == 1)
                }
            }
        }
    }

    @Test func neutralWordsLeaveTheToneMapAlone() throws {
        let plain = FrameChainToneMapParams(Self.curve)
        let trimmed = FrameChainToneMapParams(Self.curve, trim: .neutral)
        #expect(plain == trimmed)
        for i in 0...1023 {
            let e = Float(i) / 1023
            #expect(trimmed.apply(e) == plain.apply(e))
            #expect(trimmed.apply(e) == Self.referenceRollOff(e, plain))
        }
    }

    /// The trim composes after the roll-off, on the target's range: black and the source peak (which the
    /// roll-off sends to the target peak) are pinned, the curve stays monotone, and the Float evaluation
    /// matches the same composition in Double.
    @Test func theTrimComposesWithTheRollOff() {
        let params = FrameChainToneMapParams(Self.curve, trim: Self.trim)
        let targetPQ = BT2390ToneCurve.pq(nits: 600)
        #expect(params.apply(0) == 0)
        #expect(abs(params.apply(Float(BT2390ToneCurve.pq(nits: 1000))) - Float(targetPQ)) < 1e-6)
        #expect(abs(params.apply(1) - Float(targetPQ)) < 1e-6, "above the source peak: the target")
        var previous: Float = 0
        var worst: Float = 0
        for i in 1...4096 {
            let e = Float(i) / 4096
            let now = params.apply(e)
            // The roll-off ends flat, where neighbouring Floats can round either way.
            #expect(now >= previous - 1e-6)
            previous = now
            // The Double reference: the roll-off as the shader evaluates it, then the composition
            // out = trimT * F(m / trimT), which is m + trimT * (F(x) - x) expanded.
            let rolled = Double(Self.referenceRollOff(e, params))
            let x = min(max(rolled / Double(params.trimT), 0), 1)
            let reference = Double(params.trimT) * Self.trim.apply(x)
            worst = max(worst, abs(now - Float(reference)))
        }
        #expect(worst < 1e-6, "max \(worst)")
    }

    /// The roll-off the way the shader evaluates it, in Float, before any trim.
    private static func referenceRollOff(_ e: Float, _ t: FrameChainToneMapParams) -> Float {
        let x = min(max(e * t.xScale - t.xOffset, 0), 1)
        let p = ((t.c3 * x + t.c2) * x + t.c1) * x + t.c0
        return e < t.kneePQ ? e : p
    }

    // MARK: - Anchor selection

    /// PQ codes of the anchor targets: 100, 600 and 1000 nit.
    private static func pqCode(_ nits: Double) -> UInt16 {
        UInt16((BT2390ToneCurve.pq(nits: nits) * 4095).rounded())
    }

    private static let lowAnchor = DoviL2TrimAnchor(targetMaxPQ: pqCode(100), slope: 2148, offset: 1948,
                                                    power: 2088)
    private static let highAnchor = DoviL2TrimAnchor(targetMaxPQ: pqCode(1000), slope: 2048, offset: 2108,
                                                     power: 2028)

    @Test func bracketedTargetsBlendByPQDistance() throws {
        let shape = try #require(DoviL2TrimShape.select(anchors: [Self.highAnchor, Self.lowAnchor],
                                                       targetPeakNits: 600, sourceMaxPQ: Self.pqCode(4000)))
        let targetPQ = BT2390ToneCurve.pq(nits: 600)
        let lowerPQ = Double(Self.lowAnchor.targetMaxPQ) / 4095
        let upperPQ = Double(Self.highAnchor.targetMaxPQ) / 4095
        let weight = (targetPQ - lowerPQ) / (upperPQ - lowerPQ)
        let a = Self.lowAnchor.shape, b = Self.highAnchor.shape
        #expect(abs(shape.slopeTrim - (a.slopeTrim + (b.slopeTrim - a.slopeTrim) * weight)) < 1e-12)
        #expect(abs(shape.offsetTrim - (a.offsetTrim + (b.offsetTrim - a.offsetTrim) * weight)) < 1e-12)
        #expect(abs(shape.powerTrim - (a.powerTrim + (b.powerTrim - a.powerTrim) * weight)) < 1e-12)
    }

    /// Above every anchor the trim fades towards the master's peak, where a display needs none: a 1000 nit
    /// anchor under a 4000 nit master is at about half strength for a 2000 nit target.
    @Test func aTargetAboveTheAnchorsFadesTheHighestOneToNeutral() throws {
        let anchors = [Self.lowAnchor, Self.highAnchor]
        let high = Self.highAnchor.shape
        let half = try #require(DoviL2TrimShape.select(anchors: anchors, targetPeakNits: 2000,
                                                       sourceMaxPQ: Self.pqCode(4000)))
        #expect(abs(half.offsetTrim / high.offsetTrim - 0.5) < 0.01)
        #expect(abs(half.powerTrim / high.powerTrim - 0.5) < 0.01)
        // At the master's peak and above it nothing is left, and the fade does not overshoot.
        for nits in [4001.0, 10_000] {
            let none = try #require(DoviL2TrimShape.select(anchors: anchors, targetPeakNits: nits,
                                                           sourceMaxPQ: Self.pqCode(4000)))
            #expect(abs(none.offsetTrim) < 1e-12)
            #expect(abs(none.powerTrim) < 1e-12)
        }
    }

    /// No room to fade in: the master is unknown (0), or no brighter than the highest anchor.
    @Test(arguments: [0, 2000, 3079] as [UInt16])
    func theHighestAnchorHoldsWithoutABrighterMaster(sourceMaxPQ: UInt16) throws {
        #expect(Self.highAnchor.targetMaxPQ == 3079)
        let above = try #require(DoviL2TrimShape.select(anchors: [Self.lowAnchor, Self.highAnchor],
                                                       targetPeakNits: 2000, sourceMaxPQ: sourceMaxPQ))
        #expect(above == Self.highAnchor.shape)
    }

    @Test func targetsBelowOrOnAnAnchorTakeThatOne() throws {
        let below = try #require(DoviL2TrimShape.select(anchors: [Self.lowAnchor, Self.highAnchor],
                                                       targetPeakNits: 40, sourceMaxPQ: Self.pqCode(4000)))
        #expect(below == Self.lowAnchor.shape)
        // A target on an anchor takes that anchor's shape, to within the rounding of its 12-bit PQ code.
        let exact = try #require(DoviL2TrimShape.select(anchors: [Self.lowAnchor, Self.highAnchor],
                                                        targetPeakNits: 1000, sourceMaxPQ: Self.pqCode(4000)))
        let high = Self.highAnchor.shape
        #expect(abs(exact.slopeTrim - high.slopeTrim) < 1e-4)
        #expect(abs(exact.offsetTrim - high.offsetTrim) < 1e-4)
        #expect(abs(exact.powerTrim - high.powerTrim) < 1e-4)
    }

    @Test func unusableAnchorsAndTargetsGiveNoShape() {
        let blank = DoviL2TrimAnchor(targetMaxPQ: 0, slope: 2148, offset: 1948, power: 2088)
        #expect(DoviL2TrimShape.select(anchors: [blank], targetPeakNits: 600, sourceMaxPQ: 3696) == nil)
        #expect(DoviL2TrimShape.select(anchors: [], targetPeakNits: 600, sourceMaxPQ: 3696) == nil)
        #expect(DoviL2TrimShape.select(anchors: [Self.lowAnchor], targetPeakNits: 0, sourceMaxPQ: 3696) == nil)
        #expect(DoviL2TrimShape.select(anchors: [Self.lowAnchor], targetPeakNits: .nan, sourceMaxPQ: 3696) == nil)
        // The unusable one is skipped, not blended in.
        let shape = DoviL2TrimShape.select(anchors: [blank, Self.lowAnchor], targetPeakNits: 40, sourceMaxPQ: 3696)
        #expect(shape == Self.lowAnchor.shape)
    }

    // MARK: - The frame attachment (DualLayerDolbyVision trait)

    #if DualLayerDolbyVision
    @Test func theAttachmentCarriesTheTrims() {
        let values = DualLayerFrameToneMapMetadata(l1MaxPQ: 3079, l1AvgPQ: 1500, sourceMaxPQ: 3500,
                                                   l2Trims: [Self.lowAnchor, Self.highAnchor],
                                                   composed: true)
        let read = DualLayerToneMapAttachment.decode(DualLayerToneMapAttachment.encode(values))
        #expect(read == values)
        // The payload sorts the anchors by target peak, so an unsorted frame's trims come back sorted.
        let unsorted = DualLayerFrameToneMapMetadata(l1MaxPQ: nil, l1AvgPQ: nil, sourceMaxPQ: 3500,
                                                     l2Trims: [Self.highAnchor, Self.lowAnchor],
                                                     composed: true)
        let readUnsorted = DualLayerToneMapAttachment.decode(DualLayerToneMapAttachment.encode(unsorted))
        #expect(readUnsorted?.l2Trims.map { $0.targetMaxPQ } == [Self.pqCode(100), Self.pqCode(1000)])
        // More anchors than the cap: the highest-target ones drop off.
        let many = (0..<10).map { DoviL2TrimAnchor(targetMaxPQ: UInt16(1000 + $0 * 100), slope: 2048,
                                                   offset: 2048, power: 2048) }
        let capped = DualLayerFrameToneMapMetadata(l1MaxPQ: nil, l1AvgPQ: nil, sourceMaxPQ: 3500,
                                                  l2Trims: many, composed: false)
        let readCapped = DualLayerToneMapAttachment.decode(DualLayerToneMapAttachment.encode(capped))
        #expect(readCapped?.l2Trims.count == DualLayerToneMapAttachment.maxTrims)
        #expect(readCapped?.l2Trims.map { $0.targetMaxPQ } == [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700])
        // A payload without the trim table (the old version) reads as absent, never as a guess.
        #expect(DualLayerToneMapAttachment.decode(Data([0x41, 0x45, 0x54, 0x4D, 0x01, 0x01, 0x0F, 0x37,
                                                        0x05, 0xDC, 0x0D, 0xAC])) == nil)
        // A truncated table does too.
        #expect(DualLayerToneMapAttachment.decode(Data([0x41, 0x45, 0x54, 0x4D, 0x02, 0x01, 0x0F, 0x37,
                                                        0x05, 0xDC, 0x0D, 0xAC, 0x02, 0x00])) == nil)
    }

    @Test func aFrameWithoutTrimsRoundTripsAsEmpty() {
        let values = DualLayerFrameToneMapMetadata(l1MaxPQ: 3079, l1AvgPQ: nil, sourceMaxPQ: 3500,
                                                   composed: false)
        let read = DualLayerToneMapAttachment.decode(DualLayerToneMapAttachment.encode(values))
        #expect(read == values)
        #expect(read?.l2Trims.isEmpty == true)
    }
    #endif
}
