import Foundation

/// One CM2.9 Level 2 creative trim block from a Dolby Vision RPU, as libdovi hands it over: the target
/// display's peak and the three primary words that shape a display-mapping curve for that target.
///
/// The words are the RPU's 12-bit values with 2048 as the neutral centre, so a word of 2048 says "no
/// change" and the full range 0...4095 spans −1 to just under +1 once centred and normalized. Everything
/// here is data: which block applies is the receiver's decision (`DoviL2TrimShape.select`).
struct DoviL2TrimAnchor: Equatable, Sendable {
    /// The trim target display's peak luminance, a 12-bit PQ code (`target_max_pq`).
    let targetMaxPQ: UInt16
    /// `trim_slope`, `trim_offset` and `trim_power`: the three words CB1's LLDV tone curve is shaped
    /// from (CB1/docs/ALGORITHMS.md, "Dolby Vision to LLDV Reference – HDR10 Output").
    let slope: UInt16
    let offset: UInt16
    let power: UInt16

    /// The anchor's shape, centred and normalized: (word − 2048) / 2048.
    var shape: DoviL2TrimShape {
        DoviL2TrimShape(slopeTrim: (Double(slope) - 2048) / 2048,
                        offsetTrim: (Double(offset) - 2048) / 2048,
                        powerTrim: (Double(power) - 2048) / 2048)
    }
}

/// The signed trim curve CB1's LLDV→HDR10 output shapes from the three primary CM2.9 Level 2 words,
/// reimplemented from the published equation (CB1/docs/ALGORITHMS.md; GPL-2.0 there — the equation, not
/// the code):
///
///     F(x) = x + x²(1−x)² · (o·(1−x) + s·x − 4g·x·(1−x))
///
/// with `s`, `o`, `g` the centred, normalized `trim_slope`, `trim_offset` and `trim_power` words.
/// The bend term x²(1−x)² vanishes to second order at both ends, so F(0) = 0, F(1) = 1 and both end
/// tangents stay exactly 1: black and the target peak hold, and the curve composes with BT.2390's
/// roll-off without moving its endpoints. The shape is applied on the target's PQ range, after the
/// tone map (see `FrameChainToneMapParams`), so a creative trim bends the midtones and highlights a
/// display mapper would bend, and neutral words leave the picture bit-identical.
///
/// Monotonicity: the bend is bounded (x²(1−x)² ≤ 1/16), and an exhaustive sampling of the whole word
/// cube s, o, g ∈ [−1, 1] keeps F′ ≥ 0.6, so the shape never folds the range — no guard is needed and
/// none is applied (the test pins the sampling).
struct DoviL2TrimShape: Equatable, Sendable {
    var slopeTrim: Double
    var offsetTrim: Double
    var powerTrim: Double

    /// All three words neutral: `apply` is the identity.
    static let neutral = DoviL2TrimShape(slopeTrim: 0, offsetTrim: 0, powerTrim: 0)

    var isNeutral: Bool { self == .neutral }

    /// F at one point of the target's normalized PQ range (0...1).
    func apply(_ x: Double) -> Double {
        let x = min(max(x, 0), 1)
        let y = 1 - x
        return x + x * x * y * y * (offsetTrim * y + slopeTrim * x - 4 * powerTrim * x * y)
    }

    /// The shape for a target display of `targetPeakNits`, out of the anchors an RPU carries
    /// (`DoviL2TrimAnchor`). CB1's rule: two anchors that bracket the target blend by PQ distance,
    /// a target outside the anchors takes the nearest one — never an extrapolation. Anchors whose
    /// target peak is 0 name no display and are skipped; with none left there is no shape (nil), and
    /// the caller keeps its base mapping.
    ///
    /// Pure: the same anchors and target always give the same shape, so it is testable without a GPU.
    static func select(anchors: [DoviL2TrimAnchor], targetPeakNits: Double) -> DoviL2TrimShape? {
        guard targetPeakNits.isFinite, targetPeakNits > 0 else { return nil }
        let usable = anchors.filter { $0.targetMaxPQ > 0 }
        guard !usable.isEmpty else { return nil }
        let targetPQ = BT2390ToneCurve.pq(nits: targetPeakNits)
        // Sorted by PQ, duplicates collapsed to the first of each peak. A target at or below the
        // lowest anchor takes that anchor: there is nothing below it to blend with.
        let sorted = usable.sorted { $0.targetMaxPQ < $1.targetMaxPQ }
        if Double(sorted[0].targetMaxPQ) / 4095 >= targetPQ { return sorted[0].shape }
        var lower = sorted[0]
        for anchor in sorted.dropFirst() where anchor.targetMaxPQ != lower.targetMaxPQ {
            if Double(anchor.targetMaxPQ) / 4095 >= targetPQ {
                // Bracketed: blend the two anchors by PQ distance. `lower` is below the target and
                // this anchor at or above it, so the weight is 0...1 by construction.
                let lowerPQ = Double(lower.targetMaxPQ) / 4095
                let upperPQ = Double(anchor.targetMaxPQ) / 4095
                let weight = (targetPQ - lowerPQ) / (upperPQ - lowerPQ)
                let a = lower.shape, b = anchor.shape
                return DoviL2TrimShape(slopeTrim: a.slopeTrim + (b.slopeTrim - a.slopeTrim) * weight,
                                      offsetTrim: a.offsetTrim + (b.offsetTrim - a.offsetTrim) * weight,
                                      powerTrim: a.powerTrim + (b.powerTrim - a.powerTrim) * weight)
            }
            lower = anchor
        }
        // Above every anchor: the highest one, no extrapolation.
        return lower.shape
    }
}
