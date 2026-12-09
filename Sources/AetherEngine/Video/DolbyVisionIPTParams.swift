// Only with the DualLayerDolbyVision trait (off by default): the parameters come from libdovi and the
// reshaping blocks are the dual-layer composer's.
#if DualLayerDolbyVision
import Foundation
import simd
import Dovi

/// What a Dolby Vision Profile 5 picture needs to leave IPTPQc2 and become PQ-coded BT.2020 RGB: the RPU's
/// per-component reshaping, its two colour matrices and its mastering range.
///
/// Profile 5's base layer is IPT, not YCbCr, so a display that cannot do Dolby Vision has to undo it before
/// anything else. ``reconstructPQ(_:)`` is that undo on the CPU, and it is the reference the GPU kernel must
/// match: same reshaping as `dovi_eval_curve`, same matrices, same PQ pair.
struct DolbyVisionIPTParams: Sendable, Equatable {
    /// Per-component reshaping (`mapping`), as the dual-layer composer reads it. Its residual is off.
    var reshaping: DoviMetalParams
    /// `ycc_to_rgb_coef` over `1 << 13`; output row r = sum over c of `[r, c] * input[c]`.
    var yccToRGB: simd_double3x3
    /// `ycc_to_rgb_offset` over `1 << 28`, as a fraction of full range (the neutral value to remove).
    var yccToRGBOffset: SIMD3<Double>
    /// `rgb_to_lms_coef` over `1 << 14`, same row convention.
    var rgbToLMS: simd_double3x3
    /// `source_min_pq` / 4095.
    var sourceMinPQ: Double
    /// `source_max_pq` / 4095.
    var sourceMaxPQ: Double
    /// L6 `max_content_light_level` in nits; nil when the RPU has no L6 or it says 0.
    var maxCLL: Int?
    /// `bl_bit_depth` (10 for every real Profile 5).
    var blBitDepth: Int
    /// The shot's brightest PQ value, `dm_data.level1.max_pq` / 4095; nil when the RPU has no Level 1 block.
    /// It follows the scene, where `sourceMaxPQ` and `maxCLL` describe the whole title.
    var l1MaxPQ: Double?

    /// BT.2020 LMS to linear RGB (the constant of `DolbyVisionStillConverter.lms2rgb`, copied because that
    /// converter sits behind another trait).
    static let lmsToRGB = simd_double3x3(rows: [
        SIMD3(3.06441879, -2.16597676, 0.10155818),
        SIMD3(-0.65612108, 1.78554118, -0.12943749),
        SIMD3(0.01736321, -0.04725154, 1.03004253),
    ])

    /// The brightest the source gets: L6 MaxCLL when present and below the PQ peak, else the RPU's
    /// `source_max_pq` as nits.
    var sourcePeakNits: Double {
        let pqPeak = Self.pqEOTF(sourceMaxPQ) * 10000
        if let cll = maxCLL, Double(cll) < 10000 { return Double(cll) }
        return pqPeak
    }

    // MARK: Parsing

    /// Parses one unspec62 RPU NAL (`7C 01` header). nil when `DoviRpuGuard` refuses it, the profile is not 5,
    /// or the mapping, header or display-management data is missing.
    static func parse(rpuNAL: UnsafePointer<UInt8>, length: Int) -> DolbyVisionIPTParams? {
        guard let rpu = DoviRpuGuard.parse(rpuNAL, length) else { return nil }
        defer { dovi_rpu_free(rpu) }

        guard let header = dovi_rpu_get_header(rpu) else { return nil }
        let profile = Int(header.pointee.guessed_profile)
        let blBitDepth = Int(header.pointee.bl_bit_depth_minus8) + 8
        dovi_rpu_free_header(header)
        guard profile == 5 else { return nil }

        guard let reshaping = DoviFelComposer.parseRpuParameters(rpu: rpu, profile5: true) else { return nil }
        // parseRpuParameters swaps a curve it rejects for identity (numPivots 0) and only logs. For Profile 5
        // that would hand raw IPT to the renderer, so a missing curve refuses the whole RPU.
        guard reshaping.polyY.numPivots >= 2, reshaping.polyCb.numPivots >= 2, reshaping.polyCr.numPivots >= 2 else {
            return nil
        }

        guard let dmPtr = dovi_rpu_get_vdr_dm_data(rpu) else { return nil }
        defer { dovi_rpu_free_vdr_dm_data(dmPtr) }
        let d = dmPtr.pointee

        let ycc = simd_double3x3(rows: [
            SIMD3(Double(d.ycc_to_rgb_coef0), Double(d.ycc_to_rgb_coef1), Double(d.ycc_to_rgb_coef2)),
            SIMD3(Double(d.ycc_to_rgb_coef3), Double(d.ycc_to_rgb_coef4), Double(d.ycc_to_rgb_coef5)),
            SIMD3(Double(d.ycc_to_rgb_coef6), Double(d.ycc_to_rgb_coef7), Double(d.ycc_to_rgb_coef8)),
        ]) * (1.0 / Double(1 << 13))
        let offset = SIMD3(Double(d.ycc_to_rgb_offset0), Double(d.ycc_to_rgb_offset1), Double(d.ycc_to_rgb_offset2))
            / Double(1 << 28)
        let lms = simd_double3x3(rows: [
            SIMD3(Double(d.rgb_to_lms_coef0), Double(d.rgb_to_lms_coef1), Double(d.rgb_to_lms_coef2)),
            SIMD3(Double(d.rgb_to_lms_coef3), Double(d.rgb_to_lms_coef4), Double(d.rgb_to_lms_coef5)),
            SIMD3(Double(d.rgb_to_lms_coef6), Double(d.rgb_to_lms_coef7), Double(d.rgb_to_lms_coef8)),
        ]) * (1.0 / Double(1 << 14))

        var maxCLL: Int?
        if let l6 = d.dm_data.level6?.pointee {
            let cll = Int(l6.max_content_light_level)
            if cll > 0 { maxCLL = cll }
        }

        var l1MaxPQ: Double?
        if let l1 = d.dm_data.level1?.pointee { l1MaxPQ = Double(l1.max_pq) / 4095.0 }

        return DolbyVisionIPTParams(
            reshaping: reshaping,
            yccToRGB: ycc,
            yccToRGBOffset: offset,
            rgbToLMS: lms,
            sourceMinPQ: Double(d.source_min_pq) / 4095.0,
            sourceMaxPQ: Double(d.source_max_pq) / 4095.0,
            maxCLL: maxCLL,
            blBitDepth: blBitDepth,
            l1MaxPQ: l1MaxPQ)
    }

    // MARK: Reconstruction

    /// Base-layer codes (I, Ct, Cp, each 0...1 over the full code range) to PQ-coded BT.2020 RGB, 0...1.
    ///
    /// Reshape, remove the neutral offset, `ycc_to_rgb` (still PQ coded LMS), PQ EOTF, `lms_to_rgb * rgb_to_lms`
    /// in linear light (1.0 = 10000 nit), negatives clipped, PQ OETF. Without `toneMap` there is none: that is
    /// the caller's. With it, the GPU's mapping on intensity: the curve on I after the offset is removed, the
    /// chroma components scaled by the same ratio (`FrameChainToneMapParams.mapIntensity`), and each PQ
    /// channel limited to the curve's `ceiling` at the end.
    func reconstructPQ(_ code: SIMD3<Double>, toneMap: FrameChainToneMapParams? = nil) -> SIMD3<Double> {
        let m = reshape(code)
        var sig = m - yccToRGBOffset
        if let toneMap {
            let mapped = toneMap.mapIntensity(Float(sig.x))
            sig = SIMD3(Double(mapped.intensity), sig.y * Double(mapped.chromaScale), sig.z * Double(mapped.chromaScale))
        }
        let lmsPQ = yccToRGB * sig
        let lin = SIMD3(Self.pqEOTF(lmsPQ.x), Self.pqEOTF(lmsPQ.y), Self.pqEOTF(lmsPQ.z))
        let rgbLin = (Self.lmsToRGB * rgbToLMS) * lin
        let pq = SIMD3(Self.pqOETF(max(rgbLin.x, 0)), Self.pqOETF(max(rgbLin.y, 0)), Self.pqOETF(max(rgbLin.z, 0)))
        guard let toneMap else { return pq }
        let ceiling = Double(toneMap.ceiling)
        return SIMD3(min(pq.x, ceiling), min(pq.y, ceiling), min(pq.z, ceiling))
    }

    /// The reshaping of all three components, normalised as the composer kernels do: a code `c` is
    /// `c * bl_max` in integer code units, curves and MMR inputs are normalised by `bl_max + 1`, and the
    /// prediction is clamped to the VDR range (`vdr_max` over `(bl_max + 1) * vdr_scale`). The kernel
    /// rounds the prediction to an integer VDR code; this does not.
    func reshape(_ code: SIMD3<Double>) -> SIMD3<Double> {
        // Deliberate: normalise by blMax + 1 (1024) to match the GPU kernel; DolbyVisionStillConverter uses 1023.
        let p = reshaping
        let blMax = Double(p.blMax)
        let norm = blMax + 1
        let vals = SIMD3(code.x * blMax, code.y * blMax, code.z * blMax)
        let n = vals / norm
        let hi = Double(p.vdrMax) / (norm * Double(p.vdrScale))
        func eval(_ poly: DoviPolynomialParams, _ mmr: DoviMmrParams, _ v: Double) -> Double {
            Self.clamp(Self.evalCurve(poly, mmr, v, n, p, norm), 0, hi)
        }
        return SIMD3(eval(p.polyY, p.mmrY, vals.x), eval(p.polyCb, p.mmrCb, vals.y), eval(p.polyCr, p.mmrCr, vals.z))
    }

    private static func clamp(_ x: Double, _ lo: Double, _ hi: Double) -> Double { min(max(x, lo), hi) }

    /// `dovi_eval_curve`: one component's prediction in normalised units. `v` is this component's code in
    /// integer units, `n` all three normalised by `norm`.
    private static func evalCurve(_ curve: DoviPolynomialParams, _ mmr: DoviMmrParams, _ v: Double,
                                  _ n: SIMD3<Double>, _ p: DoviMetalParams, _ norm: Double) -> Double {
        guard curve.numPivots >= 2 else { return v / norm }
        let count = min(Int(curve.numPivots), DoviPolynomialParams.maxPivots)
        // Last pivot reached wins (a zero-width piece hands the sample to the later one).
        var piece = 0
        for i in 0...(count - 2) where v >= Double(curve.pivots[i]) { piece = i }
        if curve.method[piece] == DoviMapping.mmr.rawValue {
            let inv = ldexp(1.0, -Int(mmr.coefShift))
            let y = clampInput(p.polyY, n.x, norm)
            let u = clampInput(p.polyCb, n.y, norm)
            let w = clampInput(p.polyCr, n.z, norm)
            let base = [y, u, w, y * u, y * w, u * w, y * u * w]
            var t = base
            var s = Double(mmr.constant[piece]) * inv
            let order = min(Int(curve.order[piece]), 3)
            for o in 0..<order {
                for k in 0..<7 { s += Double(mmr.coef[piece][o * 7 + k]) * inv * t[k] }
                if o + 1 < order { for k in 0..<7 { t[k] *= base[k] } }
            }
            return s
        }
        let lo = Double(curve.pivots[0]), hiP = Double(curve.pivots[count - 1])
        let x = clamp(v, lo, hiP) / norm
        let inv = ldexp(1.0, -Int(curve.coefShift[piece]))
        var pred = Double(curve.coef[piece][0]) * inv
        if curve.order[piece] >= 1 { pred += Double(curve.coef[piece][1]) * inv * x }
        if curve.order[piece] >= 2 { pred += Double(curve.coef[piece][2]) * inv * x * x }
        return pred
    }

    /// `dovi_clamp_mmr_input`: an MMR input limited to its own component's pivot range.
    private static func clampInput(_ curve: DoviPolynomialParams, _ x: Double, _ norm: Double) -> Double {
        guard curve.numPivots >= 2 else { return x }
        let count = min(Int(curve.numPivots), DoviPolynomialParams.maxPivots)
        return clamp(x, Double(curve.pivots[0]) / norm, Double(curve.pivots[count - 1]) / norm)
    }

    // MARK: SMPTE ST 2084

    /// PQ code (0...1) to linear light, 1.0 = 10000 nit.
    static func pqEOTF(_ e: Double) -> Double {
        let m1 = 0.1593017578125, m2 = 78.84375
        let c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875
        let ep = pow(max(e, 0), 1.0 / m2)
        let num = max(ep - c1, 0)
        let den = max(c2 - c3 * ep, 1e-6)
        return pow(num / den, 1.0 / m1)
    }

    /// Linear light (1.0 = 10000 nit) to PQ code (0...1).
    static func pqOETF(_ l: Double) -> Double {
        let m1 = 0.1593017578125, m2 = 78.84375
        let c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875
        let lm = pow(max(l, 0), m1)
        return pow((c1 + c2 * lm) / (1 + c3 * lm), m2)
    }
}
#endif
