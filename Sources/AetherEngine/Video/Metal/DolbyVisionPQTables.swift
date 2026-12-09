// Only with the DualLayerDolbyVision trait (off by default). Pure arithmetic, so no Metal and no simulator guard.
#if DualLayerDolbyVision
import Foundation

/// The two 1D tables the Profile 5 kernel reads in place of the PQ curves, and CPU mirrors of its lookups.
///
/// One buffer holds both: the EOTF table (`eotfIntervals + 1` floats) and then the OETF table
/// (`oetfIntervals + 1` floats). The tables are constant, so `DolbyVisionIPTInput` builds the buffer once.
/// The kernel interpolates linearly between two entries (`dovi_ipt_pq_eotf_lut`, `dovi_ipt_pq_oetf_lut` in
/// `DolbyVisionIPTShaderSource`); `eotf` and `oetf` here do the same float steps, so the tests check what the
/// GPU computes.
enum DolbyVisionPQTables {
    /// EOTF: code 0...1 in this many equal steps, entry i is the linear light of code i / eotfIntervals.
    static let eotfIntervals = 4096
    /// OETF: linear light in this many equal steps of log2, from `oetfLog2Min` to `oetfLog2Max`
    /// (1.0 = 10000 nit; 2^0.25 leaves room above white for the matrix's overshoot).
    static let oetfLog2Min: Float = -40
    static let oetfLog2Max: Float = 0.25
    static let oetfIntervals = 8192

    /// Floats in the buffer: both tables, EOTF first.
    static var count: Int { eotfIntervals + 1 + oetfIntervals + 1 }

    static func makeTable() -> [Float] {
        var table = [Float]()
        table.reserveCapacity(count)
        for i in 0...eotfIntervals {
            table.append(Float(DolbyVisionIPTParams.pqEOTF(Double(i) / Double(eotfIntervals))))
        }
        let lo = Double(oetfLog2Min), hi = Double(oetfLog2Max)
        for i in 0...oetfIntervals {
            let log2L = lo + (hi - lo) * Double(i) / Double(oetfIntervals)
            table.append(Float(DolbyVisionIPTParams.pqOETF(exp2(log2L))))
        }
        return table
    }

    /// The kernel's `dovi_ipt_pq_eotf_lut`: PQ code to linear light.
    static func eotf(_ e: Float, _ table: [Float]) -> Float {
        let x = min(max(e, 0), 1) * Float(eotfIntervals)
        let i = min(Int(x), eotfIntervals - 1)
        let a = table[i], b = table[i + 1]
        return a + (b - a) * (x - Float(i))
    }

    /// The kernel's `dovi_ipt_pq_oetf_lut`: linear light to PQ code. Below 2^oetfLog2Min it is the first entry.
    static func oetf(_ l: Float, _ table: [Float]) -> Float {
        let base = eotfIntervals + 1
        let scale = Float(oetfIntervals) / (oetfLog2Max - oetfLog2Min)
        let x = min(max((log2(max(l, 1e-30)) - oetfLog2Min) * scale, 0), Float(oetfIntervals))
        let i = min(Int(x), oetfIntervals - 1)
        let a = table[base + i], b = table[base + i + 1]
        return a + (b - a) * (x - Float(i))
    }
}
#endif
