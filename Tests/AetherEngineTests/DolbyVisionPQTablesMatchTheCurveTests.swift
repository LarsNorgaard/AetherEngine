// The PQ tables the Profile 5 kernel reads in place of the curves, through the CPU mirrors of its lookups.
#if DualLayerDolbyVision
import Foundation
import Testing
@testable import AetherEngine

@Suite("Dolby Vision Profile 5 PQ tables")
struct DolbyVisionPQTablesMatchTheCurveTests {
    private static let table = DolbyVisionPQTables.makeTable()
    /// A tenth of a 10-bit code, in PQ code units.
    private static let tolerance: Float = 0.1 / 1023

    @Test("the buffer holds both tables and the EOTF runs from 0 to 1")
    func layout() {
        let t = Self.table
        #expect(t.count == 4097 + 8193)
        #expect(t[0] == 0)
        #expect(t[DolbyVisionPQTables.eotfIntervals] == Float(DolbyVisionIPTParams.pqEOTF(1)))
    }

    @Test("the EOTF table inverts back to its code within a tenth of a code")
    func eotfRoundTrips() {
        for k in 0...20000 {
            let e = Float(k) / 20000
            let l = DolbyVisionPQTables.eotf(e, Self.table)
            let back = Float(DolbyVisionIPTParams.pqOETF(Double(l)))
            #expect(abs(back - e) < Self.tolerance, "code \(e)")
        }
    }

    @Test("the OETF table follows the curve within a tenth of a code from 1e-9 to 1")
    func oetfFollowsTheCurve() {
        for k in 0...20000 {
            let l = Float(pow(10.0, -9 + 9 * Double(k) / 20000))
            let got = DolbyVisionPQTables.oetf(l, Self.table)
            let want = Float(DolbyVisionIPTParams.pqOETF(Double(l)))
            #expect(abs(got - want) < Self.tolerance, "linear \(l)")
        }
    }

    @Test("the OETF stays near black below its range and reaches 1 at white")
    func oetfEnds() {
        // The curve itself is 1.4e-5 at 2^-40, which is the first entry.
        #expect(DolbyVisionPQTables.oetf(0, Self.table) < 1e-4)
        #expect(DolbyVisionPQTables.oetf(1e-35, Self.table) < 1e-4)
        #expect(abs(DolbyVisionPQTables.oetf(1, Self.table) - 1) < Self.tolerance)
    }

    @Test("the EOTF clamps its input to 0...1")
    func eotfClamps() {
        #expect(DolbyVisionPQTables.eotf(-0.5, Self.table) == Self.table[0])
        #expect(DolbyVisionPQTables.eotf(1.5, Self.table) == DolbyVisionPQTables.eotf(1, Self.table))
    }
}
#endif
