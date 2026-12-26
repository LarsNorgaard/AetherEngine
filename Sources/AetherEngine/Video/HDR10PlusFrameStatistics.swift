import CoreVideo
import Foundation

/// The light statistics HDR10+ (ST 2094-40) reports for one frame, measured from its pixels.
///
/// The RPU's Level 1 cannot supply them: it has no brightness distribution, and its average is a mean of
/// PQ values, not of light. A receiver over HDMI needs the distribution most, because the HDR10+ packet
/// carries it and leaves `MaxSCL` out.
///
/// Read on the CPU from an even grid of about 32,000 pixels, whatever the frame size, so a small
/// highlight can fall between samples. The frame's Level 1 peak covers that in the generator.
struct HDR10PlusFrameStatistics: Equatable, Sendable {

    /// The `percentage` of each distribution entry, as HDR10+ fixes them.
    static let percentages: [UInt8] = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    /// What each entry measures, in 1/10000 of the pixels. The one labelled 99 is the 99.98th percentile.
    private static let ranks = [100, 500, 1000, 2500, 5000, 7500, 9000, 9500, 9998]

    /// The brightest sample of R, G and B, in nit.
    var maxSCL: SIMD3<Double>
    /// The mean over the picture of each pixel's brightest channel, in nit of linear light.
    var averageMaxRGB: Double
    /// The nine percentiles of each pixel's brightest channel, in nit, in the order of `percentages`.
    var distribution: [Double]
    /// The 99.99th percentile of luminance, in nit (application version 1's `DistributionY99`).
    var luminance99: Double
    /// The share of pixels at or below 100 nit, 0 to 100 (version 1's `DistributionY100nit`).
    var percentAtOrBelow100Nits: Double

    /// How many samples one row and one column of the grid hold at most.
    private static let columns = 240, rows = 136
    /// Luma this far above black still counts as a black bar (10-bit codes, below 0.01 nit).
    private static let barTolerance = 8

    /// PQ code (10-bit, full scale) to nit.
    private static let nits: [Double] = (0..<1024).map { BT2390ToneCurve.nits(pq: Double($0) / 1023) }

    /// Measures the given part of a 10-bit 4:2:0 PQ BT.2020 frame. Black bars above and below the picture
    /// are left out, since they would pull the average and every percentile down. `findsBars` false measures
    /// the region as given, for a caller that knows where the picture is: a dark scene's own black rows then
    /// stay in. Nil for any other pixel format, or a region outside the buffer.
    static func measure(_ buffer: CVPixelBuffer, x: Int, y: Int, width: Int, height: Int,
                        findsBars: Bool = true) -> HDR10PlusFrameStatistics? {
        let fullRange: Bool
        switch CVPixelBufferGetPixelFormatType(buffer) {
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange: fullRange = false
        case kCVPixelFormatType_420YpCbCr10BiPlanarFullRange: fullRange = true
        default: return nil
        }
        guard x >= 0, y >= 0, width >= 2, height >= 2,
              x + width <= CVPixelBufferGetWidth(buffer), y + height <= CVPixelBufferGetHeight(buffer),
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let lumaBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let chromaBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else { return nil }
        let lumaStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let chromaStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)

        // Even steps keep every sample on a luma position that has its own chroma sample.
        let stepX = max(2, (width / columns + 1) / 2 * 2)
        let stepY = max(2, (height / rows + 1) / 2 * 2)
        let sampleX = Array(stride(from: x, to: x + width, by: stepX))
        let sampleY = Array(stride(from: y, to: y + height, by: stepY))
        // Every other row samples half a step to the side, so a thin upright highlight cannot fall between
        // the columns of every row. Zero where the grid is already dense.
        let shift = stepX / 4 * 2

        let lumaBlack = fullRange ? 0 : 64
        let lumaScale = fullRange ? 1023.0 : 876.0
        let chromaScale = fullRange ? 1023.0 : 896.0

        func lumaRow(_ row: Int) -> UnsafePointer<UInt16> {
            UnsafePointer(lumaBase.advanced(by: row * lumaStride).assumingMemoryBound(to: UInt16.self))
        }
        func isBar(_ row: Int) -> Bool {
            let line = lumaRow(row)
            return sampleX.allSatisfy { Int(line[$0] >> 6) <= lumaBlack + barTolerance }
        }
        // A frame that is black all over has no bars: it is measured as it is.
        let first = findsBars ? sampleY.firstIndex { !isBar($0) } ?? 0 : 0
        let last = findsBars ? sampleY.lastIndex { !isBar($0) } ?? sampleY.count - 1 : sampleY.count - 1

        var histogram = [Int](repeating: 0, count: 1024)
        var luminanceHistogram = [Int](repeating: 0, count: luminanceBins)
        var peak = SIMD3<Int>(repeating: 0)
        var sum = 0.0
        var dark = 0
        var count = 0
        nits.withUnsafeBufferPointer { nits in
            for index in first...last {
                let row = sampleY[index]
                let offset = index % 2 == 0 ? 0 : shift
                let luma = lumaRow(row)
                let chroma = chromaBase.advanced(by: row / 2 * chromaStride).assumingMemoryBound(to: UInt16.self)
                for start in sampleX {
                    let column = start + offset
                    guard column < x + width else { break }
                    let pair = column / 2 * 2
                    let yPrime = Double(Int(luma[column] >> 6) - lumaBlack) / lumaScale
                    let cb = Double(Int(chroma[pair] >> 6) - 512) / chromaScale
                    let cr = Double(Int(chroma[pair + 1] >> 6) - 512) / chromaScale
                    // BT.2020 non-constant luminance.
                    let r = pqCode(yPrime + 1.4746 * cr)
                    let g = pqCode(yPrime - 0.164553 * cb - 0.571353 * cr)
                    let b = pqCode(yPrime + 1.8814 * cb)
                    let brightest = max(r, g, b)
                    histogram[brightest] += 1
                    sum += nits[brightest]
                    peak.x = max(peak.x, r)
                    peak.y = max(peak.y, g)
                    peak.z = max(peak.z, b)
                    let luminance = 0.2627 * nits[r] + 0.6780 * nits[g] + 0.0593 * nits[b]
                    luminanceHistogram[luminanceBin(luminance)] += 1
                    // The table's own rounding must not push a pixel at 100 nit over the line.
                    if luminance <= 100.05 { dark += 1 }
                    count += 1
                }
            }
        }
        guard count > 0 else { return nil }
        return HDR10PlusFrameStatistics(
            maxSCL: SIMD3(nits[peak.x], nits[peak.y], nits[peak.z]),
            averageMaxRGB: sum / Double(count),
            distribution: ranks.map { nits[percentile(histogram, count: count, rank: $0)] },
            luminance99: luminanceNits(percentile(luminanceHistogram, count: count, rank: 9999)),
            percentAtOrBelow100Nits: 100 * Double(dark) / Double(count))
    }

    private static func pqCode(_ value: Double) -> Int {
        Int(min(max(value, 0), 1) * 1023 + 0.5)
    }

    /// The first bin at which `rank` / 10000 of the samples are counted.
    private static func percentile(_ histogram: [Int], count: Int, rank: Int) -> Int {
        let need = (count * rank + 9999) / 10_000
        var seen = 0
        for (bin, samples) in histogram.enumerated() {
            seen += samples
            if seen >= need { return bin }
        }
        return histogram.count - 1
    }

    // Luminance bins are even in the square root of light: about 1.5 nit wide at 1000 nit.
    private static let luminanceBins = 4096

    private static func luminanceBin(_ nits: Double) -> Int {
        min(luminanceBins - 1, Int((max(nits, 0) / 10_000).squareRoot() * Double(luminanceBins - 1) + 0.5))
    }

    private static func luminanceNits(_ bin: Int) -> Double {
        let root = Double(bin) / Double(luminanceBins - 1)
        return 10_000 * root * root
    }
}
