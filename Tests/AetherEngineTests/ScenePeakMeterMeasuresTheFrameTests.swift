#if !targetEnvironment(simulator)
import Foundation
import Testing
import CoreVideo
import Metal
@testable import AetherEngine

private enum MeterGate {
    static var gpuAvailable: Bool {
        guard #available(macOS 26, iOS 26, tvOS 26, visionOS 26, *) else { return false }
        return MTLCreateSystemDefaultDevice() != nil
    }
}

/// The GPU peak measurement (`ScenePeakMeter`) on a synthetic 10-bit video-range frame: black, with one block
/// at a known PQ code, so the maximum and the mean follow from the code and the block's area.
@Suite("Scene peak meter", .serialized, .offCooperativePoolOneLane, .timeLimit(.minutes(5)),
       .enabled(if: MeterGate.gpuAvailable))
struct ScenePeakMeterMeasuresTheFrameTests {

    struct Failure: Error {}

    /// A 10-bit video-range frame: luma 64 (black) everywhere except the block, neutral chroma.
    private static func frame(_ width: Int, _ height: Int, block: (x: Int, y: Int, size: Int), luma: Int) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                      kCVPixelBufferIOSurfacePropertiesKey: [String: Any]()]
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                                  attrs as CFDictionary, &pb) == kCVReturnSuccess, let pb else { throw Failure() }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let lumaBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0)!
        let lumaStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        for row in 0 ..< height {
            let line = lumaBase.advanced(by: row * lumaStride).assumingMemoryBound(to: UInt16.self)
            for x in 0 ..< width {
                let inside = x >= block.x && x < block.x + block.size && row >= block.y && row < block.y + block.size
                line[x] = UInt16(inside ? luma : 64) << 6
            }
        }
        let chromaBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1)!
        let chromaStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        for row in 0 ..< height / 2 {
            let line = chromaBase.advanced(by: row * chromaStride).assumingMemoryBound(to: UInt16.self)
            for i in 0 ..< width { line[i] = UInt16(512) << 6 }
        }
        return pb
    }

    /// The code the kernel should report for a neutral pixel of this luma code, video range.
    private static func expectedCode(luma: Int) -> Double { (Double(luma) - 64) / 876 * 1023 }

    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    private func meter(slots: Int = 2) throws -> ScenePeakMeter {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        return try ScenePeakMeter(device: device, queue: queue, slotCount: slots)
    }

    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func theMaximumAndTheMeanFollowTheBlock() throws {
        let input = try Self.frame(128, 128, block: (32, 32, 64), luma: 500)
        let picture = FrameUpscaler.PictureRegion(x: 0, y: 0, width: 128, height: 128)
        let result = try #require(try meter().measure(input, picture: picture).finish())
        let expected = Self.expectedCode(luma: 500)
        #expect(abs(result.measurement.peakPQ * 1023 - expected) <= 1, "peak code \(result.measurement.peakPQ * 1023)")
        // The block is a quarter of the picture's area, and black quads read 0.
        #expect(abs(result.measurement.meanPQ * 1023 - expected / 4) <= 1, "mean code \(result.measurement.meanPQ * 1023)")
    }

    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func aBlackFrameMeasuresZero() throws {
        let input = try Self.frame(64, 64, block: (0, 0, 0), luma: 64)
        let picture = FrameUpscaler.PictureRegion(x: 0, y: 0, width: 64, height: 64)
        let result = try #require(try meter().measure(input, picture: picture).finish())
        #expect(result.measurement.peakPQ == 0 && result.measurement.meanPQ == 0)
    }

    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func twoFramesInFlightKeepTheirOwnResults() throws {
        let picture = FrameUpscaler.PictureRegion(x: 0, y: 0, width: 128, height: 128)
        let dim = try Self.frame(128, 128, block: (0, 0, 128), luma: 300)
        let bright = try Self.frame(128, 128, block: (0, 0, 128), luma: 800)
        let m = try meter(slots: 2)
        let first = try m.measure(dim, picture: picture)
        let second = try m.measure(bright, picture: picture)
        let a = try #require(first.finish()), b = try #require(second.finish())
        #expect(abs(a.measurement.peakPQ * 1023 - Self.expectedCode(luma: 300)) <= 1)
        #expect(abs(b.measurement.peakPQ * 1023 - Self.expectedCode(luma: 800)) <= 1)
        // A full-frame block: the mean is the peak.
        #expect(abs(b.measurement.meanPQ - b.measurement.peakPQ) * 1023 <= 1)
    }

    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func aPictureRegionLeavesOutWhatIsOutsideIt() throws {
        // The bright block sits in the top 32 rows, which the region (a letterbox crop) does not include.
        let input = try Self.frame(128, 160, block: (0, 0, 32), luma: 900)
        let picture = FrameUpscaler.PictureRegion(x: 0, y: 32, width: 128, height: 128)
        let result = try #require(try meter().measure(input, picture: picture).finish())
        #expect(result.measurement.peakPQ == 0)
    }
}
#endif
