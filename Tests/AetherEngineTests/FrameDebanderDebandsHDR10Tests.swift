#if !targetEnvironment(simulator)
import Foundation
import Testing
import CoreMedia
import CoreVideo
import Metal
@testable import AetherEngine

private enum HDRDebandGate {
    static var gpuAvailable: Bool {
        guard #available(macOS 26, iOS 26, tvOS 26, visionOS 26, *) else { return false }
        return MTLCreateSystemDefaultDevice() != nil
    }
}

/// The HDR10 deband stage on a synthetic 10-bit PQ frame. GPU and OS 26 gated.
@Suite("Frame debander on HDR10", .serialized, .enabled(if: HDRDebandGate.gpuAvailable))
struct FrameDebanderDebandsHDR10Tests {

    private static let width = 256, height = 128

    private func plan(hdr: Bool = true) -> DebandPlan {
        DebandPlan(width: Self.width, height: Self.height, codec: .hevc, mode: .always, bitsPerPixel: nil,
                   pendingMeasurement: false, hdr: hdr)
    }

    /// A P010 frame whose luma ramps from code 300 to 340 down the picture (a code step every few rows),
    /// chroma flat at 512, tagged PQ unless `transfer` says otherwise.
    private func rampFrame(transfer: CFString? = kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, Self.width, Self.height, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
            [kCVPixelBufferMetalCompatibilityKey: true,
             kCVPixelBufferIOSurfacePropertiesKey: [String: Any]()] as CFDictionary, &buffer)
        let pb = try #require(status == kCVReturnSuccess ? buffer : nil)
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let luma = try #require(CVPixelBufferGetBaseAddressOfPlane(pb, 0))
        let lumaStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        for y in 0..<Self.height {
            let code = UInt16(300 + y * 40 / Self.height)
            let row = luma.advanced(by: y * lumaStride).assumingMemoryBound(to: UInt16.self)
            for x in 0..<Self.width { row[x] = code << 6 }
        }
        let chroma = try #require(CVPixelBufferGetBaseAddressOfPlane(pb, 1))
        let chromaStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        for y in 0..<(Self.height / 2) {
            let row = chroma.advanced(by: y * chromaStride).assumingMemoryBound(to: UInt16.self)
            for x in 0..<Self.width { row[x] = UInt16(512) << 6 }
        }
        CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, .shouldPropagate)
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
        if let transfer {
            CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, transfer, .shouldPropagate)
        }
        return pb
    }

    private func lumaCodes(_ pb: CVPixelBuffer) -> [Double] {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return [] }
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        var codes: [Double] = []
        for y in 0..<Self.height {
            let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt16.self)
            for x in 0..<Self.width { codes.append(Double(row[x] >> 6)) }
        }
        return codes
    }

    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    @Test func aPQRampComesOutInTheSameFormatWithItsTagsAndItsBrightness() throws {
        let stage = FrameDebander(plan: plan(), frameInterval: 1.0 / 24)
        let input = try rampFrame()
        let output = try #require(stage.process(input, pts: CMTime(value: 0, timescale: 24)))
        #expect(CVPixelBufferGetPixelFormatType(output) == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
        #expect(CVPixelBufferGetWidth(output) == Self.width && CVPixelBufferGetHeight(output) == Self.height)
        #expect(CVBufferCopyAttachment(output, kCVImageBufferTransferFunctionKey, nil) as? String
                == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String)
        #expect(CVBufferCopyAttachment(output, kCVImageBufferColorPrimariesKey, nil) as? String
                == kCVImageBufferColorPrimaries_ITU_R_2020 as String)
        let before = lumaCodes(input), after = lumaCodes(output)
        #expect(before.count == after.count && !after.isEmpty)
        // It debands, it does not shift brightness: every sample within a few 10-bit codes of the input,
        // and the mean unmoved.
        let worst = zip(before, after).map { abs($0 - $1) }.max() ?? 0
        #expect(worst <= 4, "largest change \(worst) codes")
        let meanShift = abs(after.reduce(0, +) / Double(after.count) - before.reduce(0, +) / Double(before.count))
        #expect(meanShift < 0.5, "mean shift \(meanShift) codes")
    }

    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    @Test func anHDRPlanPassesAFrameThatIsNotPQThrough() throws {
        let stage = FrameDebander(plan: plan(), frameInterval: 1.0 / 24)
        let hlg = try rampFrame(transfer: kCVImageBufferTransferFunction_ITU_R_2100_HLG)
        #expect(stage.process(hlg, pts: CMTime(value: 0, timescale: 24)) == nil)
        let untagged = try rampFrame(transfer: nil)
        #expect(stage.process(untagged, pts: CMTime(value: 1, timescale: 24)) == nil)
    }

    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    @Test func anSDRPlanStillRefusesTenBitPQFrames() throws {
        let stage = FrameDebander(plan: plan(hdr: false), frameInterval: 1.0 / 24)
        #expect(stage.process(try rampFrame(), pts: CMTime(value: 0, timescale: 24)) == nil)
    }
}
#endif
