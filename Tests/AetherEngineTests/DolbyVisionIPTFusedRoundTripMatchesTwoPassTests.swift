// The one-kernel Profile 5 chain (input, optional tone map, output) against the two-pass chain.
#if DualLayerDolbyVision && !targetEnvironment(simulator)
import CoreVideo
import Foundation
import Metal
import Testing
@testable import AetherEngine

private enum FusedGate {
    static var gpuAvailable: Bool {
        guard #available(macOS 26, iOS 26, tvOS 26, visionOS 26, *) else { return false }
        return MTLCreateSystemDefaultDevice() != nil
    }
}

/// A chain with `DolbyVisionIPTInput` and only pass-through stages or one tone map runs as one kernel
/// (`dovi_ipt_round_trip`). It must give the same codes as the chain that keeps the RGB texture between
/// the passes, because the fused kernel rounds each sample to half where that texture would. With a tone map
/// both map on the IPT intensity inside the input kernel; the two-pass chain skips the stage's own
/// per-channel pass for an IPT input.
@Suite("Dolby Vision Profile 5 one-kernel chain", .serialized, .offCooperativePoolOneLane, .timeLimit(.minutes(10)),
       .enabled(if: FusedGate.gpuAvailable))
struct DolbyVisionIPTFusedRoundTripMatchesTwoPassTests {
    private static let size = 64

    private struct Failure: Error {}

    /// A P010 full-range buffer of `width` x `height` (even): luma sweeps 0...1023 by column with a row
    /// ripple, Ct and Cp vary over the chroma plane.
    private static func makeInput(width: Int, height: Int) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                      kCVPixelBufferIOSurfacePropertiesKey: [String: Any]()]
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                                  attrs as CFDictionary, &pb) == kCVReturnSuccess, let pb else { throw Failure() }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let luma = CVPixelBufferGetBaseAddressOfPlane(pb, 0)!
        let lumaStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        for y in 0..<height {
            let row = luma.advanced(by: y * lumaStride).assumingMemoryBound(to: UInt16.self)
            for x in 0..<width {
                let code = (x * 1023 / (width - 1) + (y % 7) * 5) % 1024
                row[x] = UInt16(code) << 6
            }
        }
        let chroma = CVPixelBufferGetBaseAddressOfPlane(pb, 1)!
        let chromaStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        for cy in 0..<(height / 2) {
            let row = chroma.advanced(by: cy * chromaStride).assumingMemoryBound(to: UInt16.self)
            for cx in 0..<(width / 2) {
                let ct = 384 + (cy * 256 / (height / 2 - 1) + cx * 3) % 257
                row[cx * 2] = UInt16(ct) << 6
                row[cx * 2 + 1] = UInt16(1024 - ct) << 6
            }
        }
        return pb
    }

    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    private static func chain(stages: [any FrameChainStage], fuses: Bool, width: Int, height: Int)
        throws -> (FrameChain, DolbyVisionIPTInput) {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let ipt = try DolbyVisionIPTInput(device: device)
        let chain = try FrameChain(device: device, queue: queue, sourceWidth: width, sourceHeight: height,
                                   targetWidth: width, targetHeight: height, stages: stages,
                                   fusesRoundTrip: fuses, input: ipt)
        return (chain, ipt)
    }

    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    private static func toneMapStage() throws -> ToneMapStage {
        let master = HDR10StaticMetadata(maxCLL: 1000, maxFALL: 400, masteringPeakNits: 1000, masteringMinNits: 0.005)
        // A low target puts most of the ramp above the knee, so the map really changes the picture.
        let curve = try #require(BT2390ToneCurve(sourcePeakNits: 1000, targetPeakNits: 200))
        return ToneMapStage(curve: curve, source: master)
    }

    /// Every code of both planes, row by row.
    private static func codes(_ pb: CVPixelBuffer) -> (luma: [UInt16], chroma: [UInt16]) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        func plane(_ index: Int, samplesPerRow: Int) -> [UInt16] {
            let base = CVPixelBufferGetBaseAddressOfPlane(pb, index)!
            let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, index)
            var out = [UInt16]()
            for y in 0..<CVPixelBufferGetHeightOfPlane(pb, index) {
                let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt16.self)
                out.append(contentsOf: UnsafeBufferPointer(start: row, count: samplesPerRow))
            }
            return out
        }
        return (plane(0, samplesPerRow: CVPixelBufferGetWidthOfPlane(pb, 0)),
                plane(1, samplesPerRow: CVPixelBufferGetWidthOfPlane(pb, 1) * 2))
    }

    @Test("a chain with the input and a pass-through stage runs as one kernel")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func passThroughIsOneKernel() throws {
        let (chain, _) = try Self.chain(stages: [PassThroughStage()], fuses: true, width: Self.size, height: Self.size)
        #expect(chain.isRoundTripOnly)
        let (twoPass, _) = try Self.chain(stages: [PassThroughStage()], fuses: false, width: Self.size, height: Self.size)
        #expect(!twoPass.isRoundTripOnly)
    }

    @Test("a chain with the input and a single tone map runs as one kernel, two tone maps do not")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func singleToneMapIsOneKernel() throws {
        let (chain, _) = try Self.chain(stages: [try Self.toneMapStage()], fuses: true, width: Self.size, height: Self.size)
        #expect(chain.isRoundTripOnly)
        let (two, _) = try Self.chain(stages: [try Self.toneMapStage(), try Self.toneMapStage()], fuses: true,
                                      width: Self.size, height: Self.size)
        #expect(!two.isRoundTripOnly)
    }

    /// Origin (0, 0) and an inset picture, whose even origin moves the chroma site the block reads.
    @Test(arguments: [false, true], [0, 2])
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func fusedOutputEqualsTheTwoPassOutput(toneMap: Bool, origin: Int) throws {
        let params = try #require(DolbyVisionIPTFixture.params())
        let inset = origin * 2
        let input = try Self.makeInput(width: Self.size + inset, height: Self.size + inset)
        let region = FrameUpscaler.PictureRegion(x: origin, y: origin, width: Self.size, height: Self.size)
        func stages() throws -> [any FrameChainStage] { toneMap ? [try Self.toneMapStage()] : [PassThroughStage()] }

        let (fused, fusedInput) = try Self.chain(stages: try stages(), fuses: true, width: Self.size, height: Self.size)
        let (twoPass, twoPassInput) = try Self.chain(stages: try stages(), fuses: false, width: Self.size, height: Self.size)
        #expect(fused.isRoundTripOnly)
        #expect(!twoPass.isRoundTripOnly)
        fusedInput.setParams(params)
        twoPassInput.setParams(params)
        let a = Self.codes(try fused.process(input, picture: region).0)
        let b = Self.codes(try twoPass.process(input, picture: region).0)
        #expect(a.luma == b.luma, "luma codes differ (tone map \(toneMap), origin \(origin))")
        #expect(a.chroma == b.chroma, "chroma codes differ (tone map \(toneMap), origin \(origin))")
        #expect(Set(a.luma).count > 50, "the ramp must reach the output")

        if toneMap {
            let (plain, plainInput) = try Self.chain(stages: [PassThroughStage()], fuses: true,
                                                     width: Self.size, height: Self.size)
            plainInput.setParams(params)
            let c = Self.codes(try plain.process(input, picture: region).0)
            #expect(c.luma != a.luma, "the tone map must change the picture")
        }
    }
}
#endif
