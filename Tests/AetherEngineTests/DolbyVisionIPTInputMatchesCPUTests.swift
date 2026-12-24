// The GPU twin of DolbyVisionIPTParams.reconstructPQ, run through a FrameChain with the IPT input.
#if DualLayerDolbyVision && !targetEnvironment(simulator)
import CoreVideo
import Foundation
import Metal
import Testing
@testable import AetherEngine

private enum IPTGate {
    static var gpuAvailable: Bool {
        guard #available(macOS 26, iOS 26, tvOS 26, visionOS 26, *) else { return false }
        return MTLCreateSystemDefaultDevice() != nil
    }
}

/// A Profile 5 picture (IPT in a full-range P010 buffer) through `FrameChain(input: DolbyVisionIPTInput)` and
/// only `PassThroughStage` (one fused kernel) must give the PQ RGB the CPU reference computes for the same codes, read back
/// through the chain's own BT.2020 matrix.
@Suite("Dolby Vision Profile 5 GPU input", .serialized, .offCooperativePoolOneLane, .timeLimit(.minutes(20)),
       .enabled(if: IPTGate.gpuAvailable))
struct DolbyVisionIPTInputMatchesCPUTests {
    private static let size = 64
    private static let kr = 0.2627, kb = 0.0593

    private struct Failure: Error {}

    /// I sweeps 0...1023 by column; Ct runs 384...640 by chroma row and Cp the other way.
    private static func codes(x: Int, chromaRow: Int) -> (i: Int, ct: Int, cp: Int) {
        let i = Int((Double(x) * 1023.0 / Double(size - 1)).rounded())
        let ct = 384 + Int((Double(chromaRow) * 256.0 / Double(size / 2 - 1)).rounded())
        return (i, ct, 1024 - ct)
    }

    private static func makeInput() throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                      kCVPixelBufferIOSurfacePropertiesKey: [String: Any]()]
        guard CVPixelBufferCreate(kCFAllocatorDefault, size, size, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                                  attrs as CFDictionary, &pb) == kCVReturnSuccess, let pb else { throw Failure() }
        // A tag the chain must not trust.
        CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let luma = CVPixelBufferGetBaseAddressOfPlane(pb, 0)!
        let lumaStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        for y in 0..<size {
            let row = luma.advanced(by: y * lumaStride).assumingMemoryBound(to: UInt16.self)
            for x in 0..<size { row[x] = UInt16(codes(x: x, chromaRow: y / 2).i) << 6 }
        }
        let chroma = CVPixelBufferGetBaseAddressOfPlane(pb, 1)!
        let chromaStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        for cy in 0..<(size / 2) {
            let row = chroma.advanced(by: cy * chromaStride).assumingMemoryBound(to: UInt16.self)
            for cx in 0..<(size / 2) {
                let c = codes(x: 0, chromaRow: cy)
                row[cx * 2] = UInt16(c.ct) << 6
                row[cx * 2 + 1] = UInt16(c.cp) << 6
            }
        }
        return pb
    }

    private static func sample(_ pb: CVPixelBuffer, plane: Int, index: Int, row: Int) -> Int {
        let base = CVPixelBufferGetBaseAddressOfPlane(pb, plane)!
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, plane)
        return Int(base.advanced(by: row * stride).assumingMemoryBound(to: UInt16.self)[index] >> 6)
    }

    /// The reference's PQ RGB for one luma sample, saturated as the chain's RGB texture is.
    private static func expectedRGB(_ p: DolbyVisionIPTParams, x: Int, y: Int,
                                    toneMap: FrameChainToneMapParams? = nil) -> SIMD3<Double> {
        let c = codes(x: x, chromaRow: y / 2)
        let rgb = p.reconstructPQ(SIMD3(Double(c.i) / 1023, Double(c.ct) / 1023, Double(c.cp) / 1023), toneMap: toneMap)
        return SIMD3(min(max(rgb.x, 0), 1), min(max(rgb.y, 0), 1), min(max(rgb.z, 0), 1))
    }

    /// Without the tone map, then with it on the IPT intensity, in the one-kernel chain and in the two-pass
    /// one (the input maps in its own kernel and the tone map stage's per-channel pass is skipped). A low
    /// target puts most of the ramp above the knee. The mapped picture gets one code more of slack, because
    /// the curve's slope above the knee magnifies the error of the intensity.
    @Test("the GPU kernel matches the CPU reference to within two codes in luma and four in chroma, plus the dither",
          arguments: [(false, true), (true, true), (true, false)])
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func gpuMatchesCPU(toneMapped: Bool, fuses: Bool) throws {
        let params = try #require(DolbyVisionIPTFixture.params())
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let ipt = try DolbyVisionIPTInput(device: device)
        ipt.setParams(params)
        var toneMap: FrameChainToneMapParams?
        var stage: any FrameChainStage = PassThroughStage()
        if toneMapped {
            let master = HDR10StaticMetadata(maxCLL: 1000, maxFALL: 400, masteringPeakNits: 1000, masteringMinNits: 0.005)
            let curve = try #require(BT2390ToneCurve(sourcePeakNits: 1000, targetPeakNits: 200))
            stage = ToneMapStage(curve: curve, source: master)
            toneMap = FrameChainToneMapParams(curve)
        }
        let chain = try FrameChain(device: device, queue: queue, sourceWidth: Self.size, sourceHeight: Self.size,
                                   targetWidth: Self.size, targetHeight: Self.size, stages: [stage],
                                   fusesRoundTrip: fuses, input: ipt)
        #expect(chain.isRoundTripOnly == fuses)
        let slack = toneMapped ? 1.0 : 0.0
        let input = try Self.makeInput()
        let region = FrameUpscaler.PictureRegion(x: 0, y: 0, width: Self.size, height: Self.size)
        let (out, _) = try chain.process(input, picture: region)
        chain.attach(from: input, to: out)

        #expect(CVPixelBufferGetPixelFormatType(out) == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
        func tag(_ key: CFString) -> String? { CVBufferCopyAttachment(out, key, nil) as? String }
        #expect(tag(kCVImageBufferColorPrimariesKey) == kCVImageBufferColorPrimaries_ITU_R_2020 as String)
        #expect(tag(kCVImageBufferTransferFunctionKey) == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String)
        #expect(tag(kCVImageBufferYCbCrMatrixKey) == kCVImageBufferYCbCrMatrix_ITU_R_2020 as String)

        CVPixelBufferLockBaseAddress(out, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(out, .readOnly) }
        let kg = 1 - Self.kr - Self.kb
        var worstLuma = 0.0, worstChroma = 0.0
        var lumaWhere = "", chromaWhere = ""
        for y in 0..<Self.size {
            for x in 0..<Self.size {
                let rgb = Self.expectedRGB(params, x: x, y: y, toneMap: toneMap)
                let expected = Self.kr * rgb.x + kg * rgb.y + Self.kb * rgb.z
                // Video range 10-bit: 876 codes of luma over 64...940.
                let got = (Double(Self.sample(out, plane: 0, index: x, row: y)) - 64) / 876
                if abs(got - expected) > worstLuma {
                    worstLuma = abs(got - expected)
                    let c = Self.codes(x: x, chromaRow: y / 2)
                    lumaWhere = "(\(x),\(y)) I/Ct/Cp \(c.i)/\(c.ct)/\(c.cp) expected Y' \(expected) got \(got)"
                }
            }
        }
        // Untagged chroma sits on the left luma column, halfway between the block's rows.
        for cy in 0..<(Self.size / 2) {
            for cx in 0..<(Self.size / 2) {
                let a = Self.expectedRGB(params, x: cx * 2, y: cy * 2, toneMap: toneMap)
                let b = Self.expectedRGB(params, x: cx * 2, y: cy * 2 + 1, toneMap: toneMap)
                let mean = (a + b) * 0.5
                let y = Self.kr * mean.x + kg * mean.y + Self.kb * mean.z
                let cb = (mean.z - y) / (2 * (1 - Self.kb))
                let cr = (mean.x - y) / (2 * (1 - Self.kr))
                let gotCb = (Double(Self.sample(out, plane: 1, index: cx * 2, row: cy)) - 512) / 896
                let gotCr = (Double(Self.sample(out, plane: 1, index: cx * 2 + 1, row: cy)) - 512) / 896
                let e = max(abs(gotCb - cb), abs(gotCr - cr))
                if e > worstChroma {
                    worstChroma = e
                    let c = Self.codes(x: cx * 2, chromaRow: cy)
                    chromaWhere = "block (\(cx),\(cy)) I/Ct/Cp \(c.i)/\(c.ct)/\(c.cp) expected Cb/Cr \(cb)/\(cr) got \(gotCb)/\(gotCr)"
                }
            }
        }
        print("[DolbyVisionIPTInputMatchesCPUTests] worst luma \(worstLuma * 1023)/1023, chroma \(worstChroma * 1023)/1023")
        // The output dither (AE#957) can put a sample almost a whole video-range code off the value, where a
        // plain round was at most half a code off. The bounds were set for the round, so they get that half.
        let luma = 2.0 + slack + 0.5 * 1023 / 876, chroma = 4.0 + slack + 0.5 * 1023 / 896
        #expect(worstLuma < luma / 1023, "luma \(worstLuma * 1023) codes at \(lumaWhere)")
        #expect(worstChroma < chroma / 1023, "chroma \(worstChroma * 1023) codes at \(chromaWhere)")
    }

    @Test("a chain with the input and no parameters throws, and parameters are used for one frame only")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func missingParametersThrow() throws {
        let params = try #require(DolbyVisionIPTFixture.params())
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let ipt = try DolbyVisionIPTInput(device: device)
        let chain = try FrameChain(device: device, queue: queue, sourceWidth: Self.size, sourceHeight: Self.size,
                                   targetWidth: Self.size, targetHeight: Self.size, stages: [PassThroughStage()],
                                   input: ipt)
        let input = try Self.makeInput()
        let region = FrameUpscaler.PictureRegion(x: 0, y: 0, width: Self.size, height: Self.size)
        #expect(throws: (any Error).self) { _ = try chain.process(input, picture: region) }
        ipt.setParams(params)
        _ = try chain.process(input, picture: region)
        // Consumed: the next frame needs its own RPU.
        #expect(throws: (any Error).self) { _ = try chain.process(input, picture: region) }
    }

    @Test("an 8-bit input buffer is refused rather than misread")
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func eightBitInputIsRefused() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let ipt = try DolbyVisionIPTInput(device: device)
        let params = try #require(DolbyVisionIPTFixture.params())
        ipt.setParams(params)
        let chain = try FrameChain(device: device, queue: queue, sourceWidth: 64, sourceHeight: 64,
                                   targetWidth: 64, targetHeight: 64, stages: [PassThroughStage()], input: ipt)
        var pb: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferMetalCompatibilityKey: true,
                                      kCVPixelBufferIOSurfacePropertiesKey: [String: Any]()]
        #expect(CVPixelBufferCreate(kCFAllocatorDefault, 64, 64, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                    attrs as CFDictionary, &pb) == kCVReturnSuccess)
        let input = try #require(pb)
        #expect(throws: (any Error).self) {
            _ = try chain.process(input, picture: FrameUpscaler.PictureRegion(x: 0, y: 0, width: 64, height: 64))
        }
    }
}
#endif
