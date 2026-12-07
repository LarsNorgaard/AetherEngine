// Only with the DualLayerDolbyVision trait (off by default).
#if DualLayerDolbyVision && !targetEnvironment(simulator)
import Foundation
import Metal
import simd

/// Layout matches `DoviIPTMatrices` in `DolbyVisionIPTShaderSource`: rows are `SIMD4<Float>` (16-byte
/// aligned, the fourth lane unused), so Swift and Metal agree without padding rules to remember.
struct DoviIPTMatrices {
    var yccToRGB0 = SIMD4<Float>(repeating: 0)
    var yccToRGB1 = SIMD4<Float>(repeating: 0)
    var yccToRGB2 = SIMD4<Float>(repeating: 0)
    /// `lms_to_rgb * rgb_to_lms`: the RPU's matrix and the fixed BT.2020 one, folded.
    var lmsToRGB0 = SIMD4<Float>(repeating: 0)
    var lmsToRGB1 = SIMD4<Float>(repeating: 0)
    var lmsToRGB2 = SIMD4<Float>(repeating: 0)
    var yccOffset = SIMD4<Float>(repeating: 0)

    init() {}

    init(_ params: DolbyVisionIPTParams) {
        func row(_ m: simd_double3x3, _ r: Int) -> SIMD4<Float> {
            // simd matrices index [column][row]; the CPU reference multiplies `m * v`.
            SIMD4(Float(m[0][r]), Float(m[1][r]), Float(m[2][r]), 0)
        }
        let lms = DolbyVisionIPTParams.lmsToRGB * params.rgbToLMS
        yccToRGB0 = row(params.yccToRGB, 0)
        yccToRGB1 = row(params.yccToRGB, 1)
        yccToRGB2 = row(params.yccToRGB, 2)
        lmsToRGB0 = row(lms, 0)
        lmsToRGB1 = row(lms, 1)
        lmsToRGB2 = row(lms, 2)
        yccOffset = SIMD4(Float(params.yccToRGBOffset.x), Float(params.yccToRGBOffset.y),
                          Float(params.yccToRGBOffset.z), 0)
    }
}

/// A frame chain input that reads a Dolby Vision Profile 5 picture (IPTPQc2 codes in a 10-bit bi-planar
/// buffer) and writes PQ-coded BT.2020 RGB into the chain's RGB texture, in place of the chain's own
/// YCbCr to RGB kernel (`dovi_ipt_to_pq_rgb`). The result is what `DolbyVisionIPTParams.reconstructPQ`
/// computes on the CPU, and the stages after it see an ordinary HDR10 picture.
///
/// The RPU changes every frame, so `setParams` is called before each `encode`. The parameter and MMR
/// buffers are double-buffered: `FrameChain.encode` hands its work to a `PipelinedFrameStage`, which keeps
/// two frames on the GPU, so a frame's buffers are not rewritten until the frame before it has finished.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class DolbyVisionIPTInput: FrameChainInput, @unchecked Sendable {

    /// In-flight frames; the same as `FrameToneMapper` keeps on the GPU.
    static let slotCount = 2
    /// `float`s in the MMR table: three components, eight pieces, a constant and 21 coefficients each.
    private static let mmrTableFloats = 3 * DoviMmrParams.maxPieces * (1 + DoviMmrParams.coefficientsPerPiece)

    private static let cache = MetalPipelineCache<MTLComputePipelineState>()

    private let pipeline: MTLComputePipelineState
    private let paramBuffers: [MTLBuffer]
    private let mmrBuffers: [MTLBuffer]
    private let lock = NSLock()
    private var slot = 0
    private var matrices = DoviIPTMatrices()
    private var hasParams = false

    init(device: MTLDevice) throws {
        pipeline = try Self.cache.resolve(device: device) {
            let library = try device.makeLibrary(source: DolbyVisionIPTShaderSource.source, options: nil)
            guard let function = library.makeFunction(name: DolbyVisionIPTShaderSource.kernelName) else {
                throw FrameChain.Failure("kernel \(DolbyVisionIPTShaderSource.kernelName) missing")
            }
            return try device.makeComputePipelineState(function: function)
        }
        func buffers(_ length: Int) throws -> [MTLBuffer] {
            try (0..<Self.slotCount).map { _ in
                guard let b = device.makeBuffer(length: length, options: .storageModeShared) else {
                    throw FrameChain.Failure("buffer of \(length) bytes not allocated")
                }
                return b
            }
        }
        paramBuffers = try buffers(DoviMetalParams.serializedSize)
        mmrBuffers = try buffers(Self.mmrTableFloats * MemoryLayout<Float>.size)
    }

    /// Takes the next frame's parameters into the next in-flight slot. Call once before each `encode`.
    func setParams(_ params: DolbyVisionIPTParams) {
        lock.lock()
        defer { lock.unlock() }
        slot = (slot + 1) % Self.slotCount
        let p = paramBuffers[slot]
        params.reshaping.serialize(into: UnsafeMutableRawBufferPointer(start: p.contents(), count: p.length))
        DoviFelComposer.populateMmrTable(into: mmrBuffers[slot].contents().assumingMemoryBound(to: Float.self),
                                         params: params.reshaping)
        matrices = DoviIPTMatrices(params)
        hasParams = true
    }

    /// Encodes the kernel over the whole of `rgb`. The chain has bound its colour parameters at buffer 0
    /// (the picture origin leads them). Encodes nothing before the first `setParams`.
    func encode(_ encoder: MTLComputeCommandEncoder, luma: MTLTexture, chroma: MTLTexture, rgb: MTLTexture,
                io: MetalFrameIO) {
        lock.lock()
        let slot = self.slot
        var m = matrices
        let ready = hasParams
        lock.unlock()
        guard ready else { return }
        encoder.setBuffer(paramBuffers[slot], offset: 0, index: 1)
        encoder.setBuffer(mmrBuffers[slot], offset: 0, index: 2)
        encoder.setBytes(&m, length: MemoryLayout<DoviIPTMatrices>.size, index: 3)
        FrameChain.dispatch(encoder, pipeline, textures: [luma, chroma, rgb], grid: (rgb.width, rgb.height), io: io)
    }
}
#endif
