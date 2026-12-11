#if !targetEnvironment(simulator)
import CoreVideo
import Foundation
import Metal

/// Measures how bright one HDR10 frame gets, on the GPU (`VideoProcessingOptions.measuresHDR10ScenePeak`).
/// One compute pass over the 4:2:0 input reads every 2x2 luma quad with its chroma sample, rebuilds the quad's
/// PQ-coded R'G'B' (BT.2020 non-constant-luminance matrix) from the quad's mean luma, and takes
/// `m = max(R', G', B')`. Each threadgroup reduces its quads in threadgroup memory and adds one atomic per
/// threadgroup to a small result buffer: the frame's maximum of `m` and its sum, both as `round(m * 1023)`.
///
/// The maximum of quad means, not a percentile, is deliberate: it is conservative, so a highlight is never
/// clipped by a scene peak that came out low. The input is already PQ coded, so no transfer function is
/// evaluated. The pass has its own command buffer on the chain's queue, committed in `measure`, so it runs
/// ahead of the frame's chain work. The sum of a 4K frame (about 2.07 million quads times 1023) fits in
/// 32 bits; a larger picture is refused (`Failure`) and the title's curve stays.
///
/// Results go into a ring of `slotCount` buffers, one per frame the pipeline keeps in flight, so two frames on
/// the GPU never share one. `measure` takes the next slot and the caller reads it with `Pending.finish()`
/// before the pipeline frees that frame's slot.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class ScenePeakMeter: @unchecked Sendable {

    struct Failure: GPUStageFailure, CustomStringConvertible {
        let description: String
        let underlying: Error?
        init(_ description: String, underlying: Error? = nil) {
            self.description = description
            self.underlying = underlying
        }
    }

    /// One frame's result in the PQ domain (0...1).
    struct Measurement: Equatable, Sendable {
        let peakPQ: Double
        let meanPQ: Double

        /// From the buffer's two words: the maximum and the sum of `round(m * 1023)`, over `quadCount` quads.
        init(maxCode: UInt32, sumCode: UInt32, quadCount: Int) {
            peakPQ = Double(maxCode) / ScenePeakMeter.codeScale
            meanPQ = quadCount > 0 ? Double(sumCode) / Double(quadCount) / ScenePeakMeter.codeScale : 0
        }
    }

    /// A measurement on the GPU, committed. Read it once the frame's own work completed.
    struct Pending: @unchecked Sendable {
        fileprivate let commandBuffer: MTLCommandBuffer
        fileprivate let lease: MetalTextureLease
        fileprivate let results: MTLBuffer
        fileprivate let quadCount: Int

        /// Waits for the pass (it ran ahead of the frame's chain work on the same queue, so it is nearly always
        /// done) and reads it. Nil when the command buffer failed. `gpuMs` is its GPU time.
        func finish() -> (measurement: Measurement, gpuMs: Double)? {
            commandBuffer.waitUntilCompleted()
            return withExtendedLifetime(lease) {
                guard commandBuffer.status == .completed else { return nil }
                let words = results.contents().assumingMemoryBound(to: UInt32.self)
                let measurement = Measurement(maxCode: words[0], sumCode: words[1], quadCount: quadCount)
                return (measurement, max(0, (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1000))
            }
        }
    }

    /// PQ codes per unit: the buffer holds `round(m * 1023)`.
    static let codeScale = 1023.0
    /// Quads a picture may have before its sum could pass 32 bits (4096 * 4096 / 4 = 4.19 million).
    static let maxQuads = Int(UInt32.max) / 1023
    /// The kernel's threadgroup, 16 x 16: its reduction arrays hold 256 values.
    private static let threadgroup = MTLSize(width: 16, height: 16, depth: 1)

    private let queue: MTLCommandQueue
    private let io: MetalFrameIO
    private let pipeline: MTLComputePipelineState
    private let buffers: [MTLBuffer]
    private var nextSlot = 0
    private static let cache = MetalPipelineCache<MTLComputePipelineState>()

    init(device: MTLDevice, queue: MTLCommandQueue, slotCount: Int) throws {
        guard let io = MetalFrameIO(device: device) else { throw Failure("no Metal texture cache") }
        let pipeline: MTLComputePipelineState
        do {
            pipeline = try Self.cache.resolve(device: device) {
                let library = try device.makeLibrary(source: ScenePeakShaderSource.source, options: nil)
                guard let function = library.makeFunction(name: ScenePeakShaderSource.kernel) else {
                    throw Failure("kernel \(ScenePeakShaderSource.kernel) missing")
                }
                return try device.makeComputePipelineState(function: function)
            }
        } catch {
            throw Failure("scene peak kernel not built", underlying: error)
        }
        guard pipeline.maxTotalThreadsPerThreadgroup >= Self.threadgroup.width * Self.threadgroup.height else {
            throw Failure("threadgroup of 256 not supported")
        }
        var buffers: [MTLBuffer] = []
        for _ in 0 ..< max(1, slotCount) {
            guard let buffer = device.makeBuffer(length: 2 * MemoryLayout<UInt32>.size, options: .storageModeShared) else {
                throw Failure("no result buffer")
            }
            buffers.append(buffer)
        }
        self.queue = queue
        self.io = io
        self.pipeline = pipeline
        self.buffers = buffers
    }

    /// Encodes and commits the pass over `picture` of `input` (8 or 10-bit 4:2:0, video or full range).
    /// Call it on the thread that encodes the frame, after the frame's own encode succeeded: the slot advances
    /// only here, so a frame that fails before this leaves the ring as it was. Throws without committing.
    func measure(_ input: CVPixelBuffer, picture: FrameUpscaler.PictureRegion) throws -> Pending {
        io.flush()
        let format = CVPixelBufferGetPixelFormatType(input)
        guard FrameChain.supportedFormats.contains(format) else { throw Failure("pixel format \(format) not supported") }
        let quads = (width: picture.width / 2, height: picture.height / 2)
        guard quads.width > 0, quads.height > 0 else { throw Failure("empty picture") }
        guard quads.width * quads.height <= Self.maxQuads else {
            throw Failure("picture \(picture.width)x\(picture.height) is too large to sum in 32 bits")
        }
        let tenBit = format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        let videoRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        var params = FrameChainColorParams(tenBit: tenBit, videoRange: videoRange, matrix: .bt2020,
                                           siting: ChromaSiting.of(input), origin: (picture.x, picture.y))
        let lease = io.lease()
        guard let luma = io.texture(input, plane: 0, format: tenBit ? .r16Unorm : .r8Unorm, in: lease),
              let chroma = io.texture(input, plane: 1, format: tenBit ? .rg16Unorm : .rg8Unorm, in: lease)
        else { throw Failure("no Metal texture for the input planes") }
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw Failure("no command buffer")
        }
        let results = buffers[nextSlot]
        results.contents().initializeMemory(as: UInt32.self, repeating: 0, count: 2)
        var size = SIMD2<UInt32>(UInt32(quads.width), UInt32(quads.height))
        enc.setComputePipelineState(pipeline)
        enc.setBytes(&params, length: MemoryLayout<FrameChainColorParams>.size, index: 0)
        enc.setBytes(&size, length: MemoryLayout<SIMD2<UInt32>>.size, index: 1)
        enc.setBuffer(results, offset: 0, index: 2)
        enc.setTexture(luma, index: 0)
        enc.setTexture(chroma, index: 1)
        io.dispatch(enc, grid: (quads.width, quads.height), threadgroup: Self.threadgroup)
        enc.endEncoding()
        cb.commit()
        nextSlot = (nextSlot + 1) % buffers.count
        return Pending(commandBuffer: cb, lease: lease, results: results, quadCount: quads.width * quads.height)
    }
}

enum ScenePeakShaderSource {
    static let kernel = "scenePeakMeasure"

    /// The chain's helpers (colour parameters) plus the measurement kernel. Every thread reaches the barriers;
    /// threads outside the picture add 0, and the CPU divides by the real quad count.
    static let source = FrameChainShaderSource.helpers + "\n" + """
    kernel void scenePeakMeasure(constant FrameChainColorParams &p [[buffer(0)]],
                                 constant uint2 &quads [[buffer(1)]],
                                 device atomic_uint *result [[buffer(2)]],
                                 texture2d<float, access::read> yTex [[texture(0)]],
                                 texture2d<float, access::read> cTex [[texture(1)]],
                                 uint2 gid [[thread_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
        threadgroup uint maxes[256];
        threadgroup uint sums[256];
        uint code = 0;
        if (gid.x < quads.x && gid.y < quads.y) {
            uint2 origin = uint2(p.originX, p.originY);
            uint2 luma = origin + gid * 2;
            float ySum = 0.0;
            for (uint k = 0; k < 4; k++) {
                ySum += yTex.read(luma + uint2(k & 1, k >> 1)).r;
            }
            float y = (ySum * 0.25 * p.codeScale - p.yOffset) / p.yRange;
            float2 c = (cTex.read(origin / 2 + gid).rg * p.codeScale - p.cOffset) / p.cRange;
            float kg = 1.0 - p.kr - p.kb;
            float r = y + 2.0 * (1.0 - p.kr) * c.y;
            float b = y + 2.0 * (1.0 - p.kb) * c.x;
            float g = (y - p.kr * r - p.kb * b) / kg;
            float m = saturate(max(r, max(g, b)));
            code = uint(rint(m * 1023.0));
        }
        maxes[tid] = code;
        sums[tid] = code;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                maxes[tid] = max(maxes[tid], maxes[tid + s]);
                sums[tid] += sums[tid + s];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            atomic_fetch_max_explicit(&result[0], maxes[0], memory_order_relaxed);
            atomic_fetch_add_explicit(&result[1], sums[0], memory_order_relaxed);
        }
    }
    """
}
#endif
