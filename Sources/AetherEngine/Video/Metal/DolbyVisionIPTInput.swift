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
/// With `encodeRoundTrip` (what the chain uses when its stages allow it) the same reconstruction, the
/// optional tone map and the YCbCr output run as one kernel (`dovi_ipt_round_trip`) and the RGB texture is
/// never written: at 4K that texture trip cost ~11 ms per frame on an A12 (docs/measurements.md).
///
/// Per frame: `setParams` with that frame's RPU, then exactly one `encode` or `encodeRoundTrip`. `setParams` only stores the
/// parameters; `encode` takes them (nothing is pending afterwards), advances to the next in-flight slot and
/// writes them into that slot's buffers, so the slot rotates once per encoded frame. An `encode` with
/// nothing pending throws: a frame without an RPU is never reconstructed with the previous frame's.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class DolbyVisionIPTInput: FrameChainInput, @unchecked Sendable {

    /// The input's pipelines: the RGB-texture kernel and the fused round trip without and with the tone map.
    private struct Pipelines {
        let toRGB: MTLComputePipelineState
        let roundTrip: MTLComputePipelineState
        let roundTripToneMapped: MTLComputePipelineState
    }

    private static let cache = MetalPipelineCache<Pipelines>()

    private let pipelines: Pipelines
    private let paramBuffers: [MTLBuffer]
    private let mmrBuffers: [MTLBuffer]
    private let lock = NSLock()
    private var slot = 0
    private var pending: DolbyVisionIPTParams?

    private static func resolvePipelines(_ device: MTLDevice) throws -> Pipelines {
        try cache.resolve(device: device) {
            let library = try device.makeLibrary(source: DolbyVisionIPTShaderSource.source, options: nil)
            func pipeline(_ name: String, toneMap: Bool? = nil) throws -> MTLComputePipelineState {
                let function: MTLFunction?
                if let toneMap {
                    // Function constant 1 is `toneMapsInRoundTrip`.
                    let values = MTLFunctionConstantValues()
                    var v = toneMap
                    values.setConstantValue(&v, type: .bool, index: 1)
                    function = try library.makeFunction(name: name, constantValues: values)
                } else {
                    function = library.makeFunction(name: name)
                }
                guard let function else { throw FrameChain.Failure("kernel \(name) missing") }
                return try device.makeComputePipelineState(function: function)
            }
            let roundTrip = DolbyVisionIPTShaderSource.roundTripKernelName
            return Pipelines(toRGB: try pipeline(DolbyVisionIPTShaderSource.kernelName),
                             roundTrip: try pipeline(roundTrip, toneMap: false),
                             roundTripToneMapped: try pipeline(roundTrip, toneMap: true))
        }
    }

    /// Compiles the input's pipeline and the chain's kernels for the system default device now, off the
    /// decode thread, so the first Profile 5 frame finds them built. The same caches the stage reads, so a
    /// frame that starts mid-compile waits for this one. False when there is no device or a compile fails
    /// (kept, as on first use).
    static func prewarmPipelines() -> Bool {
        guard let device = MTLCreateSystemDefaultDevice() else { return false }
        let start = CFAbsoluteTimeGetCurrent()
        guard (try? resolvePipelines(device)) != nil, (try? FrameChainKernels.shared(for: device)) != nil
        else { return false }
        EngineLog.emit(String(format: "[VideoProcessing] Dolby Vision Profile 5 pipelines ready after %.1f ms (prewarm)",
                              (CFAbsoluteTimeGetCurrent() - start) * 1000), category: .swPlayback, level: .verbose)
        return true
    }

    /// `slotCount` is how many frames' buffers exist; it must be at least the depth of the
    /// `PipelinedFrameStage` that drives the chain (two frames on the GPU today), or a frame's buffers are
    /// rewritten while the GPU still reads them.
    init(device: MTLDevice, slotCount: Int = 2) throws {
        guard slotCount >= 1 else { throw FrameChain.Failure("slot count \(slotCount)") }
        pipelines = try Self.resolvePipelines(device)
        func buffers(_ length: Int) throws -> [MTLBuffer] {
            try (0..<slotCount).map { _ in
                guard let b = device.makeBuffer(length: length, options: .storageModeShared) else {
                    throw FrameChain.Failure("buffer of \(length) bytes not allocated")
                }
                return b
            }
        }
        paramBuffers = try buffers(DoviMetalParams.serializedSize)
        mmrBuffers = try buffers(DoviFelComposer.mmrTableCount * MemoryLayout<Float>.size)
    }

    /// Stores the next frame's parameters; the next `encode` uses them.
    func setParams(_ params: DolbyVisionIPTParams) {
        lock.lock()
        defer { lock.unlock() }
        pending = params
    }

    var hasPendingParams: Bool {
        lock.lock()
        defer { lock.unlock() }
        return pending != nil
    }

    /// Takes the pending parameters, advances the slot and writes them into that slot's buffers. Binds
    /// buffers 1 to 3. Throws when nothing is pending.
    private func bindFrame(_ encoder: MTLComputeCommandEncoder) throws {
        lock.lock()
        guard let params = pending else {
            lock.unlock()
            throw FrameChain.Failure("input has no parameters")
        }
        pending = nil
        slot = (slot + 1) % paramBuffers.count
        let slot = self.slot
        let p = paramBuffers[slot]
        params.reshaping.serialize(into: UnsafeMutableRawBufferPointer(start: p.contents(), count: p.length))
        DoviFelComposer.populateMmrTable(into: mmrBuffers[slot].contents().assumingMemoryBound(to: Float.self),
                                         params: params.reshaping)
        lock.unlock()
        var m = DoviIPTMatrices(params)
        encoder.setBuffer(p, offset: 0, index: 1)
        encoder.setBuffer(mmrBuffers[slot], offset: 0, index: 2)
        encoder.setBytes(&m, length: MemoryLayout<DoviIPTMatrices>.size, index: 3)
    }

    /// Encodes the kernel over the whole of `rgb`. The chain has bound its colour parameters at buffer 0
    /// (the picture origin leads them). Throws when no `setParams` is pending, and consumes what is.
    func encode(_ encoder: MTLComputeCommandEncoder, luma: MTLTexture, chroma: MTLTexture, rgb: MTLTexture,
                io: MetalFrameIO) throws {
        try bindFrame(encoder)
        FrameChain.dispatch(encoder, pipelines.toRGB, textures: [luma, chroma, rgb], grid: (rgb.width, rgb.height), io: io)
    }

    var supportsRoundTrip: Bool { true }

    /// The fused kernel over every 2x2 block of the output. Buffers: 0 the chain's colour parameters (already
    /// bound), 1 to 3 as `encode`, 4 the tone map parameters when `toneMap` is given. Throws when no
    /// `setParams` is pending, and consumes what is.
    func encodeRoundTrip(_ encoder: MTLComputeCommandEncoder, luma: MTLTexture, chroma: MTLTexture,
                         outLuma: MTLTexture, outChroma: MTLTexture, toneMap: FrameChainToneMapParams?,
                         io: MetalFrameIO) throws {
        try bindFrame(encoder)
        if var toneMap {
            encoder.setBytes(&toneMap, length: MemoryLayout<FrameChainToneMapParams>.size, index: 4)
        }
        FrameChain.dispatch(encoder, toneMap == nil ? pipelines.roundTrip : pipelines.roundTripToneMapped,
                            textures: [luma, chroma, outLuma, outChroma],
                            grid: (outLuma.width / 2, outLuma.height / 2), io: io)
    }
}
#endif
