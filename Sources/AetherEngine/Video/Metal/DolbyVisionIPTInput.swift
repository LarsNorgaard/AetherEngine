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
    /// The neutral offset in xyz; w is the VDR clamp, `vdr_max / ((bl_max + 1) * vdr_scale)`, a per-frame value
    /// the kernel would otherwise divide out per sample.
    var yccOffset = SIMD4<Float>(repeating: 0)
    /// x, y, z: 1 when the I, Ct or Cp curve is read from the reshaping table.
    var lutFlags = SIMD4<UInt32>(repeating: 0)

    init() {}

    init(_ params: DolbyVisionIPTParams, lutFlags: SIMD4<UInt32> = SIMD4(repeating: 0)) {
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
                          Float(params.yccToRGBOffset.z),
                          Float(params.reshaping.vdrMax)
                              / (Float(params.reshaping.blMax &+ 1) * Float(params.reshaping.vdrScale)))
        self.lutFlags = lutFlags
    }
}

/// A frame chain input that reads a Dolby Vision Profile 5 picture (IPTPQc2 codes in a 10-bit bi-planar
/// buffer) and writes PQ-coded BT.2020 RGB into the chain's RGB texture, in place of the chain's own
/// YCbCr to RGB kernel (`dovi_ipt_to_pq_rgb`). The result is what `DolbyVisionIPTParams.reconstructPQ`
/// computes on the CPU, and the stages after it see an ordinary HDR10 picture.
///
/// With `encodeRoundTrip` (what the chain uses when its stages allow it) the same reconstruction, the
/// optional tone map and the YCbCr output run as one kernel (`dovi_ipt_round_trip`) and the RGB texture is
/// never written: at 4K that texture trip cost about 11 ms per frame on an A12.
///
/// Per frame: `setParams` with that frame's RPU, then exactly one `encode` or `encodeRoundTrip`. `setParams`
/// only stores the parameters; `encode` takes them (nothing is pending afterwards), advances to the next
/// in-flight slot and writes them into that slot's buffers, so the slot rotates once per encoded frame. An
/// `encode` with nothing pending throws: a frame without an RPU is never reconstructed with the previous
/// frame's.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class DolbyVisionIPTInput: FrameChainInput, @unchecked Sendable {

    /// The input's pipelines: the RGB-texture kernel and the fused round trip without and with the tone map.
    private struct Pipelines {
        let toRGB: MTLComputePipelineState
        let toRGBToneMapped: MTLComputePipelineState
        let roundTrip: MTLComputePipelineState
        let roundTripToneMapped: MTLComputePipelineState
    }

    private static let cache = MetalPipelineCache<Pipelines>()

    private let pipelines: Pipelines
    private let paramBuffers: [MTLBuffer]
    private let mmrBuffers: [MTLBuffer]
    private let lutBuffers: [MTLBuffer]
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
            let toRGB = DolbyVisionIPTShaderSource.kernelName
            return Pipelines(toRGB: try pipeline(toRGB, toneMap: false),
                             toRGBToneMapped: try pipeline(toRGB, toneMap: true),
                             roundTrip: try pipeline(roundTrip, toneMap: false),
                             roundTripToneMapped: try pipeline(roundTrip, toneMap: true))
        }
    }

    /// Compiles the input's pipeline and the chain's kernels for the system default device now, off the
    /// decode thread, so the first Profile 5 frame finds them built. The same caches the stage reads, so a
    /// frame that starts mid-compile waits for this one. False when there is no device or a compile fails
    /// (kept, as on first use).
    @discardableResult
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
        lutBuffers = try buffers(Self.lutCodes * 3 * MemoryLayout<Float>.size)
    }

    /// Entries per component in the reshaping table (10-bit codes).
    static let lutCodes = 1024

    /// Tabulates one component's polynomial reshaping curve for every 10-bit code, with the arithmetic of
    /// `dovi_eval_curve` in the shader (`dovi_select_piece`, `dovi_eval_poly`), as `DoviFelComposer`'s luma
    /// table does: the same piece pick, the same clamp, `float(coef) * 2^-shift` and the same fma order.
    /// The divisor is `bl_max + 1`, a power of two, so the GPU's division is exact as well. The result is
    /// the table the kernel reads in place of the evaluation. False (table not usable, the kernel evaluates
    /// per sample) when a piece is MMR, when codes go past 1023, or when the pivot range is inverted.
    static func fillReshapeLut(_ ptr: UnsafeMutablePointer<Float>, curve poly: DoviPolynomialParams,
                               blMax: UInt32) -> Bool {
        guard blMax <= UInt32(lutCodes - 1), !poly.usesMmr else { return false }
        let pieces = DoviPolynomialParams.maxPieces
        guard poly.pivots.count >= DoviPolynomialParams.maxPivots, poly.coef.count >= pieces,
              poly.order.count >= pieces, poly.coefShift.count >= pieces,
              poly.coef.allSatisfy({ $0.count >= 3 }) else { return false }
        let norm = Float(blMax &+ 1)
        guard poly.numPivots >= 2 else {
            for code in 0..<lutCodes { ptr[code] = Float(code) / norm }
            return true
        }
        let pivots = min(Int(poly.numPivots), DoviPolynomialParams.maxPivots)
        let lastPiece = pivots - 2
        let lo = Int(poly.pivots[0]), hi = Int(poly.pivots[pivots - 1])
        guard lo <= hi else { return false }
        for code in 0..<lutCodes {
            var piece = 0
            for i in 0...lastPiece where code >= Int(poly.pivots[i]) { piece = i }
            let x = Float(min(max(code, lo), hi)) / norm
            let inv = ldexpf(1, -Int32(truncatingIfNeeded: poly.coefShift[piece]))
            let coef = poly.coef[piece]
            var pred = Float(coef[0]) * inv
            let order = poly.order[piece]
            if order >= 1 { pred = fmaf(Float(coef[1]) * inv, x, pred) }
            if order >= 2 { pred = fmaf(Float(coef[2]) * inv, x * x, pred) }
            ptr[code] = pred
        }
        return true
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
    /// buffers 1 to 3 and 5. Throws when nothing is pending.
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
        let lut = lutBuffers[slot].contents().assumingMemoryBound(to: Float.self)
        let r = params.reshaping
        let lutFlags = SIMD4<UInt32>(
            Self.fillReshapeLut(lut, curve: r.polyY, blMax: r.blMax) ? 1 : 0,
            Self.fillReshapeLut(lut + Self.lutCodes, curve: r.polyCb, blMax: r.blMax) ? 1 : 0,
            Self.fillReshapeLut(lut + 2 * Self.lutCodes, curve: r.polyCr, blMax: r.blMax) ? 1 : 0, 0)
        lock.unlock()
        var m = DoviIPTMatrices(params, lutFlags: lutFlags)
        encoder.setBuffer(p, offset: 0, index: 1)
        encoder.setBuffer(mmrBuffers[slot], offset: 0, index: 2)
        encoder.setBytes(&m, length: MemoryLayout<DoviIPTMatrices>.size, index: 3)
        encoder.setBuffer(lutBuffers[slot], offset: 0, index: 5)
    }

    /// The tone map runs inside the kernels, on the intensity (see `DolbyVisionIPTShaderSource`).
    var toneMapsIntensity: Bool { true }

    /// Encodes the kernel over the whole of `rgb`. The chain has bound its colour parameters at buffer 0
    /// (the picture origin leads them). With `toneMap` the kernel maps the intensity and writes the result
    /// (params at buffer 4). Throws when no `setParams` is pending, and consumes what is.
    func encode(_ encoder: MTLComputeCommandEncoder, luma: MTLTexture, chroma: MTLTexture, rgb: MTLTexture,
                toneMap: FrameChainToneMapParams?, io: MetalFrameIO) throws {
        try bindFrame(encoder)
        if var toneMap {
            encoder.setBytes(&toneMap, length: MemoryLayout<FrameChainToneMapParams>.size, index: 4)
        }
        FrameChain.dispatch(encoder, toneMap == nil ? pipelines.toRGB : pipelines.toRGBToneMapped,
                            textures: [luma, chroma, rgb], grid: (rgb.width, rgb.height), io: io)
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
