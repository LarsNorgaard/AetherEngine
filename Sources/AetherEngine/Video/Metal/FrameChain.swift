#if !targetEnvironment(simulator)
import CoreVideo
import Foundation
import Metal

/// A chain of GPU stages over one decoded frame (AE#957, AE#1039): the 4:2:0 picture (8 or 10-bit) goes to
/// RGB in a half-float texture, through each stage in order, and back to the input's pixel format at the
/// target size, resampled bilinearly where the last stage does not land on it. Everything runs in one
/// command buffer. Stages see the input's non-linear RGB in 0...1 (gamma or PQ coded); the chain does no
/// transfer handling, and a stage that needs one (the tone map, on PQ) is built for it.
///
/// When no stage needs the RGB picture (`FrameChainStage.isIdentity`) and the size stays, one kernel does
/// the whole round trip with the same arithmetic and no RGB texture between the passes. At 4K that texture
/// is 66 MB written and read back per frame, which kept an A12 Apple TV's GPU busy about 10 ms per frame.
/// No playback path builds such a chain yet: line art changes the picture and the size.
/// Where the width and the picture's x origin are multiples of 4 (`roundTripIsWide`), that kernel moves
/// four luma samples per access and folds the colour arithmetic: 2.7 ms instead of 4.0 on the A12, where
/// the arithmetic, not the memory or the sampler, set the time.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class FrameChain {

    struct Failure: GPUStageFailure, CustomStringConvertible {
        let description: String
        let underlying: Error?
        init(_ description: String, underlying: Error? = nil) {
            self.description = description
            self.underlying = underlying
        }
    }

    let sourceWidth: Int
    let sourceHeight: Int
    let targetWidth: Int
    let targetHeight: Int
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let kernels: FrameChainKernels
    private let io: MetalFrameIO
    private let stages: [any FrameChainStage]
    /// Replaces the YCbCr to RGB kernel (`FrameChainInput`); nil is the chain's own conversion.
    private let inputKernel: (any FrameChainInput)?
    /// Nil when the chain runs as one round-trip kernel (`isRoundTripOnly`).
    private let rgb: MTLTexture?
    /// One kernel from the input planes to the output planes, no RGB texture.
    let isRoundTripOnly: Bool
    /// The tone map the round-trip kernel runs on each sample, when a stage fuses one into it.
    private var roundTripToneMap: FrameChainToneMapParams?
    /// The tone map an input that maps on its own intensity (`FrameChainInput.toneMapsIntensity`) runs in the
    /// two-pass chain. Its stage (`absorbedStage`) is then skipped: the per-channel pass would map twice.
    private var inputToneMap: FrameChainToneMapParams?
    private let absorbedStage: Int?
    private var outputPools: [OSType: CVPixelBufferPool] = [:]

    /// Replaces the tone map's params for the encodes that follow (a Dolby Vision Profile 5 scene's own
    /// curve). Only a chain that has a tone map takes it: the kernel variant is fixed at init, so this changes
    /// the numbers, never whether the map runs. Call it from the thread that serialises `encode` (the tone
    /// mapper holds its lock across both), once per frame. A frame already encoded is unaffected: both paths
    /// bind the params with `setBytes`, which copies them into the command buffer when called.
    func setToneMap(_ params: FrameChainToneMapParams) {
        if roundTripToneMap != nil { roundTripToneMap = params }
        if inputToneMap != nil { inputToneMap = params }
        for case let stage as ToneMapStage in stages { stage.setParams(params) }
    }

    /// The formats the chain reads and writes: 8 and 10-bit bi-planar 4:2:0, video and full range.
    static let supportedFormats: Set<OSType> = [
        kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
    ]

    /// `fusesRoundTrip: false` keeps the two passes even where one kernel would do; for comparing the two.
    /// `io` is the chain's own texture cache and dispatch; nil makes one for `device`.
    /// `input` replaces the chain's YCbCr to RGB kernel (a Dolby Vision Profile 5 picture is not YCbCr). Its
    /// output is always 10-bit video-range BT.2020 PQ, whatever the input buffer carried (`attach` writes the
    /// tags). The input buffer must be 10-bit. The round trip is fused (input, optional tone map and output
    /// in one kernel) when the input supports it (`FrameChainInput.supportsRoundTrip`) and the stages allow
    /// it, exactly as without an input.
    init(device: MTLDevice, queue: MTLCommandQueue, sourceWidth: Int, sourceHeight: Int,
         targetWidth: Int, targetHeight: Int, stages: [any FrameChainStage], fusesRoundTrip: Bool = true,
         io: MetalFrameIO? = nil, input: (any FrameChainInput)? = nil) throws {
        let kernels: FrameChainKernels
        do {
            kernels = try FrameChainKernels.shared(for: device)
        } catch {
            throw Failure("chain kernels not built", underlying: error)
        }
        guard let io = io ?? MetalFrameIO(device: device) else { throw Failure("no Metal texture cache") }
        guard targetWidth % 2 == 0, targetHeight % 2 == 0 else { throw Failure("odd target size") }
        self.device = device
        self.queue = queue
        self.kernels = kernels
        self.io = io
        self.sourceWidth = sourceWidth
        self.sourceHeight = sourceHeight
        self.targetWidth = targetWidth
        self.targetHeight = targetHeight
        self.stages = stages
        inputKernel = input
        let toneMaps = stages.compactMap(\.fusedToneMap)
        isRoundTripOnly = fusesRoundTrip && (input?.supportsRoundTrip ?? true) && toneMaps.count <= 1
            && stages.allSatisfy { $0.isIdentity || $0.fusedToneMap != nil }
            && sourceWidth == targetWidth && sourceHeight == targetHeight
        roundTripToneMap = isRoundTripOnly ? toneMaps.first : nil
        // An input that maps tone itself takes the first tone map stage when only identity stages precede it.
        var absorbed: Int?
        if !isRoundTripOnly, input?.toneMapsIntensity == true {
            for (i, stage) in stages.enumerated() {
                if stage.fusedToneMap != nil { absorbed = i; break }
                if !stage.isIdentity { break }
            }
        }
        absorbedStage = absorbed
        inputToneMap = absorbed.flatMap { stages[$0].fusedToneMap }
        rgb = isRoundTripOnly ? nil : try Self.texture(device, sourceWidth, sourceHeight)
        var size = (sourceWidth, sourceHeight)
        // The one kernel runs a fused stage's arithmetic itself: nothing to allocate.
        for (i, stage) in stages.enumerated() where !isRoundTripOnly && i != absorbed {
            let last = i == stages.count - 1
            size = try stage.prepare(io: io, kernels: kernels, input: size,
                                     finalTarget: last ? (targetWidth, targetHeight) : nil)
        }
    }

    static func texture(_ device: MTLDevice, _ width: Int, _ height: Int) throws -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height,
                                                         mipmapped: false)
        d.usage = [.shaderRead, .shaderWrite]
        d.storageMode = .private
        guard let t = device.makeTexture(descriptor: d) else { throw Failure("texture \(width)x\(height) not allocated") }
        return t
    }

    /// The colour volume the chain's output fits in: the last stage that declares one sets it.
    var outputColorVolume: FrameChainColorVolume {
        FrameChainColorVolume.ofChain(stages.map(\.outputColorVolume))
    }

    /// Retargets the chain's fused tone map to a new curve and source without rebuilding: same
    /// kernels, same textures, same pools, so the FEL-to-HDR10 path can pay it per frame. `trim` is
    /// the frame's own CM2.9 L2 trim selection (nil: neutral). Throws
    /// unless the chain runs as one round-trip kernel around a single tone-map stage (the only
    /// shape the tone mapper builds at its own size).
    func updateToneMap(curve: BT2390ToneCurve, source: HDR10StaticMetadata, trim: DoviL2TrimShape? = nil) throws {
        guard isRoundTripOnly,
              stages.count == 1,
              let stage = stages.first as? ToneMapStage else {
            throw Failure("chain is not a single fused tone map")
        }
        stage.update(curve: curve, source: source, trim: trim)
        roundTripToneMap = stage.fusedToneMap
    }

    /// Gives `output` the attachments of `input`, minus its geometry keys, with the HDR10 metadata of
    /// `outputColorVolume`. Callers run it on every buffer `process` returns.
    func attach(from input: CVPixelBuffer, to output: CVPixelBuffer) {
        FrameChainOutputAttachments.carry(from: input, to: output, volume: outputColorVolume)
        if inputKernel != nil {
            // The input kernel's picture is PQ-coded BT.2020 whatever the buffer said (Profile 5 buffers carry
            // no usable tags, or IPT's own), and the output is encoded with the BT.2020 matrix.
            let tags: [(CFString, CFString)] = [
                (kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020),
                (kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ),
                (kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020),
            ]
            for (key, value) in tags {
                CVBufferSetAttachment(output, key, value, .shouldPropagate)
            }
        }
    }

    /// `picture` is the region of `input` the chain scales (the clean aperture), with an even origin.
    /// Returns a buffer of the input's format at the target size, its attachments not yet set (`attach`
    /// replaces them), and the command buffer's GPU time in milliseconds.
    func process(_ input: CVPixelBuffer, picture: FrameUpscaler.PictureRegion) throws -> (CVPixelBuffer, Double) {
        let encoded = try encode(input, picture: picture)
        encoded.work.commandBuffer.commit()
        encoded.work.commandBuffer.waitUntilCompleted()
        return (encoded.output, try encoded.work.finish())
    }

    /// `process` without the commit and the wait (AE#957): a `PipelinedFrameStage` adds its completion
    /// handler, commits, and keeps two frames on the GPU at once. `output` holds the picture once the
    /// work completed.
    func encode(_ input: CVPixelBuffer, picture: FrameUpscaler.PictureRegion) throws
        -> (output: CVPixelBuffer, work: EncodedGPUWork) {
        // Here, not at completion: the cache is only touched on the encoding thread. A texture an
        // earlier frame still uses stays alive in its work's lease, and so does the cache.
        io.flush()
        let format = CVPixelBufferGetPixelFormatType(input)
        guard Self.supportedFormats.contains(format) else { throw Failure("pixel format \(format) not supported") }
        guard picture.width == sourceWidth, picture.height == sourceHeight else {
            throw Failure("picture \(picture.width)x\(picture.height) is not the chain's \(sourceWidth)x\(sourceHeight)")
        }
        let tenBit = format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        let videoRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        var params = FrameChainColorParams(tenBit: tenBit, videoRange: videoRange, matrix: UpscaleMatrix.of(input),
                                           siting: ChromaSiting.of(input), origin: (picture.x, picture.y))
        var outputFormat = format
        if inputKernel != nil {
            // IPT codes are read as they are; the output is 10-bit video-range BT.2020 whatever the input was.
            guard tenBit else { throw Failure("input kernel needs a 10-bit buffer, got format \(format)") }
            guard inputKernel?.hasPendingParams == true else { throw Failure("input has no parameters") }
            params = FrameChainColorParams(tenBit: true, videoRange: true, matrix: .bt2020,
                                           siting: ChromaSiting.of(input), origin: (picture.x, picture.y))
            outputFormat = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        }
        let output = try makeOutput(format: outputFormat)
        let lumaFormat: MTLPixelFormat = tenBit ? .r16Unorm : .r8Unorm
        let chromaFormat: MTLPixelFormat = tenBit ? .rg16Unorm : .rg8Unorm
        // The wide round trip sees luma and the output chroma as 4-sample texels (2 CbCr pairs for chroma).
        // The input's fused kernel has no wide form, and its planes are r16Unorm and rg16Unorm.
        let wide = rgb == nil && inputKernel == nil
            && Self.roundTripIsWide(targetWidth: targetWidth, pictureX: picture.x)
        let wideFormat: MTLPixelFormat = tenBit ? .rgba16Unorm : .rgba8Unorm
        let lease = io.lease()
        let iy = try planeTexture(input, plane: 0, format: wide ? wideFormat : lumaFormat, widthDivisor: wide ? 4 : 1, lease)
        let ic = try planeTexture(input, plane: 1, format: chromaFormat, lease)
        let oy = try planeTexture(output, plane: 0, format: wide ? wideFormat : lumaFormat, widthDivisor: wide ? 4 : 1, lease)
        let oc = try planeTexture(output, plane: 1, format: wide ? wideFormat : chromaFormat, widthDivisor: wide ? 2 : 1, lease)

        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw Failure("no command buffer")
        }
        enc.setBytes(&params, length: MemoryLayout<FrameChainColorParams>.size, index: 0)
        if let rgb {
            if let inputKernel {
                do {
                    try inputKernel.encode(enc, luma: iy, chroma: ic, rgb: rgb, toneMap: inputToneMap, io: io)
                } catch {
                    enc.endEncoding()
                    throw Failure("input kernel failed", underlying: error)
                }
            } else {
                Self.dispatch(enc, kernels.toRGB, textures: [iy, ic, rgb], grid: (sourceWidth, sourceHeight), io: io)
            }
            var current = rgb
            var written = false
            for (i, stage) in stages.enumerated() where i != absorbedStage {
                if i == stages.count - 1, stage.encodeFinal(enc, input: current, luma: oy, chroma: oc) {
                    written = true
                } else {
                    current = stage.encode(enc, input: current)
                }
            }
            if !written {
                enc.setBytes(&params, length: MemoryLayout<FrameChainColorParams>.size, index: 0)
                Self.dispatch(enc, kernels.toYCbCr, textures: [current, oy, oc],
                              grid: (targetWidth / 2, targetHeight / 2), io: io)
            }
        } else if let inputKernel {
            do {
                try inputKernel.encodeRoundTrip(enc, luma: iy, chroma: ic, outLuma: oy, outChroma: oc,
                                                toneMap: roundTripToneMap, io: io)
            } catch {
                enc.endEncoding()
                throw Failure("input kernel failed", underlying: error)
            }
        } else {
            if var toneMap = roundTripToneMap {
                enc.setBytes(&toneMap, length: MemoryLayout<FrameChainToneMapParams>.size, index: 1)
            }
            let mapped = roundTripToneMap != nil
            if wide {
                Self.dispatch(enc, mapped ? kernels.roundTripWideToneMapped : kernels.roundTripWide,
                              textures: [iy, ic, oy, oc], grid: (targetWidth / 4, targetHeight / 2), io: io)
            } else {
                Self.dispatch(enc, mapped ? kernels.roundTripToneMapped : kernels.roundTrip,
                              textures: [iy, ic, oy, oc], grid: (targetWidth / 2, targetHeight / 2), io: io)
            }
        }
        enc.endEncoding()
        return (output, EncodedGPUWork(commandBuffer: cb, textures: lease) { status, error in
            Failure("command buffer \(status.rawValue): \(error.map { "\($0)" } ?? "no error")", underlying: error)
        })
    }

    /// The wide round trip reads luma four samples at a time, so the width and the picture's x origin
    /// must land on those texels.
    static func roundTripIsWide(targetWidth: Int, pictureX: Int) -> Bool {
        targetWidth % 4 == 0 && pictureX % 4 == 0
    }

    static func dispatch(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState,
                         textures: [MTLTexture], grid: (Int, Int), io: MetalFrameIO) {
        encoder.setComputePipelineState(pipeline)
        for (i, t) in textures.enumerated() { encoder.setTexture(t, index: i) }
        let w = pipeline.threadExecutionWidth
        let h = max(1, min(16, pipeline.maxTotalThreadsPerThreadgroup / w))
        io.dispatch(encoder, grid: grid, threadgroup: MTLSize(width: w, height: h, depth: 1))
    }

    private func planeTexture(_ buffer: CVPixelBuffer, plane: Int, format: MTLPixelFormat,
                              widthDivisor: Int = 1, _ lease: MetalTextureLease) throws -> MTLTexture {
        try io.requireTexture(
            buffer, plane: plane, format: format,
            width: CVPixelBufferGetWidthOfPlane(buffer, plane) / widthDivisor, in: lease
        ) { Failure($0) }
    }

    private func makeOutput(format: OSType) throws -> CVPixelBuffer {
        try MetalFrameIO.makePooledOutput(
            pools: &outputPools, width: targetWidth, height: targetHeight, format: format) { Failure($0) }
    }
}

/// What fills the chain's RGB texture from the input planes instead of the YCbCr to RGB kernel: a picture
/// whose samples are not Y'CbCr (Dolby Vision Profile 5's IPT). The chain has bound its colour parameters at
/// buffer 0 (the picture origin leads them); `luma` is r16Unorm and `chroma` rg16Unorm, 10-bit in the high
/// bits of 16, and `rgb` is the half-float texture at the source size, to be written with PQ-coded
/// BT.2020 RGB in 0...1. Not trait-gated: the chain compiles the same with or without the DV composer.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
protocol FrameChainInput: AnyObject {
    /// True when the next `encode` has what it needs (a frame's parameters). The chain asks before it
    /// allocates anything, so a frame the input cannot take fails cleanly.
    var hasPendingParams: Bool { get }
    /// Throws when it cannot encode; the chain then ends the encoder and fails the frame.
    /// `toneMap` is given only when `toneMapsIntensity`: the kernel then maps the picture as it writes `rgb`.
    func encode(_ encoder: MTLComputeCommandEncoder, luma: MTLTexture, chroma: MTLTexture, rgb: MTLTexture,
                toneMap: FrameChainToneMapParams?, io: MetalFrameIO) throws
    /// True when the input applies the chain's tone map itself, on the picture's intensity, in `encode` and
    /// `encodeRoundTrip`. The chain then leaves the tone map stage's own per-channel pass out of the two-pass
    /// chain.
    var toneMapsIntensity: Bool { get }
    /// True when `encodeRoundTrip` exists, so the chain may run input, tone map and output as one kernel.
    var supportsRoundTrip: Bool { get }
    /// The fused form of `encode` plus the chain's last steps: one thread per 2x2 block reads the input
    /// planes, reconstructs the four samples as `encode` would (rounded to half), applies `toneMap` when
    /// given and writes the block into `outLuma` and `outChroma` with the colour parameters at buffer 0.
    func encodeRoundTrip(_ encoder: MTLComputeCommandEncoder, luma: MTLTexture, chroma: MTLTexture,
                         outLuma: MTLTexture, outChroma: MTLTexture, toneMap: FrameChainToneMapParams?,
                         io: MetalFrameIO) throws
}

@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
extension FrameChainInput {
    var toneMapsIntensity: Bool { false }
    var supportsRoundTrip: Bool { false }
    func encodeRoundTrip(_ encoder: MTLComputeCommandEncoder, luma: MTLTexture, chroma: MTLTexture,
                         outLuma: MTLTexture, outChroma: MTLTexture, toneMap: FrameChainToneMapParams?,
                         io: MetalFrameIO) throws {
        throw FrameChain.Failure("input has no fused round trip")
    }
}

/// One step of a `FrameChain`: RGB half-float texture in, RGB half-float texture out.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
protocol FrameChainStage: AnyObject {
    /// Allocates what the stage needs for an input of `input` size and returns its output size.
    /// `finalTarget` is the chain's target size when this is the last stage, else nil. Not called when the
    /// chain runs as one round-trip kernel.
    func prepare(io: MetalFrameIO, kernels: FrameChainKernels, input: (Int, Int), finalTarget: (Int, Int)?) throws -> (Int, Int)
    func encode(_ encoder: MTLComputeCommandEncoder, input: MTLTexture) -> MTLTexture
    /// True for a stage that leaves every sample as it is: a chain of only such stages needs no RGB texture.
    var isIdentity: Bool { get }
    /// The last stage may write the output planes itself (the colour parameters are bound at buffer 0),
    /// which spares the chain a target-size RGB texture. False leaves the conversion to the chain.
    func encodeFinal(_ encoder: MTLComputeCommandEncoder, input: MTLTexture, luma: MTLTexture, chroma: MTLTexture) -> Bool
    /// The colour volume of what the stage outputs; the chain writes the frames' HDR10 metadata from it.
    /// A stage that changes the picture's brightness or gamut must declare it.
    var outputColorVolume: FrameChainColorVolume { get }
    /// A per-pixel stage the one round-trip kernel can run on each sample instead of `encode`: a chain of
    /// identity stages and one such stage, at its own size, needs no RGB texture.
    var fusedToneMap: FrameChainToneMapParams? { get }
}

@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
extension FrameChainStage {
    var isIdentity: Bool { false }
    var outputColorVolume: FrameChainColorVolume { .unchanged }
    var fusedToneMap: FrameChainToneMapParams? { nil }
    func encodeFinal(_ encoder: MTLComputeCommandEncoder, input: MTLTexture, luma: MTLTexture, chroma: MTLTexture) -> Bool {
        false
    }
}

/// Hands its input on unchanged. A chain of only this stage is the plain colour round trip.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class PassThroughStage: FrameChainStage {
    var isIdentity: Bool { true }
    func prepare(io: MetalFrameIO, kernels: FrameChainKernels, input: (Int, Int), finalTarget: (Int, Int)?) throws -> (Int, Int) {
        input
    }
    func encode(_ encoder: MTLComputeCommandEncoder, input: MTLTexture) -> MTLTexture { input }
}

/// AE#957: BT.2390 tone mapping from the source's peak to a target peak (`BT2390ToneCurve`), on the PQ-coded
/// RGB of an HDR10 frame. It declares the mapped picture's HDR10 metadata, so the display does not tone map
/// again. Per pixel and without a branch, so its cost does not depend on the picture, and a chain of it and
/// identity stages at its own size runs it inside the one round-trip kernel (`frameChainRoundTrip` with
/// `toneMapsInRoundTrip`).
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class ToneMapStage: FrameChainStage {
    private(set) var curve: BT2390ToneCurve
    private(set) var outputColorVolume: FrameChainColorVolume
    private var params: FrameChainToneMapParams
    private var pipeline: MTLComputePipelineState?
    private var output: MTLTexture?
    private var io: MetalFrameIO?

    /// `source` is the title's HDR10 metadata; the declared volume is that metadata after the curve.
    /// `trim` is the CM2.9 L2 creative trim the FEL-to-HDR10 path selected for this frame (nil: neutral).
    init(curve: BT2390ToneCurve, source: HDR10StaticMetadata, trim: DoviL2TrimShape? = nil) {
        self.curve = curve
        params = FrameChainToneMapParams(curve, trim: trim)
        outputColorVolume = .hdr10(curve.outputMetadata(from: source))
    }

    /// Retargets the stage to a new curve without reallocating anything: the FEL-to-HDR10 path
    /// runs a per-frame L1 peak through one chain rather than rebuilding it per frame. `trim` is the
    /// frame's own CM2.9 L2 trim selection (nil: neutral).
    func update(curve: BT2390ToneCurve, source: HDR10StaticMetadata, trim: DoviL2TrimShape? = nil) {
        self.curve = curve
        params = FrameChainToneMapParams(curve, trim: trim)
        outputColorVolume = .hdr10(curve.outputMetadata(from: source))
    }

    var fusedToneMap: FrameChainToneMapParams? { params }

    /// The params the next `encode` binds; see `FrameChain.setToneMap`. The declared volume stays the one
    /// built at init (a Dolby Vision Profile 5 scene curve never maps above the plan's target).
    func setParams(_ new: FrameChainToneMapParams) { params = new }

    func prepare(io: MetalFrameIO, kernels: FrameChainKernels, input: (Int, Int), finalTarget: (Int, Int)?) throws -> (Int, Int) {
        self.io = io
        pipeline = kernels.toneMap
        output = try FrameChain.texture(io.device, input.0, input.1)
        return input
    }

    func encode(_ encoder: MTLComputeCommandEncoder, input: MTLTexture) -> MTLTexture {
        guard let pipeline, let output, let io else { return input }
        encoder.setBytes(&params, length: MemoryLayout<FrameChainToneMapParams>.size, index: 1)
        FrameChain.dispatch(encoder, pipeline, textures: [input, output], grid: (output.width, output.height), io: io)
        return output
    }
}

/// The line-art scaler (AE#1039, AE#1317): one rung of Anime4K (`LineArtSettings`), its networks from
/// `LineArtNetwork`. With a restore network (modes A and B) it runs the Clamp_Highlights statistics of the
/// input, the restore network on the input, then the upscale network on the restored picture; `.denoise`
/// runs the statistics and the denoising upscale network; `.upscaleOnly` the upscale network alone. The
/// depth-to-space step adds the bilinear picture it built on, clamped to the input's local luma maximum
/// where the mode clamps. As the last stage of a chain whose target is exactly twice its input, that step
/// writes the output planes directly (`frameChainLineArtOutput`): no 2x RGB texture. On an A15, 1080p to
/// 2160p back to back: 8.6 ms for the small upscale alone (13.5 ms through a 2x texture), 15.6 ms with
/// the small restore and the clamp.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class LineArtStage: FrameChainStage {
    /// One pass with its textures resolved: nil in `inputs` is the network's input, bound per frame.
    private struct BoundPass {
        let pipeline: MTLComputePipelineState
        let inputs: [MTLTexture?]
        let output: MTLTexture
    }

    let settings: LineArtSettings
    private var restorePasses: [BoundPass] = []
    private var upscalePasses: [BoundPass] = []
    private var residuals: [MTLTexture] = []
    private var depthToSpace: MTLComputePipelineState?
    private var directOutput: MTLComputePipelineState?
    private var clampStats: (MTLComputePipelineState, MTLComputePipelineState)?
    private var clampApply: MTLComputePipelineState?
    private var restored: MTLTexture?
    private var statsRows: MTLTexture?
    private var stats: MTLTexture?
    private var output: MTLTexture?
    private var clamped: MTLTexture?
    private var io: MetalFrameIO?

    /// True when the stage writes the chain's output itself.
    private(set) var writesOutputDirectly = false

    init(settings: LineArtSettings = LineArtSettings()) {
        self.settings = settings
    }

    func prepare(io: MetalFrameIO, kernels: FrameChainKernels, input: (Int, Int), finalTarget: (Int, Int)?) throws -> (Int, Int) {
        self.io = io
        let device = io.device
        let upscale = try LineArtKernels.shared(settings.upscaleNetwork, device: device)
        guard let d2s = upscale.depthToSpace, [1, 3].contains(upscale.network.residuals.count) else {
            throw FrameChain.Failure("line-art network \(upscale.network.name) has no depth-to-space step")
        }
        let colour = upscale.network.residuals.count == 3
        depthToSpace = d2s
        directOutput = kernels.lineArtOutput(clamps: settings.clampsHighlights, colourResidual: colour)
        // AE#1317: mode A large at 1080p held 17 feature textures of 16.6 MB each. A texture no later pass
        // reads goes back to this pool, and the upscale network takes over what the restore one left, so
        // the same rung now needs 5.
        var pool: [MTLTexture] = []
        if let network = settings.restoreNetwork {
            let restore = try LineArtKernels.shared(network, device: device)
            let r = try FrameChain.texture(device, input.0, input.1)
            restored = r
            restorePasses = try Self.bind(restore, main: r, size: input, device: device, pool: &pool).passes
        }
        let bound = try Self.bind(upscale, main: nil, size: input, device: device, pool: &pool)
        upscalePasses = bound.passes
        residuals = try upscale.network.residuals.map { name in
            guard let t = bound.features[name] else { throw FrameChain.Failure("residual \(name) is never written") }
            return t
        }
        if settings.clampsHighlights {
            clampStats = (kernels.clampStatsRows, kernels.clampStatsColumns)
            clampApply = kernels.clampHighlights
            statsRows = try FrameChain.texture(device, input.0, input.1)
            stats = try FrameChain.texture(device, input.0, input.1)
        }
        writesOutputDirectly = finalTarget.map { $0 == (input.0 * 2, input.1 * 2) } ?? false
        if !writesOutputDirectly {
            output = try FrameChain.texture(device, input.0 * 2, input.1 * 2)
            if settings.clampsHighlights { clamped = try FrameChain.texture(device, input.0 * 2, input.1 * 2) }
        }
        return (input.0 * 2, input.1 * 2)
    }

    /// Resolves every pass's bindings. A pass that writes `MAIN` writes `main` (a restore network's
    /// output). Each feature takes a texture from `pool` or a new one, and gives it back after the last pass
    /// that reads it; residuals stay, the depth-to-space step reads them. The encoder runs its dispatches
    /// in order, so a pass may write a texture an earlier pass only read.
    private static func bind(_ kernels: LineArtKernels, main: MTLTexture?, size: (Int, Int), device: MTLDevice,
                             pool: inout [MTLTexture]) throws -> (passes: [BoundPass], features: [String: MTLTexture]) {
        let passes = kernels.network.passes
        let kept = Set(kernels.network.residuals)
        var lastRead: [String: Int] = [:]
        for (index, pass) in passes.enumerated() {
            for name in pass.inputs where name != "MAIN" { lastRead[name] = index }
        }
        var features: [String: MTLTexture] = [:]
        func texture(_ name: String) throws -> MTLTexture {
            guard let t = features[name] else { throw FrameChain.Failure("texture \(name) is read before it is written") }
            return t
        }
        var bound: [BoundPass] = []
        for (index, (pass, pipeline)) in zip(passes, kernels.passes).enumerated() {
            let inputs = try pass.inputs.map { $0 == "MAIN" ? nil : try texture($0) }
            let output: MTLTexture
            if pass.output == "MAIN" {
                guard let main else { throw FrameChain.Failure("\(pass.kernel) writes the input") }
                output = main
            } else {
                guard features[pass.output] == nil else { throw FrameChain.Failure("\(pass.output) is written twice") }
                output = try pool.popLast() ?? FrameChain.texture(device, size.0, size.1)
                features[pass.output] = output
            }
            bound.append(BoundPass(pipeline: pipeline, inputs: inputs, output: output))
            for name in Set(pass.inputs) where name != "MAIN" && !kept.contains(name) && lastRead[name] == index {
                if let t = features[name] { pool.append(t) }
            }
            if pass.output != "MAIN", lastRead[pass.output] == nil, !kept.contains(pass.output) { pool.append(output) }
        }
        return (bound, features)
    }

    private static func run(_ passes: [BoundPass], main: MTLTexture, _ encoder: MTLComputeCommandEncoder, io: MetalFrameIO) {
        for pass in passes {
            FrameChain.dispatch(encoder, pass.pipeline, textures: pass.inputs.map { $0 ?? main } + [pass.output],
                                grid: (pass.output.width, pass.output.height), io: io)
        }
    }

    /// The statistics where the mode clamps, the restore network where it has one, then the upscale
    /// convolutions; returns the picture the depth-to-space step builds on.
    private func encodeNetworks(_ encoder: MTLComputeCommandEncoder, input: MTLTexture, io: MetalFrameIO) -> MTLTexture {
        let grid = (input.width, input.height)
        if let clampStats, let statsRows, let stats {
            FrameChain.dispatch(encoder, clampStats.0, textures: [input, statsRows], grid: grid, io: io)
            FrameChain.dispatch(encoder, clampStats.1, textures: [statsRows, stats], grid: grid, io: io)
        }
        var base = input
        if let restored {
            Self.run(restorePasses, main: input, encoder, io: io)
            base = restored
        }
        Self.run(upscalePasses, main: base, encoder, io: io)
        return base
    }

    func encode(_ encoder: MTLComputeCommandEncoder, input: MTLTexture) -> MTLTexture {
        guard let depthToSpace, let output, let io else { return input }
        let base = encodeNetworks(encoder, input: input, io: io)
        FrameChain.dispatch(encoder, depthToSpace, textures: [base] + residuals + [output],
                            grid: (output.width, output.height), io: io)
        guard let clampApply, let stats, let clamped else { return output }
        FrameChain.dispatch(encoder, clampApply, textures: [output, stats, clamped], grid: (clamped.width, clamped.height), io: io)
        return clamped
    }

    func encodeFinal(_ encoder: MTLComputeCommandEncoder, input: MTLTexture, luma: MTLTexture, chroma: MTLTexture) -> Bool {
        guard writesOutputDirectly, let directOutput, let io, let first = residuals.first else { return false }
        let base = encodeNetworks(encoder, input: input, io: io)
        // Slots as `frameChainLineArtOutput` declares them; 4 holds the statistics only where the mode
        // clamps, and any texture fills it for a colour residual without them (the kernel leaves it unread).
        var textures = [base, first, luma, chroma]
        if stats != nil || residuals.count == 3 { textures.append(stats ?? base) }
        if residuals.count == 3 { textures += residuals[1...] }
        FrameChain.dispatch(encoder, directOutput, textures: textures, grid: (input.width, input.height), io: io)
        return true
    }
}

/// Layout matches `FrameChainColorParams` in `FrameChainShaderSource`. Sample values are turned into
/// code values (`codeScale`), then into Y' 0...1 and Cb/Cr -0.5...0.5 with the range's offsets.
struct FrameChainColorParams {
    var originX: UInt32
    var originY: UInt32
    var codeScale: Float
    var maxCode: Float
    var yOffset: Float
    var yRange: Float
    var cOffset: Float
    var cRange: Float
    var kr: Float
    var kb: Float
    var sitingX: Float
    var sitingY: Float

    init(tenBit: Bool, videoRange: Bool, matrix: UpscaleMatrix, siting: ChromaSiting, origin: (Int, Int)) {
        originX = UInt32(origin.0)
        originY = UInt32(origin.1)
        // 10-bit planes hold the code in the high bits of 16, so a unorm16 read is code * 64 / 65535.
        codeScale = tenBit ? 65535.0 / 64.0 : 255
        maxCode = tenBit ? 1023 : 255
        let s: Float = tenBit ? 4 : 1
        yOffset = videoRange ? 16 * s : 0
        yRange = videoRange ? 219 * s : maxCode
        cOffset = 128 * s
        cRange = videoRange ? 224 * s : maxCode
        kr = matrix.kr
        kb = matrix.kb
        sitingX = siting.x
        sitingY = siting.y
    }
}

/// The chain's pipelines, compiled once per process and device (`MetalPipelineCache`).
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class FrameChainKernels: @unchecked Sendable {
    let toRGB: MTLComputePipelineState
    let toYCbCr: MTLComputePipelineState
    let roundTrip: MTLComputePipelineState
    let roundTripWide: MTLComputePipelineState
    let roundTripToneMapped: MTLComputePipelineState
    let roundTripWideToneMapped: MTLComputePipelineState
    let toneMap: MTLComputePipelineState
    /// `frameChainLineArtOutput` by its function constants, indexed `clamps * 2 + colourResidual`.
    private let lineArtOutputs: [MTLComputePipelineState]
    let clampStatsRows: MTLComputePipelineState
    let clampStatsColumns: MTLComputePipelineState
    let clampHighlights: MTLComputePipelineState

    private static let cache = MetalPipelineCache<FrameChainKernels>()

    private init(toRGB: MTLComputePipelineState, toYCbCr: MTLComputePipelineState, roundTrip: MTLComputePipelineState,
                 roundTripWide: MTLComputePipelineState, roundTripToneMapped: MTLComputePipelineState,
                 roundTripWideToneMapped: MTLComputePipelineState, toneMap: MTLComputePipelineState,
                 lineArtOutputs: [MTLComputePipelineState], clampStatsRows: MTLComputePipelineState,
                 clampStatsColumns: MTLComputePipelineState, clampHighlights: MTLComputePipelineState) {
        self.lineArtOutputs = lineArtOutputs
        self.clampStatsRows = clampStatsRows
        self.clampStatsColumns = clampStatsColumns
        self.clampHighlights = clampHighlights
        self.toRGB = toRGB
        self.toYCbCr = toYCbCr
        self.roundTrip = roundTrip
        self.roundTripWide = roundTripWide
        self.roundTripToneMapped = roundTripToneMapped
        self.roundTripWideToneMapped = roundTripWideToneMapped
        self.toneMap = toneMap
    }

    /// The line-art stage's direct output kernel: with the highlight clamp, and with one residual per
    /// colour channel (the L networks) instead of one for all three.
    func lineArtOutput(clamps: Bool, colourResidual: Bool) -> MTLComputePipelineState {
        lineArtOutputs[(clamps ? 2 : 0) + (colourResidual ? 1 : 0)]
    }

    /// The device's kernels, compiled on first use; a failed build is kept for a minute and rethrown.
    static func shared(for device: MTLDevice) throws -> FrameChainKernels {
        try cache.resolve(device: device) { try compile(device) }
    }

    private static func compile(_ device: MTLDevice) throws -> FrameChainKernels {
        /// `constants` are bool function constants by index: 0 `clampsHighlights`, 1 `toneMapsInRoundTrip`,
        /// 2 `colourResidual`.
        func pipeline(_ library: MTLLibrary, _ name: String, constants: [Int: Bool] = [:]) throws -> MTLComputePipelineState {
            let function: MTLFunction?
            if !constants.isEmpty {
                let values = MTLFunctionConstantValues()
                for (index, value) in constants {
                    var v = value
                    values.setConstantValue(&v, type: .bool, index: index)
                }
                function = try library.makeFunction(name: name, constantValues: values)
            } else {
                function = library.makeFunction(name: name)
            }
            guard let function else { throw FrameChain.Failure("kernel \(name) missing") }
            return try device.makeComputePipelineState(function: function)
        }
        let chain = try device.makeLibrary(source: FrameChainShaderSource.source, options: nil)
        return FrameChainKernels(
            toRGB: try pipeline(chain, "frameChainToRGB"), toYCbCr: try pipeline(chain, "frameChainToYCbCr"),
            roundTrip: try pipeline(chain, "frameChainRoundTrip", constants: [1: false]),
            roundTripWide: try pipeline(chain, "frameChainRoundTripWide", constants: [1: false]),
            roundTripToneMapped: try pipeline(chain, "frameChainRoundTrip", constants: [1: true]),
            roundTripWideToneMapped: try pipeline(chain, "frameChainRoundTripWide", constants: [1: true]),
            toneMap: try pipeline(chain, "frameChainToneMap"),
            lineArtOutputs: try [(false, false), (false, true), (true, false), (true, true)].map { clamps, colour in
                try pipeline(chain, "frameChainLineArtOutput", constants: [0: clamps, 2: colour])
            },
            clampStatsRows: try pipeline(chain, "frameChainClampStatsRows"),
            clampStatsColumns: try pipeline(chain, "frameChainClampStatsColumns"),
            clampHighlights: try pipeline(chain, "frameChainClampHighlights"))
    }
}

enum FrameChainShaderSource {
    /// The colour parameters, the tone map and the 2x2 block writer: what a kernel needs to write a
    /// bi-planar picture from RGB samples. Shared with `DolbyVisionIPTShaderSource`, which appends it to the
    /// composer's library, so both libraries run one copy. Names here start with `frameChain` or
    /// `chromaSiting`, except `quantize` and `toneMapsInRoundTrip` (function constant 1), which the
    /// composer's source (every name `dovi_`) does not use.
    static let helpers = """
    #include <metal_stdlib>
    using namespace metal;

    \(ChromaSiting.shaderSource)

    struct FrameChainColorParams {
        uint originX; uint originY;
        float codeScale; float maxCode;
        float yOffset; float yRange; float cOffset; float cRange;
        float kr; float kb;
        float sitingX; float sitingY;
    };

    // AE#957: BT2390ToneCurve.map on each PQ-coded component, its spline as one cubic (FrameChainToneMapParams).
    // Both sides of the knee are computed and one is picked, so the cost does not depend on the picture.
    // Below the knee the value comes back unchanged. The optional CM2.9 L2 trim (DoviL2TrimShape, CB1's
    // signed curve) composes after it, on the target's range: trimT is the target peak in PQ, and neutral
    // words (all three 0) skip the whole evaluation.
    struct FrameChainToneMapParams {
        float kneePQ; float xScale; float xOffset; float c0; float c1; float c2; float c3;
        float trimT; float trimS; float trimO; float trimG;
    };
    // The scalar form is the curve; the float3 one applies it to each component, so the two cannot drift. The
    // params come by value so a kernel whose buffer is function-constant guarded can pass a local copy.
    inline float frameChainToneMapScalar(float e, FrameChainToneMapParams t) {
        float x = saturate(fma(e, t.xScale, -t.xOffset));
        float p = fma(fma(fma(t.c3, x, t.c2), x, t.c1), x, t.c0);
        float m = select(p, e, e < t.kneePQ);
        // F(x) = x + x^2(1-x)^2 * (o(1-x) + s*x - 4g*x(1-x)) on the target's range; the trim words are 0
        // on every path without a trim, and the uniform branch keeps those paths at the old cost.
        if (t.trimS == 0.0f && t.trimO == 0.0f && t.trimG == 0.0f) return m;
        float tx = saturate(m / t.trimT);
        float y = 1.0f - tx;
        float u = tx * tx * y * y;
        float v = fma(t.trimO, y, t.trimS * tx) - 4.0f * t.trimG * tx * y;
        return fma(t.trimT, u * v, m);
    }
    inline float3 frameChainToneMap(float3 e, constant FrameChainToneMapParams &t) {
        FrameChainToneMapParams q = t;
        return float3(frameChainToneMapScalar(e.x, q), frameChainToneMapScalar(e.y, q), frameChainToneMapScalar(e.z, q));
    }
    // The largest value the curve gives (its roll-off at x = 1, c0 + c1 + c2 + c3). Params that leave every
    // value as it is (knee above PQ's 1.0, `FrameChainToneMapParams.identity`) have no ceiling below 1.
    inline float frameChainToneMapCeiling(FrameChainToneMapParams t) {
        return t.kneePQ <= 1.0f ? (t.c0 + t.c1 + t.c2 + t.c3) : 1.0f;
    }
    // Set for the round-trip kernels that run a fused tone map; its parameters are at buffer 1. Each mapped
    // sample is rounded to half, as the two passes store it, so both give the same picture.
    constant bool toneMapsInRoundTrip [[function_constant(1)]];

    // The 8x8 Bayer cell the Dolby Vision composer dithers with (dovi_bayer_8x8), holding k/64.
    // Compressive tone mapping quantized to 10 bits bands without dither, so the chain's output
    // is dithered the same way before rounding.
    constant float frameChainBayer8x8[64] = {
         0.0f/64.0f, 32.0f/64.0f,  8.0f/64.0f, 40.0f/64.0f,  2.0f/64.0f, 34.0f/64.0f, 10.0f/64.0f, 42.0f/64.0f,
        48.0f/64.0f, 16.0f/64.0f, 56.0f/64.0f, 24.0f/64.0f, 50.0f/64.0f, 18.0f/64.0f, 58.0f/64.0f, 26.0f/64.0f,
        12.0f/64.0f, 44.0f/64.0f,  4.0f/64.0f, 36.0f/64.0f, 14.0f/64.0f, 46.0f/64.0f,  6.0f/64.0f, 38.0f/64.0f,
        60.0f/64.0f, 28.0f/64.0f, 52.0f/64.0f, 20.0f/64.0f, 62.0f/64.0f, 30.0f/64.0f, 54.0f/64.0f, 22.0f/64.0f,
         3.0f/64.0f, 35.0f/64.0f, 11.0f/64.0f, 43.0f/64.0f,  1.0f/64.0f, 33.0f/64.0f,  9.0f/64.0f, 41.0f/64.0f,
        51.0f/64.0f, 19.0f/64.0f, 59.0f/64.0f, 27.0f/64.0f, 49.0f/64.0f, 17.0f/64.0f, 57.0f/64.0f, 25.0f/64.0f,
        15.0f/64.0f, 47.0f/64.0f,  7.0f/64.0f, 39.0f/64.0f, 13.0f/64.0f, 45.0f/64.0f,  5.0f/64.0f, 37.0f/64.0f,
        63.0f/64.0f, 31.0f/64.0f, 55.0f/64.0f, 23.0f/64.0f, 61.0f/64.0f, 29.0f/64.0f, 53.0f/64.0f, 21.0f/64.0f
    };

    // Ordered dither offset in [0.5/64, 63.5/64]; its mean over the cell is exactly 0.5, the
    // rounding bias an undithered round applies, so dithering redistributes the rounding error
    // over the cell without moving the average level. `phase` translates the cell so components
    // written from the same value do not receive the same pattern; (0,0), (1,0) and (1,1) are
    // mutually odd translations.
    inline float frameChainDither(uint2 pos, uint2 phase) {
        uint dx = (pos.x + phase.x) % 8u;
        uint dy = (pos.y + phase.y) % 8u;
        return frameChainBayer8x8[dy * 8u + dx] + 0.5f / 64.0f;
    }

    inline float quantize(float v, float offset, float range, constant FrameChainColorParams &p,
                          uint2 pos, uint2 phase) {
        return clamp(floor(v * range + offset + frameChainDither(pos, phase)), 0.0, p.maxCode) / p.codeScale;
    }

    // The weight of block sample k in the block's CbCr (chromaSitingWeight), so the output keeps the siting
    // its tag names.
    inline float frameChainChromaWeight(constant FrameChainColorParams &p, uint k) {
        return chromaSitingWeight(float2(p.sitingX, p.sitingY), k);
    }

    // Four RGB samples of one 2x2 block to their Y samples and the block's CbCr.
    inline void frameChainWriteBlock(constant FrameChainColorParams &p, float3 rgb[4], uint2 block,
                                     texture2d<float, access::write> yTex, texture2d<float, access::write> cTex) {
        float3 w = float3(p.kr, 1.0 - p.kr - p.kb, p.kb);
        float3 mean = float3(0.0);
        for (uint k = 0; k < 4; k++) {
            mean += rgb[k] * frameChainChromaWeight(p, k);
            uint2 yPos = block * 2 + uint2(k & 1, k >> 1);
            yTex.write(float4(quantize(dot(rgb[k], w), p.yOffset, p.yRange, p, yPos, uint2(0u, 0u)), 0.0, 0.0, 1.0),
                       yPos);
        }
        float y = dot(mean, w);
        float cb = (mean.b - y) / (2.0 * (1.0 - p.kb));
        float cr = (mean.r - y) / (2.0 * (1.0 - p.kr));
        cTex.write(float4(quantize(cb, p.cOffset, p.cRange, p, block, uint2(1u, 0u)),
                          quantize(cr, p.cOffset, p.cRange, p, block, uint2(1u, 1u)), 0.0, 1.0), block);
    }
    """

    static let source = helpers + "\n" + """
    // The tone map as its own pass over the RGB texture, for a chain that keeps the two passes.
    kernel void frameChainToneMap(constant FrameChainToneMapParams &t [[buffer(1)]],
                                  texture2d<half, access::read> src [[texture(0)]],
                                  texture2d<half, access::write> out [[texture(1)]],
                                  uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= out.get_width() || gid.y >= out.get_height()) { return; }
        out.write(half4(half3(frameChainToneMap(float3(src.read(gid).rgb), t)), 1.0h), gid);
    }

    // The picture region starts at the origin (even). Chroma is sampled at each luma sample from
    // where the buffer's tag puts the chroma samples (ChromaSiting; untagged is left), in input coordinates.
    // Rounded to half, which is what the RGB texture holds.
    inline float2 frameChainChromaPos(constant FrameChainColorParams &p, float2 luma) {
        return chromaSitingSamplePos(luma, float2(p.sitingX, p.sitingY));
    }

    // Catmull-Rom weight of tap `i` (0...3) at fraction `f` from the second texel: cubic
    // convolution with a = -0.5, which passes through the texels at integer positions.
    inline float frameChainCubicWeight(float f, uint i) {
        float f2 = f * f;
        float f3 = f2 * f;
        if (i == 0) { return f2 - 0.5f * f3 - 0.5f * f; }
        if (i == 1) { return 1.5f * f3 - 2.5f * f2 + 1.0f; }
        if (i == 2) { return -1.5f * f3 + 2.0f * f2 + 0.5f * f; }
        return 0.5f * f3 - 0.5f * f2;
    }

    // The chroma plane at `pos` with 4x4 Catmull-Rom taps, clamped at the edges. `pos` is in the
    // sampler's pixel coordinates (texel centres at j + 0.5), the convention `chromaSitingSamplePos`
    // answers in, so the half shift lands an exact siting read on a whole texel. Sharper than the
    // bilinear filter without Lanczos' ringing, so a chroma edge keeps its place through the tone map
    // instead of smearing over the luma samples.
    inline float2 frameChainChromaSample(texture2d<float, access::read> cTex, float2 pos) {
        float2 q = pos - 0.5;
        int2 base = int2(floor(q));
        float2 f = q - float2(base);
        int2 lim = int2(int(cTex.get_width()) - 1, int(cTex.get_height()) - 1);
        float2 acc = float2(0.0);
        for (uint j = 0; j < 4; j++) {
            int y = clamp(base.y - 1 + int(j), 0, lim.y);
            float2 row = float2(0.0);
            for (uint i = 0; i < 4; i++) {
                int x = clamp(base.x - 1 + int(i), 0, lim.x);
                row += cTex.read(uint2(x, y)).rg * frameChainCubicWeight(f.x, i);
            }
            acc += row * frameChainCubicWeight(f.y, j);
        }
        return acc;
    }

    inline half3 frameChainRGB(constant FrameChainColorParams &p, texture2d<float, access::read> yTex,
                               texture2d<float, access::read> cTex, uint2 gid) {
        uint2 origin = uint2(p.originX, p.originY);
        float y = (yTex.read(gid + origin).r * p.codeScale - p.yOffset) / p.yRange;
        float2 c = (frameChainChromaSample(cTex, frameChainChromaPos(p, float2(gid + origin))) * p.codeScale - p.cOffset) / p.cRange;
        float kg = 1.0 - p.kr - p.kb;
        float r = y + 2.0 * (1.0 - p.kr) * c.y;
        float b = y + 2.0 * (1.0 - p.kb) * c.x;
        float g = (y - p.kr * r - p.kb * b) / kg;
        return half3(saturate(float3(r, g, b)));
    }

    kernel void frameChainToRGB(constant FrameChainColorParams &p [[buffer(0)]],
                                texture2d<float, access::read> yTex [[texture(0)]],
                                texture2d<float, access::read> cTex [[texture(1)]],
                                texture2d<half, access::write> outTex [[texture(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) { return; }
        outTex.write(half4(frameChainRGB(p, yTex, cTex, gid), 1.0h), gid);
    }

    // The whole chain when no stage needs the RGB picture and the size stays: frameChainToRGB then
    // frameChainToYCbCr for one 2x2 block, without the RGB texture between them.
    kernel void frameChainRoundTrip(constant FrameChainColorParams &p [[buffer(0)]],
                                    texture2d<float, access::read> yIn [[texture(0)]],
                                    texture2d<float, access::read> cIn [[texture(1)]],
                                    texture2d<float, access::write> yOut [[texture(2)]],
                                    texture2d<float, access::write> cOut [[texture(3)]],
                                    constant FrameChainToneMapParams &t [[buffer(1), function_constant(toneMapsInRoundTrip)]],
                                    uint2 gid [[thread_position_in_grid]]) {
        if (gid.x * 2 >= yOut.get_width() || gid.y * 2 >= yOut.get_height()) { return; }
        float3 rgb[4];
        for (uint k = 0; k < 4; k++) {
            rgb[k] = float3(frameChainRGB(p, yIn, cIn, gid * 2 + uint2(k & 1, k >> 1)));
            if (toneMapsInRoundTrip) { rgb[k] = float3(half3(frameChainToneMap(rgb[k], t))); }
        }
        frameChainWriteBlock(p, rgb, gid, yOut, cOut);
    }

    // One thread per 2x2 output luma block: the chain's last texture sampled bilinearly at the target size,
    // four Y samples and one CbCr from them (frameChainWriteBlock).
    kernel void frameChainToYCbCr(constant FrameChainColorParams &p [[buffer(0)]],
                                  texture2d<float, access::sample> inTex [[texture(0)]],
                                  texture2d<float, access::write> yTex [[texture(1)]],
                                  texture2d<float, access::write> cTex [[texture(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
        uint2 base = gid * 2;
        if (base.x >= yTex.get_width() || base.y >= yTex.get_height()) { return; }
        constexpr sampler bilinear(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 size = float2(yTex.get_width(), yTex.get_height());
        float3 rgb[4];
        for (uint k = 0; k < 4; k++) {
            uint2 pos = base + uint2(k & 1, k >> 1);
            rgb[k] = saturate(inTex.sample(bilinear, (float2(pos) + 0.5) / size).rgb);
        }
        frameChainWriteBlock(p, rgb, gid, yTex, cTex);
    }

    // frameChainRoundTrip for a 4x2 luma block, with luma and the output chroma as 4-sample texels and the
    // colour arithmetic folded into per-thread coefficients; RGB still rounded to half, as the stages see it.
    // On an A12 the arithmetic set this kernel's time, not the memory or the sampler.
    struct FrameChainFolded {
        float ys, yo, cs, co, rCr, gCb, gCr, bCb, cbScale, crScale, rcpCode;
        float3 w;
    };
    inline FrameChainFolded frameChainFold(constant FrameChainColorParams &p) {
        FrameChainFolded k;
        k.ys = p.codeScale / p.yRange; k.yo = p.yOffset / p.yRange;
        k.cs = p.codeScale / p.cRange; k.co = p.cOffset / p.cRange;
        float kg = 1.0 - p.kr - p.kb;
        k.rCr = 2.0 * (1.0 - p.kr); k.bCb = 2.0 * (1.0 - p.kb);
        k.gCb = p.kb * k.bCb / kg; k.gCr = p.kr * k.rCr / kg;
        k.cbScale = 1.0 / k.bCb; k.crScale = 1.0 / k.rCr;
        k.rcpCode = 1.0 / p.codeScale;
        k.w = float3(p.kr, kg, p.kb);
        return k;
    }
    inline float3 frameChainFoldedRGB(thread const FrameChainFolded &k, float yRaw, float2 cRaw) {
        float y = yRaw * k.ys - k.yo;
        float2 c = cRaw * k.cs - k.co;
        return float3(half3(saturate(float3(y + k.rCr * c.y, y - k.gCb * c.x - k.gCr * c.y, y + k.bCb * c.x))));
    }
    inline float frameChainFoldedQuantize(thread const FrameChainFolded &k, constant FrameChainColorParams &p,
                                          float v, float range, float offset, uint2 pos, uint2 phase) {
        return clamp(floor(v * range + offset + frameChainDither(pos, phase)), 0.0, p.maxCode) * k.rcpCode;
    }
    kernel void frameChainRoundTripWide(constant FrameChainColorParams &p [[buffer(0)]],
                                        texture2d<float, access::read> yIn4 [[texture(0)]],
                                        texture2d<float, access::read> cIn [[texture(1)]],
                                        texture2d<float, access::write> yOut4 [[texture(2)]],
                                        texture2d<float, access::write> cOut2 [[texture(3)]],
                                        constant FrameChainToneMapParams &t [[buffer(1), function_constant(toneMapsInRoundTrip)]],
                                        uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= yOut4.get_width() || gid.y * 2 >= yOut4.get_height()) { return; }
        FrameChainFolded k = frameChainFold(p);
        uint2 inBase = uint2(gid.x + p.originX / 4, gid.y * 2 + p.originY);
        float4 row0 = yIn4.read(inBase), row1 = yIn4.read(inBase + uint2(0, 1));
        float2 c0 = frameChainChromaPos(p, float2(gid.x * 4 + p.originX, gid.y * 2 + p.originY));
        float3 s[8];
        for (uint i = 0; i < 4; i++) {
            s[i] = frameChainFoldedRGB(k, row0[i], frameChainChromaSample(cIn, c0 + float2(i, 0) * 0.5));
            s[i + 4] = frameChainFoldedRGB(k, row1[i], frameChainChromaSample(cIn, c0 + float2(i, 1) * 0.5));
        }
        if (toneMapsInRoundTrip) {
            for (uint i = 0; i < 8; i++) { s[i] = float3(half3(frameChainToneMap(s[i], t))); }
        }
        float4 out0, out1;
        for (uint i = 0; i < 4; i++) {
            out0[i] = frameChainFoldedQuantize(k, p, dot(s[i], k.w), p.yRange, p.yOffset,
                                               uint2(gid.x * 4 + i, gid.y * 2), uint2(0u, 0u));
            out1[i] = frameChainFoldedQuantize(k, p, dot(s[i + 4], k.w), p.yRange, p.yOffset,
                                               uint2(gid.x * 4 + i, gid.y * 2 + 1), uint2(0u, 0u));
        }
        yOut4.write(out0, uint2(gid.x, gid.y * 2));
        yOut4.write(out1, uint2(gid.x, gid.y * 2 + 1));
        float4 chroma;
        for (uint b = 0; b < 2; b++) {
            float3 mean = s[b * 2] * frameChainChromaWeight(p, 0) + s[b * 2 + 1] * frameChainChromaWeight(p, 1)
                + s[b * 2 + 4] * frameChainChromaWeight(p, 2) + s[b * 2 + 5] * frameChainChromaWeight(p, 3);
            float y = dot(mean, k.w);
            // The chroma plane's own row (one per thread), the position the narrow kernel dithers at.
            uint2 cPos = uint2(gid.x * 2 + b, gid.y);
            chroma[b * 2] = frameChainFoldedQuantize(k, p, (mean.b - y) * k.cbScale, p.cRange, p.cOffset,
                                                     cPos, uint2(1u, 0u));
            chroma[b * 2 + 1] = frameChainFoldedQuantize(k, p, (mean.r - y) * k.crScale, p.cRange, p.cOffset,
                                                         cPos, uint2(1u, 1u));
        }
        cOut2.write(chroma, gid);
    }

    // Anime4K's Clamp_Highlights: the luma maximum over 5 samples, along rows then columns, at the source
    // size. The picture after the networks is clamped to it, which stops their overshoot at bright edges.
    constant float3 clampLumaWeights = float3(0.299, 0.587, 0.114);
    kernel void frameChainClampStatsRows(texture2d<half, access::read> src [[texture(0)]],
                                         texture2d<half, access::write> out [[texture(1)]],
                                         uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= out.get_width() || gid.y >= out.get_height()) { return; }
        float m = 0.0;
        int w = int(src.get_width()) - 1;
        for (int i = -2; i <= 2; i++) {
            m = max(m, dot(float3(src.read(uint2(clamp(int(gid.x) + i, 0, w), gid.y)).rgb), clampLumaWeights));
        }
        out.write(half4(m), gid);
    }
    kernel void frameChainClampStatsColumns(texture2d<half, access::read> src [[texture(0)]],
                                            texture2d<half, access::write> out [[texture(1)]],
                                            uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= out.get_width() || gid.y >= out.get_height()) { return; }
        float m = 0.0;
        int h = int(src.get_height()) - 1;
        for (int i = -2; i <= 2; i++) {
            m = max(m, float(src.read(uint2(gid.x, clamp(int(gid.y) + i, 0, h))).r));
        }
        out.write(half4(m), gid);
    }
    inline float3 clampHighlight(float3 rgb, float maximum) {
        float l = dot(rgb, clampLumaWeights);
        return rgb - (l - min(l, maximum));
    }
    // The clamp for a 2x picture the chain resamples afterwards.
    kernel void frameChainClampHighlights(texture2d<half, access::read> src [[texture(0)]],
                                          texture2d<half, access::sample> stats [[texture(1)]],
                                          texture2d<half, access::write> out [[texture(2)]],
                                          uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= out.get_width() || gid.y >= out.get_height()) { return; }
        constexpr sampler bilinear(coord::normalized, address::clamp_to_edge, filter::linear);
        float m = float(stats.sample(bilinear, (float2(gid) + 0.5) / float2(out.get_width(), out.get_height())).r);
        out.write(half4(half3(clampHighlight(float3(src.read(gid).rgb), m)), 1.0h), gid);
    }

    constant bool clampsHighlights [[function_constant(0)]];
    constant bool colourResidual [[function_constant(2)]];

    // The line-art stage's depth-to-space step written straight to the output planes, for a target exactly
    // twice the source: one thread per source sample X writes its 2x2 output block. Each output sample is
    // the bilinear source at its centre (a quarter sample from X) plus its residual channel, as
    // the network's depth-to-space kernel computes it, clamped to the highlight statistics when that variant
    // is built. The L networks end in one residual texture per colour channel (colourResidual).
    kernel void frameChainLineArtOutput(constant FrameChainColorParams &p [[buffer(0)]],
                                        texture2d<half, access::read> rgbTex [[texture(0)]],
                                        texture2d<half, access::read> residual [[texture(1)]],
                                        texture2d<float, access::write> yTex [[texture(2)]],
                                        texture2d<float, access::write> cTex [[texture(3)]],
                                        texture2d<half, access::sample> stats [[texture(4), function_constant(clampsHighlights)]],
                                        texture2d<half, access::read> residualG [[texture(5), function_constant(colourResidual)]],
                                        texture2d<half, access::read> residualB [[texture(6), function_constant(colourResidual)]],
                                        uint2 gid [[thread_position_in_grid]]) {
        constexpr sampler bilinear(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 outSize = float2(rgbTex.get_width() * 2, rgbTex.get_height() * 2);
        if (gid.x >= rgbTex.get_width() || gid.y >= rgbTex.get_height()) { return; }
        int2 lim = int2(rgbTex.get_width() - 1, rgbTex.get_height() - 1);
        float3 n[9];
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                n[(j + 1) * 3 + (i + 1)] = float3(rgbTex.read(uint2(clamp(int2(gid) + int2(i, j), int2(0), lim))).rgb);
            }
        }
        half4 r = residual.read(gid);
        half4 rg = r, rb = r;
        if (colourResidual) { rg = residualG.read(gid); rb = residualB.read(gid); }
        float3 w = float3(p.kr, 1.0 - p.kr - p.kb, p.kb);
        float3 sum = float3(0.0);
        for (uint k = 0; k < 4; k++) {
            uint i = k & 1, j = k >> 1;
            uint sx = i == 0 ? 0 : 2, sy = j == 0 ? 0 : 2;
            float3 a = n[4] * 0.75 + n[3 + sx] * 0.25;
            float3 b = n[sy * 3 + 1] * 0.75 + n[sy * 3 + sx] * 0.25;
            float3 rgb = a * 0.75 + b * 0.25 + float3(float(r[k]), float(rg[k]), float(rb[k]));
            if (clampsHighlights) {
                float2 uv = (float2(gid * 2 + uint2(i, j)) + 0.5) / outSize;
                rgb = clampHighlight(rgb, float(stats.sample(bilinear, uv).r));
            }
            rgb = saturate(rgb);
            sum += rgb * frameChainChromaWeight(p, k);
            uint2 yPos = gid * 2 + uint2(i, j);
            yTex.write(float4(quantize(dot(rgb, w), p.yOffset, p.yRange, p, yPos, uint2(0u, 0u)), 0.0, 0.0, 1.0),
                       yPos);
        }
        float3 rgb = sum;
        float y = dot(rgb, w);
        float cb = (rgb.b - y) / (2.0 * (1.0 - p.kb));
        float cr = (rgb.r - y) / (2.0 * (1.0 - p.kr));
        cTex.write(float4(quantize(cb, p.cOffset, p.cRange, p, gid, uint2(1u, 0u)),
                          quantize(cr, p.cOffset, p.cRange, p, gid, uint2(1u, 1u)), 0.0, 1.0), gid);
    }
    """
}
#endif
