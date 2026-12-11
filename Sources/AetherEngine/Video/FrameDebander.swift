// The Metal stage is not built for the simulator (as the other frame stages).
#if !targetEnvironment(simulator)
import Foundation
import CoreMedia
import CoreVideo
import Metal

/// The per-frame deband stage: libplacebo's `pl_shader_deband` at its default parameters, run on the
/// decoded 8-bit 4:2:0 planes (or, for an HDR plan, the 10-bit 4:2:0 planes of an HDR10 source) before any
/// colour conversion, tone mapping or scaling. The luma plane runs at its size
/// and the CbCr plane at its own (half) size with the same radius in its own samples, as libplacebo does
/// when it debands the planes of a frame (`plane_deband` in `src/renderer.c` passes the same parameters
/// to every plane). The output has the input's pixel format and size, so the upscale stage after it, or
/// the renderer, takes it as it would the decoder's frame.
///
/// Playback runs it through a `PipelinedFrameStage` (`begin`), two frames on the GPU at once. A frame the
/// stage cannot take (another pixel format, or for an HDR plan a frame that is not PQ) passes through,
/// logged once. Three failures in a row, or a
/// sustained overrun of the frame budget measured in GPU time, switch the stage off for the session,
/// logged once; every later frame passes through.
///
/// The overrun rule reads the GPU time of the stage's own command buffer, not the time the frame held the
/// decoder's thread: when an upscale stage runs after this one, its back-pressure shows up as hold time
/// here, and that is not this stage being slow.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class FrameDebander: @unchecked Sendable {

    struct Failure: GPUStageFailure, CustomStringConvertible {
        let description: String
        let underlying: Error?
        init(_ description: String, underlying: Error? = nil) {
            self.description = description
            self.underlying = underlying
        }
    }

    struct Stats: Equatable, Sendable {
        var framesProcessed = 0
        var failures = 0
        var meanGpuMs = 0.0
        var maxGpuMs = 0.0
    }

    enum Event: Sendable {
        case disabled(reason: String, stats: Stats)
    }

    /// The upscaler's budget rules, for the same reasons (the GPU clock follows the load).
    static let budgetWindow = FrameUpscaler.budgetWindow
    static let budgetFraction = FrameUpscaler.budgetFraction
    static let maxConsecutiveFailures = FrameUpscaler.maxConsecutiveFailures
    /// The grain amplitude of an HDR plan, in the shader's 0...1 sample domain: one third of the SDR
    /// default (`DebandReference.grain`), because libplacebo's grain is tuned for SDR and the same
    /// amplitude is much more visible in PQ. A first guess, to be tuned on device.
    static let hdrGrain = DebandReference.hdrGrain
    /// Timing lines logged, one per budget window.
    static let timingLines = 10

    let plan: DebandPlan

    var onEvent: (@Sendable (Event) -> Void)? {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _onEvent }
        set { stateLock.lock(); _onEvent = newValue; stateLock.unlock() }
    }

    /// Why the stage switched itself off, nil while it runs.
    var disabledReason: String? { stateLock.lock(); defer { stateLock.unlock() }; return _disabledReason }

    var stats: Stats { stateLock.lock(); defer { stateLock.unlock() }; return _stats }

    private let stateLock = NSLock()
    private var _onEvent: (@Sendable (Event) -> Void)?
    private var _disabledReason: String?
    private var _stats = Stats()

    private let processLock = NSLock()
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private let io: MetalFrameIO?
    private let configuredInterval: Double
    private var frameInterval: Double
    private var recentPTS: [Double] = []
    private var kernels: DebandKernels?
    private var kernelFailure: Error?
    private var outputPool: (key: PoolKey, pool: CVPixelBufferPool)?
    /// The per-frame seed word of the generator (libplacebo's `index`), so the grain moves from frame to frame.
    private var frameIndex: UInt32 = 0
    private var isDisabled = false
    private var consecutiveFailures = 0
    private var recentHoldMs: [Double] = []
    private var recentGpuMs: [Double] = []
    private var totalGpuMs = 0.0
    private var timingLinesLogged = 0
    private var lastPassThroughNote: String?
    private var backgroundRefusalNoted = false
    private var _forcedCommandBufferError: Error?

    private struct PoolKey: Equatable {
        var format: OSType
        var width: Int
        var height: Int
    }

    /// Test seam: stands in for the command buffer's error on every frame that completes while set.
    var forcedCommandBufferError: Error? {
        get { processLock.lock(); defer { processLock.unlock() }; return _forcedCommandBufferError }
        set { processLock.lock(); _forcedCommandBufferError = newValue; processLock.unlock() }
    }

    init(plan: DebandPlan, frameInterval: Double, device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        self.plan = plan
        self.device = device
        queue = device?.makeCommandQueue()
        io = device.flatMap { MetalFrameIO(device: $0) }
        configuredInterval = frameInterval
        self.frameInterval = frameInterval
    }

    /// What an SDR plan takes.
    static let supportedFormats: Set<OSType> = [
        kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    ]

    /// What an HDR plan takes: the 10-bit planes of HDR10, 10 bits in the top of each 16-bit sample.
    static let supportedHDRFormats: Set<OSType> = [
        kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
    ]

    /// One frame start to finish on the calling thread, nil whenever the caller should deliver the
    /// original frame. The tests use it; playback goes through `begin` and a `PipelinedFrameStage`.
    func process(_ input: CVPixelBuffer, pts: CMTime) -> CVPixelBuffer? {
        let start = DispatchTime.now().uptimeNanoseconds
        switch begin(input, pts: pts) {
        case .passThrough, .later, .drop: return nil
        case let .ready(output): return output
        case let .gpu(work, complete):
            work.commandBuffer.commit()
            work.commandBuffer.waitUntilCompleted()
            return complete(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }
    }

    /// Encodes the frame's GPU work and returns it uncommitted. The completion records the frame (timing,
    /// failures) with the time the frame held the caller's thread.
    func begin(_ input: CVPixelBuffer, pts: CMTime) -> PipelinedFrameStage.Begun {
        processLock.lock()
        defer { processLock.unlock() }
        guard !isDisabled else { return .passThrough }
        trackFrameInterval(pts)
        let format = CVPixelBufferGetPixelFormatType(input)
        let transfer = CVBufferCopyAttachment(input, kCVImageBufferTransferFunctionKey, nil) as? String
        if plan.hdr {
            guard Self.supportedHDRFormats.contains(format) else {
                notePassThrough("pixel format \(format) is not 10-bit 4:2:0")
                return .passThrough
            }
            // Only PQ: the grain and the threshold mean something for PQ code values alone.
            guard transfer == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String else {
                notePassThrough("the frame is not PQ")
                return .passThrough
            }
        } else {
            guard Self.supportedFormats.contains(format) else {
                notePassThrough("pixel format \(format) is not 8-bit 4:2:0")
                return .passThrough
            }
            // The decision keeps HDR out already; a frame that says otherwise is never debanded (tone mapping
            // and the grain would disagree about what the sample values mean).
            if transfer == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String
                || transfer == kCVImageBufferTransferFunction_ITU_R_2100_HLG as String {
                notePassThrough("the frame is HDR")
                return .passThrough
            }
        }
        guard let device, let queue, let io else {
            disable(reason: "no Metal device")
            return .passThrough
        }
        do {
            let kernels = try builtKernels(device)
            frameIndex &+= 1
            let (output, work) = try encode(input, format: format, kernels: kernels, queue: queue, io: io)
            lastPassThroughNote = nil
            let delivered = UncheckedSendable(output)
            return .gpu(work) { [weak self] holdMs in
                self?.complete(work, output: delivered.value, holdMs: holdMs)
            }
        } catch {
            recordFailure(error)
            return .passThrough
        }
    }

    /// Compiles the kernels on `queue` (a cached build is reused by `begin`), then calls `ready`, so a stage
    /// turned on in the middle of playback does not compile them on the decoder's thread. A build that fails
    /// calls `ready` too: `begin` then meets the same failure, which counts it and switches the stage off.
    func warmUp(on queue: DispatchQueue, ready: @escaping @Sendable () -> Void) {
        let boxed = UncheckedSendable(device)
        queue.async {
            if let device = boxed.value { _ = try? DebandKernels.shared(for: device) }
            ready()
        }
    }

    private func builtKernels(_ device: MTLDevice) throws -> DebandKernels {
        if let kernels { return kernels }
        if let kernelFailure { throw kernelFailure }
        do {
            let built = try DebandKernels.shared(for: device)
            kernels = built
            return built
        } catch {
            // A build that failed fails every frame; the failure counter then switches the stage off.
            kernelFailure = error
            throw error
        }
    }

    private func encode(_ input: CVPixelBuffer, format: OSType, kernels: DebandKernels, queue: MTLCommandQueue,
                        io: MetalFrameIO) throws -> (CVPixelBuffer, EncodedGPUWork) {
        // Only on the encoding thread; a texture an earlier frame still uses stays alive in its lease.
        io.flush()
        let width = CVPixelBufferGetWidth(input), height = CVPixelBufferGetHeight(input)
        let output = try makeOutput(format: format, width: width, height: height)
        let lease = io.lease()
        func texture(_ buffer: CVPixelBuffer, _ plane: Int, _ pixelFormat: MTLPixelFormat) throws -> MTLTexture {
            guard let t = io.texture(buffer, plane: plane, format: pixelFormat, in: lease)
            else { throw Failure("no Metal texture for plane \(plane)") }
            return t
        }
        // 10-bit planes sit in the top of 16-bit words, so they read as 16-bit unorm; the kernels see
        // 0...1 either way.
        let tenBit = Self.supportedHDRFormats.contains(format)
        let lumaFormat: MTLPixelFormat = tenBit ? .r16Unorm : .r8Unorm
        let chromaFormat: MTLPixelFormat = tenBit ? .rg16Unorm : .rg8Unorm
        let iy = try texture(input, 0, lumaFormat), ic = try texture(input, 1, chromaFormat)
        let oy = try texture(output, 0, lumaFormat), oc = try texture(output, 1, chromaFormat)
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw Failure("no command buffer")
        }
        let fullRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        let neutralLuma: Float
        switch (tenBit, fullRange) {
        case (false, false): neutralLuma = DebandReference.neutralVideoRangeLuma
        case (false, true): neutralLuma = DebandReference.neutralFullRangeLuma
        case (true, false): neutralLuma = DebandReference.neutralVideoRangeLuma10
        case (true, true): neutralLuma = DebandReference.neutralFullRangeLuma10
        }
        let neutralChroma = tenBit ? DebandReference.neutralChroma10 : DebandReference.neutralChroma
        let grain = plan.hdr ? Self.hdrGrain : DebandReference.grain
        var luma = DebandParams(width: UInt32(iy.width), height: UInt32(iy.height), frame: frameIndex,
                                neutral: neutralLuma, grain: grain)
        var chroma = DebandParams(width: UInt32(ic.width), height: UInt32(ic.height), frame: frameIndex,
                                  neutral: neutralChroma, grain: grain)
        dispatch(enc, kernels.luma, &luma, from: iy, to: oy, io: io)
        dispatch(enc, kernels.chroma, &chroma, from: ic, to: oc, io: io)
        enc.endEncoding()
        FrameChainOutputAttachments.carryAll(from: input, to: output)
        return (output, EncodedGPUWork(commandBuffer: cb, textures: lease) { status, error in
            Failure("command buffer \(status.rawValue): \(error.map { "\($0)" } ?? "no error")", underlying: error)
        })
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState,
                          _ params: inout DebandParams, from source: MTLTexture, to destination: MTLTexture,
                          io: MetalFrameIO) {
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(source, index: 0)
        encoder.setTexture(destination, index: 1)
        encoder.setBytes(&params, length: MemoryLayout<DebandParams>.size, index: 0)
        io.dispatch(encoder, grid: (Int(params.width), Int(params.height)), threadgroup: DebandKernels.threads)
    }

    private func makeOutput(format: OSType, width: Int, height: Int) throws -> CVPixelBuffer {
        let key = PoolKey(format: format, width: width, height: height)
        if outputPool?.key != key {
            outputPool = (key, try makePool(width: width, height: height, format: format))
        }
        return try pooledBuffer(outputPool!.pool)
    }

    private func trackFrameInterval(_ pts: CMTime) {
        guard pts.isNumeric else { return }
        recentPTS = FrameUpscaler.recentPTS(recentPTS, adding: pts.seconds)
        frameInterval = FrameUpscaler.liveInterval(deltas: FrameUpscaler.framePeriods(recentPTS),
                                                   configured: configuredInterval)
    }

    private func complete(_ work: EncodedGPUWork, output: CVPixelBuffer, holdMs: Double) -> CVPixelBuffer? {
        processLock.lock()
        defer { processLock.unlock() }
        let gpuMs: Double
        do {
            gpuMs = try work.finish(forcedError: _forcedCommandBufferError)
        } catch {
            if !isDisabled { recordFailure(error) }
            return nil
        }
        if !isDisabled { recordSuccess(holdMs: holdMs, gpuMs: gpuMs) }
        return output
    }

    private func recordSuccess(holdMs: Double, gpuMs: Double) {
        consecutiveFailures = 0
        totalGpuMs += gpuMs
        recentHoldMs.append(holdMs)
        recentGpuMs.append(gpuMs)
        if recentGpuMs.count > Self.budgetWindow {
            recentHoldMs.removeFirst()
            recentGpuMs.removeFirst()
        }
        stateLock.lock()
        _stats.framesProcessed += 1
        _stats.meanGpuMs = totalGpuMs / Double(_stats.framesProcessed)
        _stats.maxGpuMs = max(_stats.maxGpuMs, gpuMs)
        let frames = _stats.framesProcessed
        stateLock.unlock()

        let gpuMean = recentGpuMs.reduce(0, +) / Double(recentGpuMs.count)
        let holdMean = recentHoldMs.reduce(0, +) / Double(recentHoldMs.count)
        if frames % Self.budgetWindow == 0, timingLinesLogged < Self.timingLines {
            timingLinesLogged += 1
            EngineLog.emit(String(format: "[Deband] timing: %.2f ms mean per frame (GPU %.2f ms) over %d frames at %.1f ms interval",
                                  holdMean, gpuMean, recentGpuMs.count, frameInterval * 1000), category: .swPlayback)
        }
        let budgetMs = Self.budgetFraction * frameInterval * 1000
        if recentGpuMs.count == Self.budgetWindow, gpuMean > budgetMs {
            disable(reason: String(format: "over budget, %.2f ms of GPU per frame over %d frames against %.2f ms",
                                   gpuMean, Self.budgetWindow, budgetMs))
        }
    }

    private func recordFailure(_ error: Error) {
        // iOS refuses GPU work in the background: not a fault of the stage, so it is not counted.
        if EncodedGPUWork.isBackgroundRefusal(error) {
            if !backgroundRefusalNoted {
                backgroundRefusalNoted = true
                EngineLog.emit("[Deband] GPU work not permitted in the background, passing frames through",
                               category: .swPlayback)
            }
            return
        }
        consecutiveFailures += 1
        stateLock.lock()
        _stats.failures += 1
        stateLock.unlock()
        if consecutiveFailures >= Self.maxConsecutiveFailures {
            disable(reason: "\(consecutiveFailures) consecutive failures, last: \(error)")
        }
    }

    private func notePassThrough(_ note: String) {
        guard note != lastPassThroughNote else { return }
        lastPassThroughNote = note
        EngineLog.emit("[Deband] passing frames through: \(note)", category: .swPlayback)
    }

    private func disable(reason: String) {
        guard !isDisabled else { return }
        isDisabled = true
        kernels = nil
        stateLock.lock()
        _disabledReason = reason
        let stats = _stats
        let handler = _onEvent
        stateLock.unlock()
        EngineLog.emit(String(format: "[Deband] disabled: %@ (frames %d, failures %d, mean GPU %.2f ms, max GPU %.2f ms)",
                              reason, stats.framesProcessed, stats.failures, stats.meanGpuMs, stats.maxGpuMs),
                       category: .swPlayback)
        handler?(.disabled(reason: reason, stats: stats))
    }
}

/// Layout matches `DebandParams` in `DebandShaderSource`: the plane's size in samples, the frame's seed
/// word, the plane's neutral value (where grain is not added) and the grain amplitude.
struct DebandParams {
    var width: UInt32
    var height: UInt32
    var frame: UInt32
    var neutral: Float
    var grain: Float
}

/// The two kernels (luma, CbCr), compiled once per process and device.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class DebandKernels: @unchecked Sendable {
    let luma: MTLComputePipelineState
    let chroma: MTLComputePipelineState

    static let threads = MTLSize(width: 32, height: 8, depth: 1)

    private static let cache = MetalPipelineCache<DebandKernels>()

    private init(luma: MTLComputePipelineState, chroma: MTLComputePipelineState) {
        self.luma = luma
        self.chroma = chroma
    }

    static func shared(for device: MTLDevice) throws -> DebandKernels {
        try cache.resolve(device: device) {
            let library = try device.makeLibrary(source: DebandShaderSource.source, options: nil)
            guard let luma = library.makeFunction(name: "debandLuma"),
                  let chroma = library.makeFunction(name: "debandChroma")
            else { throw FrameDebander.Failure("deband kernels missing") }
            let pipelines = (try device.makeComputePipelineState(function: luma),
                             try device.makeComputePipelineState(function: chroma))
            let needed = threads.width * threads.height
            guard pipelines.0.maxTotalThreadsPerThreadgroup >= needed,
                  pipelines.1.maxTotalThreadsPerThreadgroup >= needed
            else { throw FrameDebander.Failure("deband kernels take fewer than \(needed) threads per group") }
            return DebandKernels(luma: pipelines.0, chroma: pipelines.1)
        }
    }
}

/// libplacebo's `pl_shader_deband` and `sh_prng` as Metal compute kernels (LGPL-2.1, libplacebo master at
/// bd819969bc5de677e9ed01bba984d8799a7ea04e: `src/shaders/sampling.c`, `src/shaders.c`). Defaults from
/// `PL_DEBAND_DEFAULTS`: 1 iteration, threshold 3.0, radius 16.0, grain 4.0; the shader divides threshold
/// and grain by 1000 and by the sample scale, which is 1 for an 8-bit unorm texture (and for the 16-bit unorm planes of HDR10,
/// which read as 0...1 too; the grain amplitude comes per plane in `DebandParams`). `DebandReference` is
/// the same arithmetic on the CPU.
///
/// Each thread is one sample of one plane, so luma runs at its size and CbCr (two lanes, one texture) at
/// its own. The generator is seeded per sample and per frame, as libplacebo's temporal `sh_prng`:
/// (x, y, frame). Neighbours are read with nearest sampling, clamped at the edges.
enum DebandShaderSource {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct DebandParams { uint width; uint height; uint frame; float neutral; float grain; };

    // PL_DEBAND_DEFAULTS, with the 1/1000 that pl_shader_deband applies at scale 1. The grain (default 4.0,
    // 4.0 / 3 for an HDR plan) comes in DebandParams.
    constant int   kIterations = 1;
    constant float kRadius     = 16.0f;
    constant float kThreshold  = 3.0f / 1000.0f;

    // sh_prng: pcg3d, the result made from the 24 high bits so it stays below 1.0.
    inline float3 debandRand(thread uint3 &s) {
        s = 1664525u * s + uint3(1013904223u);
        s.x += s.y * s.z;
        s.y += s.z * s.x;
        s.z += s.x * s.y;
        s ^= s >> uint3(16u);
        s.x += s.y * s.z;
        s.y += s.z * s.x;
        s.z += s.x * s.y;
        return float3(s >> uint3(8u)) * (1.0f / 16777216.0f);
    }

    // One lane per channel the plane has: float for luma, float2 for CbCr.
    template <typename T> inline T channels(float4 v);
    template <> inline float channels<float>(float4 v) { return v.x; }
    template <> inline float2 channels<float2>(float4 v) { return v.xy; }
    template <typename T> inline T lanes(float3 v);
    template <> inline float lanes<float>(float3 v) { return v.x; }
    template <> inline float2 lanes<float2>(float3 v) { return v.xy; }
    inline float4 widen(float v) { return float4(v, 0, 0, 0); }
    inline float4 widen(float2 v) { return float4(v, 0, 0); }

    // GET(X, Y): the sample at the pixel centre plus (X, Y) samples, nearest, edges clamped.
    template <typename T>
    inline T debandGet(texture2d<float, access::read> src, constant DebandParams &p, uint2 gid, float2 offset) {
        float2 position = floor(float2(gid) + 0.5f + offset);
        int2 maxCoord = int2(int(p.width) - 1, int(p.height) - 1);
        int2 coord = clamp(int2(position), int2(0), maxCoord);
        return channels<T>(src.read(uint2(coord)));
    }

    template <typename T>
    inline T debandPlane(texture2d<float, access::read> src, constant DebandParams &p, uint2 gid) {
        uint3 state = uint3(gid.x, gid.y, p.frame);
        T res = channels<T>(src.read(gid));
        for (int i = 1; i <= kIterations; i++) {
            // A random angle and distance, then the average of four samples a quarter turn apart.
            float3 r = debandRand(state);
            float2 d = r.xy * float2(float(i) * kRadius, 6.28318530717958647692f);
            d = d.x * float2(cos(d.y), sin(d.y));
            T avg = T(0.0f);
            avg += debandGet<T>(src, p, gid, float2(+d.x, +d.y));
            avg += debandGet<T>(src, p, gid, float2(-d.x, +d.y));
            avg += debandGet<T>(src, p, gid, float2(-d.x, -d.y));
            avg += debandGet<T>(src, p, gid, float2(+d.x, -d.y));
            avg *= 0.25f;
            // Keep the average where it is within the threshold of the pixel, else the pixel.
            T diff = abs(res - avg);
            T bound = T(kThreshold / float(i));
            res = select(avg, res, diff > bound);
        }
        // Grain, not added near the plane's neutral value.
        T strength = min(abs(res - T(p.neutral)), T(p.grain));
        res += strength * (lanes<T>(debandRand(state)) - T(0.5f));
        return res;
    }

    kernel void debandLuma(constant DebandParams &p [[buffer(0)]],
                           texture2d<float, access::read> src [[texture(0)]],
                           texture2d<float, access::write> dst [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= p.width || gid.y >= p.height) { return; }
        dst.write(widen(debandPlane<float>(src, p, gid)), gid);
    }

    kernel void debandChroma(constant DebandParams &p [[buffer(0)]],
                             texture2d<float, access::read> src [[texture(0)]],
                             texture2d<float, access::write> dst [[texture(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
        if (gid.x >= p.width || gid.y >= p.height) { return; }
        dst.write(widen(debandPlane<float2>(src, p, gid)), gid);
    }
    """
}
#endif
