// The frame chain is not built for the simulator.
#if !targetEnvironment(simulator)
import Foundation
import CoreMedia
import CoreVideo
import Metal

/// The per-frame picture processing stage (#957): a `FrameChain` with one `ToneMapStage`, which the chain
/// fuses into its one-kernel round trip. Playback runs it through a `PipelinedFrameStage` (`begin`), two
/// frames on the GPU at once; `process` is the same frame start to finish on the calling thread, nil
/// whenever the caller should deliver the original frame.
///
/// A Dolby Vision Profile 5 plan (`plan.ipt`) swaps the chain's YCbCr to RGB kernel for the IPT input
/// (`DolbyVisionIPTInput`), which reads each frame's own RPU parameters, and runs `ToneMapStage` after it
/// when the plan has a curve (a plain pass-through otherwise). Such a frame carries no usable PQ tag or
/// metadata, so the plan's declaration stands in for both, HDR10+ never applies, and a frame without
/// parameters is dropped, not delivered as the original (a Profile 5 picture is no picture to show as it is). Every
/// path that passes a frame through for another plan (a failure, the stage switched off, a frame it cannot
/// take) drops it for this one; the failure and overrun status is reported as before.
///
/// A plan that measures the scene peak (`plan.measuresScenePeak`, HDR10 only) also runs `ScenePeakMeter` over
/// each frame's input, in its own command buffer ahead of the chain's. When a frame completes, its
/// measurement goes through `ScenePeakFilter`, and the filtered peak picks the tone map params of the frames
/// that follow (`SceneToneMapSelector.select(measuredPeakPQ:)`, set on the chain before its encode), so the
/// value lags a pipeline depth, as libplacebo's delayed peak detection does. Until the first measurement
/// the title's curve runs. The meter's GPU time counts in the stage's timing, so the overrun budget covers it.
///
/// The curve starts from the frame's own HDR10 metadata and falls back to the plan's (the source's
/// declaration) for a frame that carries none. A frame the stage does not apply to (not PQ, not 4:2:0, a
/// peak at or below the target) passes through, logged once. Repeated failures, a sustained overrun of the
/// frame budget, or HDR10+ metadata in the stream switch it off for good, logged once: a display applies
/// HDR10+ to the picture it receives, which would then be mapped twice.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class FrameToneMapper: @unchecked Sendable {

    struct Stats: Equatable, Sendable {
        var framesProcessed = 0
        var failures = 0
        var meanMs = 0.0
        var maxMs = 0.0
    }

    enum Event: Sendable {
        /// The first processed frame, and every later one whose curve differs from the last published
        /// (its own metadata rebuilt the chain).
        case processed(VideoProcessingStatus)
        case disabled(reason: String, cause: DisableCause, stats: Stats)
    }

    /// Why the stage switched itself off. HDR10+ is a property of the title at any frame rate; the
    /// other two may not recur at a lower rate.
    enum DisableCause: Sendable, Equatable {
        case overrun, failures, hdr10Plus
    }

    /// The upscaler's budget rules, for the same reasons (the GPU clock follows the load).
    static let budgetWindow = FrameUpscaler.budgetWindow
    static let budgetFraction = FrameUpscaler.budgetFraction
    static let maxConsecutiveFailures = FrameUpscaler.maxConsecutiveFailures
    /// Timing lines logged, one per budget window.
    static let timingLines = 10

    let plan: VideoProcessingPlan
    /// How many frames the pipeline driving this stage keeps in flight; the IPT input keeps that many
    /// parameter slots, so the host hands the same value to its `PipelinedFrameStage`.
    let pipelineDepth: Int

    var onEvent: (@Sendable (Event) -> Void)? {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _onEvent }
        set { stateLock.lock(); _onEvent = newValue; stateLock.unlock() }
    }

    /// Why the stage switched itself off, nil while it runs.
    var disabledReason: String? { stateLock.lock(); defer { stateLock.unlock() }; return _disabledReason }

    /// What switched it off, read with `disabledReason`.
    var disabled: (reason: String, cause: DisableCause)? {
        stateLock.lock(); defer { stateLock.unlock() }
        return _disabledReason.map { ($0, _disabledCause) }
    }

    /// What the last published frame ran (the first processed one, or one that rebuilt the curve), nil before it.
    var delivered: VideoProcessingStatus? { stateLock.lock(); defer { stateLock.unlock() }; return _delivered }

    var stats: Stats { stateLock.lock(); defer { stateLock.unlock() }; return _stats }

    /// The overrun budget per frame, from the live frame interval.
    var frameBudgetMs: Double {
        processLock.lock(); defer { processLock.unlock() }
        return Self.budgetFraction * frameInterval * 1000
    }

    private let stateLock = NSLock()
    private var _onEvent: (@Sendable (Event) -> Void)?
    private var _disabledReason: String?
    private var _disabledCause = DisableCause.failures
    private var _delivered: VideoProcessingStatus?
    private var _stats = Stats()

    private let processLock = NSLock()
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private let configuredInterval: Double
    private var frameInterval: Double
    private var recentPTS: [Double] = []
    private var chain: FrameChain?
    private var chainSize: (width: Int, height: Int)?
    /// The source metadata the chain's curve was built from; a frame with other values rebuilds it.
    private var chainSource: HDR10StaticMetadata?
    /// The `DolbyVisionIPTInput` of an IPT plan's chain (typed loosely: the class exists only with the trait).
    private var iptInput: AnyObject?
    private var droppedWithoutParametersNoted = false
    /// An IPT plan that follows Level 1: which params each frame gets. Nil for any other plan.
    private var sceneSelector: SceneToneMapSelector?
    /// An HDR10 plan that measures the scene peak: the meter, and the filter its completed frames feed.
    private var meter: ScenePeakMeter?
    private var scenePeakFilter = ScenePeakFilter()
    private var lastFramePeakPQ = 0.0
    private var measurementUnavailableNoted = false
    private var sceneLinesLogged = 0
    /// Scene lines logged per title; a title with many shots would otherwise fill the log.
    static let sceneLines = 30
    private var recentMs: [Double] = []
    private var recentGpuMs: [Double] = []
    private var recentEncodeMs: [Double] = []
    /// A Profile 5 plan's frame that built the chain holds the decode thread for the chain's setup, not for
    /// its work: it is left out of the timing window (other plans never set this).
    private var excludeNextFromTiming = false
    private var totalMs = 0.0
    private var timingLinesLogged = 0
    private var consecutiveFailures = 0
    private var lastPassThroughNote: String?
    private var isDisabled = false
    private var backgroundRefusalNoted = false
    private var _forcedCommandBufferError: Error?

    /// Test seam: stands in for the command buffer's error on every frame that completes while set.
    var forcedCommandBufferError: Error? {
        get { processLock.lock(); defer { processLock.unlock() }; return _forcedCommandBufferError }
        set { processLock.lock(); _forcedCommandBufferError = newValue; processLock.unlock() }
    }

    init(plan: VideoProcessingPlan, frameInterval: Double, pipelineDepth: Int = PipelinedFrameStage.defaultDepth,
         device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        self.plan = plan
        self.pipelineDepth = max(1, pipelineDepth)
        self.device = device
        queue = device?.makeCommandQueue()
        configuredInterval = frameInterval
        self.frameInterval = frameInterval
    }

    func process(_ input: CVPixelBuffer, pts: CMTime, carriesHDR10Plus: Bool,
                 ipt: FrameIPTParams? = nil) -> CVPixelBuffer? {
        let start = DispatchTime.now().uptimeNanoseconds
        switch begin(input, pts: pts, carriesHDR10Plus: carriesHDR10Plus, ipt: ipt) {
        case .passThrough, .later, .drop: return nil
        case let .ready(output): return output
        case let .gpu(work, complete):
            work.commandBuffer.commit()
            work.commandBuffer.waitUntilCompleted()
            return complete(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }
    }

    /// `process` without the commit and the wait (AE#957). The completion records the frame with the time
    /// it held the caller's thread, which the overrun check compares with the frame interval.
    ///
    /// `ipt` is this frame's Dolby Vision parameters; it is read for an IPT plan only (nil there drops the
    /// frame, and is no failure) and ignored for any other.
    func begin(_ input: CVPixelBuffer, pts: CMTime, carriesHDR10Plus: Bool,
               ipt: FrameIPTParams? = nil) -> PipelinedFrameStage.Begun {
        processLock.lock()
        defer { processLock.unlock() }
        guard !isDisabled else { return plan.ipt ? .drop : .passThrough }
        let startedAt = DispatchTime.now().uptimeNanoseconds
        if plan.ipt { return beginIPT(input, pts: pts, ipt: ipt, startedAt: startedAt) }
        if carriesHDR10Plus {
            disable(reason: "HDR10+ metadata in the stream (the display would map the mapped picture again)",
                    cause: .hdr10Plus)
            return .passThrough
        }
        trackFrameInterval(pts)
        let format = CVPixelBufferGetPixelFormatType(input)
        guard FrameChain.supportedFormats.contains(format) else {
            notePassThrough("pixel format \(format) is not 8 or 10-bit 4:2:0")
            return .passThrough
        }
        let transfer = CVBufferCopyAttachment(input, kCVImageBufferTransferFunctionKey, nil) as? String
        guard transfer == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String else {
            notePassThrough("the frame is not PQ")
            return .passThrough
        }
        let picture = FrameUpscaler.pictureRegion(of: input)
        guard picture.width % 2 == 0, picture.height % 2 == 0 else {
            notePassThrough("picture \(picture.width)x\(picture.height) is odd")
            return .passThrough
        }
        let source = HDR10StaticMetadata(
            masteringDisplayColorVolume: CVBufferCopyAttachment(input, kCVImageBufferMasteringDisplayColorVolumeKey, nil) as? Data,
            contentLightLevel: CVBufferCopyAttachment(input, kCVImageBufferContentLightLevelInfoKey, nil) as? Data)
            ?? plan.source

        do {
            guard let built = try chain(for: source, width: picture.width, height: picture.height) else {
                return .passThrough
            }
            if plan.measuresScenePeak, var selector = sceneSelector, let filtered = scenePeakFilter.peakPQ {
                let (selection, changed) = selector.select(measuredPeakPQ: filtered)
                sceneSelector = selector
                built.chain.setToneMap(selection.params)
                if changed { logMeasuredScene(selection) }
            }
            return try encodeFrame(input, picture: picture, chain: built.chain, status: built.status,
                                   startedAt: startedAt, meter: plan.measuresScenePeak ? meter : nil)
        } catch {
            recordFailure(error)
            return .passThrough
        }
    }

    private func logMeasuredScene(_ selection: SceneToneMapSelector.Selection) {
        guard sceneLinesLogged < Self.sceneLines else { return }
        sceneLinesLogged += 1
        EngineLog.emit(String(format: "[VideoProcessing] scene peak %g nit (measured, frame peak %g nit)%@",
                              selection.scenePeakNits, BT2390ToneCurve.nits(pq: lastFramePeakPQ),
                              selection.toneMaps ? "" : ", no tone map"),
                       category: .swPlayback)
    }

    /// The meter and the selector of a measuring plan, when the chain was (re)built for `curve`. A meter that
    /// cannot be built leaves the title's curve in place, logged once.
    private func prepareMeasurement(device: MTLDevice, queue: MTLCommandQueue, curve: BT2390ToneCurve) {
        sceneSelector = SceneToneMapSelector(curve: curve, followsLevel1: false)
        guard meter == nil else { return }
        do {
            meter = try ScenePeakMeter(device: device, queue: queue, slotCount: pipelineDepth)
        } catch {
            noteMeasurementUnavailable(error)
        }
    }

    private func noteMeasurementUnavailable(_ error: Error) {
        guard !measurementUnavailableNoted else { return }
        measurementUnavailableNoted = true
        EngineLog.emit("[VideoProcessing] scene peak not measured, using the title's peak: \(error)", category: .swPlayback)
    }

    private func trackFrameInterval(_ pts: CMTime) {
        guard pts.isNumeric else { return }
        recentPTS = FrameUpscaler.recentPTS(recentPTS, adding: pts.seconds)
        frameInterval = FrameUpscaler.liveInterval(deltas: FrameUpscaler.framePeriods(recentPTS),
                                                   configured: configuredInterval)
    }

    /// Encodes the frame (an IPT chain has its parameters set already) and hands the GPU work back.
    /// `startedAt` (uptime ns) is when `begin` started; the CPU time up to the hand-back is the frame's
    /// encode time in the timing line.
    ///
    /// `meter` measures the frame's peak: its pass is encoded and committed after the chain's encode succeeded
    /// (so a failed frame leaves the meter's ring alone) and runs ahead of the chain's work on the queue.
    private func encodeFrame(_ input: CVPixelBuffer, picture: FrameUpscaler.PictureRegion, chain: FrameChain,
                             status: VideoProcessingStatus, startedAt: UInt64,
                             meter: ScenePeakMeter? = nil) throws -> PipelinedFrameStage.Begun {
        let (output, work) = try chain.encode(input, picture: picture)
        chain.attach(from: input, to: output)
        lastPassThroughNote = nil
        var pending: ScenePeakMeter.Pending?
        if let meter {
            do {
                pending = try meter.measure(input, picture: picture)
            } catch {
                noteMeasurementUnavailable(error)
            }
        }
        let encodeMs = Double(DispatchTime.now().uptimeNanoseconds &- startedAt) / 1_000_000
        let delivered = UncheckedSendable(output)
        let measured = pending
        return .gpu(work) { [weak self] holdMs in
            self?.complete(work, output: delivered.value, status: status, holdMs: holdMs, encodeMs: encodeMs,
                           measured: measured)
        }
    }

    /// An IPT plan's frame. Caller holds `processLock`. No HDR10+ rule and no PQ check: the frame is IPT
    /// coded and the chain's input kernel makes it PQ. A frame without parameters is dropped (the original
    /// is not a picture) and is no GPU failure.
    private func beginIPT(_ input: CVPixelBuffer, pts: CMTime, ipt: FrameIPTParams?,
                          startedAt: UInt64) -> PipelinedFrameStage.Begun {
        guard let ipt else {
            if !droppedWithoutParametersNoted {
                droppedWithoutParametersNoted = true
                EngineLog.emit("[VideoProcessing] dropping a Dolby Vision Profile 5 frame without parameters",
                               category: .swPlayback)
            }
            return .drop
        }
        trackFrameInterval(pts)
        let format = CVPixelBufferGetPixelFormatType(input)
        guard FrameChain.supportedFormats.contains(format) else {
            notePassThrough("pixel format \(format) is not 8 or 10-bit 4:2:0", verb: "dropping frames")
            return .drop
        }
        let picture = FrameUpscaler.pictureRegion(of: input)
        guard picture.width % 2 == 0, picture.height % 2 == 0 else {
            notePassThrough("picture \(picture.width)x\(picture.height) is odd", verb: "dropping frames")
            return .drop
        }
        #if DualLayerDolbyVision
        do {
            guard let params = ipt.payload as? DolbyVisionIPTParams else {
                notePassThrough("the frame's parameters are not Dolby Vision Profile 5 parameters",
                                verb: "dropping frames")
                return .drop
            }
            let built = try iptChain(width: picture.width, height: picture.height)
            // Right before this frame's encode, after the pipeline gave it its slot: one set per encode.
            built.input.setParams(params)
            if var selector = sceneSelector {
                let (selection, changed) = selector.select(l1MaxPQ: params.l1MaxPQ)
                sceneSelector = selector
                built.chain.setToneMap(selection.params)
                if changed { logScene(selection, l1MaxPQ: params.l1MaxPQ) }
            }
            return try encodeFrame(input, picture: picture, chain: built.chain, status: built.status,
                                   startedAt: startedAt)
        } catch {
            recordFailure(error)
            return .drop
        }
        #else
        _ = ipt
        notePassThrough("Dolby Vision Profile 5 reconstruction is not built in", verb: "dropping frames")
        return .drop
        #endif
    }

    #if DualLayerDolbyVision
    private func logScene(_ selection: SceneToneMapSelector.Selection, l1MaxPQ: Double?) {
        guard sceneLinesLogged < Self.sceneLines else { return }
        sceneLinesLogged += 1
        EngineLog.emit(String(format: "[VideoProcessing] scene peak %g nit (L1 max %.4f PQ)%@",
                              selection.scenePeakNits, l1MaxPQ ?? 0, selection.toneMaps ? "" : ", no tone map"),
                       category: .swPlayback)
    }

    /// The IPT chain at this size, built when the size changed. Its curve is the plan's; a plan that follows
    /// Level 1 swaps the params per frame (`beginIPT`), the kernel and the declared output stay as built.
    private func iptChain(width: Int, height: Int) throws
        -> (chain: FrameChain, input: DolbyVisionIPTInput, status: VideoProcessingStatus) {
        let status = VideoProcessingStatus(plan: plan)
        if let chain, let input = iptInput as? DolbyVisionIPTInput,
           chainSize.map({ $0 == (width, height) }) == true {
            return (chain, input, status)
        }
        guard let device, let queue else { throw FrameToneMapperError.noMetalDevice }
        let input = try DolbyVisionIPTInput(device: device, slotCount: pipelineDepth)
        let stage: any FrameChainStage
        if let curve = plan.curve {
            stage = ToneMapStage(curve: curve, source: plan.source)
        } else {
            stage = PassThroughStage()
        }
        let built = try FrameChain(device: device, queue: queue, sourceWidth: width, sourceHeight: height,
                                   targetWidth: width, targetHeight: height, stages: [stage], input: input)
        let rebuilt = chain != nil
        if sceneSelector == nil, plan.followsLevel1, let curve = plan.curve {
            sceneSelector = SceneToneMapSelector(curve: curve, followsLevel1: true)
        }
        chain = built
        iptInput = input
        chainSize = (width, height)
        excludeNextFromTiming = true
        EngineLog.emit(String(format: "[VideoProcessing] chain %@ for %dx%d: Dolby Vision Profile 5 to PQ, %@%@, %@",
                              rebuilt ? "rebuilt" : "built", width, height,
                              plan.curve.map { String(format: "tone map %g nit to %g nit, on IPT intensity", $0.sourcePeakNits,
                                                      $0.targetPeakNits) } ?? "no tone map",
                              plan.followsLevel1 ? " following Dolby Vision L1" : "",
                              built.isRoundTripOnly ? "one kernel" : "two passes"),
                       category: .swPlayback)
        return (built, input, status)
    }
    #endif

    private func complete(_ work: EncodedGPUWork, output: CVPixelBuffer, status: VideoProcessingStatus,
                          holdMs: Double, encodeMs: Double,
                          measured: ScenePeakMeter.Pending? = nil) -> CVPixelBuffer? {
        processLock.lock()
        defer { processLock.unlock() }
        // First, whatever the frame's own work did: the meter's result slot is free for reuse only once read.
        let measurement = measured?.finish()
        var gpuMs: Double
        do {
            gpuMs = try work.finish(forcedError: _forcedCommandBufferError)
        } catch {
            if !isDisabled { recordFailure(error) }
            return nil
        }
        if let measurement {
            gpuMs += measurement.gpuMs
            if !isDisabled {
                lastFramePeakPQ = measurement.measurement.peakPQ
                scenePeakFilter.update(framePeakPQ: measurement.measurement.peakPQ,
                                       frameMeanPQ: measurement.measurement.meanPQ)
            }
        }
        if !isDisabled { recordSuccess(holdMs, gpuMs: gpuMs, encodeMs: encodeMs, status: status) }
        return output
    }

    /// The chain for `source` at this size, built when either changed; nil (and a pass-through note) when
    /// this source's peak gives no curve to the target.
    private func chain(for source: HDR10StaticMetadata, width: Int, height: Int) throws
        -> (chain: FrameChain, status: VideoProcessingStatus)? {
        let target = plan.targetPeakNits
        guard let peak = ToneMapSourcePeak.choose(masteringPeakNits: source.masteringPeakNits, maxCLL: source.maxCLL),
              let curve = BT2390ToneCurve(sourcePeakNits: peak.nits, targetPeakNits: target) else {
            notePassThrough("the frame's metadata gives no curve to the \(String(format: "%g", target)) nit target")
            return nil
        }
        let status = VideoProcessingStatus(stages: [.toneMap], sourcePeakNits: curve.sourcePeakNits,
                                           sourcePeak: plan.measuresScenePeak ? .measured : peak.from,
                                           targetPeakNits: target)
        if let chain, chainSource == source, chainSize.map({ $0 == (width, height) }) == true {
            return (chain, status)
        }
        guard let device, let queue else { throw FrameToneMapperError.noMetalDevice }
        let built = try FrameChain(device: device, queue: queue, sourceWidth: width, sourceHeight: height,
                                   targetWidth: width, targetHeight: height,
                                   stages: [ToneMapStage(curve: curve, source: source)])
        let rebuilt = chain != nil
        chain = built
        chainSize = (width, height)
        chainSource = source
        if plan.measuresScenePeak { prepareMeasurement(device: device, queue: queue, curve: curve) }
        EngineLog.emit(String(format: "[VideoProcessing] chain %@ for %dx%d: tone map %g nit (%@) to %g nit, "
                              + "knee at %.0f nit, on ICtCp intensity%@, %@", rebuilt ? "rebuilt" : "built", width, height,
                              curve.sourcePeakNits, status.sourcePeak.rawValue, target, curve.kneeNits,
                              plan.measuresScenePeak ? ", following the measured scene peak" : "",
                              built.isRoundTripOnly ? "one kernel" : "two passes"),
                       category: .swPlayback)
        return (built, status)
    }

    /// `ms` is the hold time (what the budget judges); `gpuMs` the command buffer's GPU time and `encodeMs`
    /// the CPU time inside `begin`, which say where a slow hold time went.
    private func recordSuccess(_ ms: Double, gpuMs: Double, encodeMs: Double, status: VideoProcessingStatus) {
        consecutiveFailures = 0
        let excludedFromTiming = excludeNextFromTiming
        excludeNextFromTiming = false
        if !excludedFromTiming {
            totalMs += ms
            recentMs.append(ms)
            recentGpuMs.append(gpuMs)
            recentEncodeMs.append(encodeMs)
            if recentMs.count > Self.budgetWindow {
                recentMs.removeFirst()
                recentGpuMs.removeFirst()
                recentEncodeMs.removeFirst()
            }
        }
        stateLock.lock()
        _stats.framesProcessed += 1
        if !excludedFromTiming {
            _stats.meanMs = totalMs / Double(_stats.framesProcessed)
            _stats.maxMs = max(_stats.maxMs, ms)
        }
        let frames = _stats.framesProcessed
        let changed = _delivered != status
        if changed { _delivered = status }
        let handler = _onEvent
        stateLock.unlock()
        if changed { handler?(.processed(status)) }
        if excludedFromTiming { return }

        let windowMean = recentMs.reduce(0, +) / Double(recentMs.count)
        let split = String(format: "gpu %.2f ms, encode %.2f ms",
                           recentGpuMs.reduce(0, +) / Double(recentGpuMs.count),
                           recentEncodeMs.reduce(0, +) / Double(recentEncodeMs.count))
        if frames % Self.budgetWindow == 0, timingLinesLogged < Self.timingLines {
            timingLinesLogged += 1
            EngineLog.emit(String(format: "[VideoProcessing] timing: %.2f ms mean over %d frames at %.1f ms interval (%@)",
                                  windowMean, recentMs.count, frameInterval * 1000, split), category: .swPlayback)
        }
        let budgetMs = Self.budgetFraction * frameInterval * 1000
        if recentMs.count == Self.budgetWindow, windowMean > budgetMs {
            disable(reason: String(format: "over budget, %.2f ms mean over %d frames against %.2f ms (%@)",
                                   windowMean, Self.budgetWindow, budgetMs, split), cause: .overrun)
        }
    }

    private func recordFailure(_ error: Error) {
        // Audit GPU-203: iOS refuses GPU work in the background. Counted, three refused frames switched the
        // stage off for good and the engine latched that for the title and the process.
        if EncodedGPUWork.isBackgroundRefusal(error) {
            if !backgroundRefusalNoted {
                backgroundRefusalNoted = true
                EngineLog.emit("[VideoProcessing] GPU work not permitted in the background, passing frames through",
                               category: .swPlayback)
            }
            return
        }
        consecutiveFailures += 1
        stateLock.lock()
        _stats.failures += 1
        stateLock.unlock()
        if consecutiveFailures >= Self.maxConsecutiveFailures {
            disable(reason: "\(consecutiveFailures) consecutive failures, last: \(error)", cause: .failures)
        }
    }

    /// `verb` is what happens to the frame: an IPT plan drops it, every other plan passes it through.
    private func notePassThrough(_ note: String, verb: String = "passing frames through") {
        guard note != lastPassThroughNote else { return }
        lastPassThroughNote = note
        EngineLog.emit("[VideoProcessing] \(verb): \(note)", category: .swPlayback)
    }

    private func disable(reason: String, cause: DisableCause) {
        guard !isDisabled else { return }
        isDisabled = true
        chain = nil
        iptInput = nil
        meter = nil
        stateLock.lock()
        _disabledReason = reason
        _disabledCause = cause
        let stats = _stats
        let handler = _onEvent
        stateLock.unlock()
        EngineLog.emit(String(format: "[VideoProcessing] disabled: %@ (frames %d, failures %d, mean %.2f ms, max %.2f ms)",
                              reason, stats.framesProcessed, stats.failures, stats.meanMs, stats.maxMs),
                       category: .swPlayback)
        handler?(.disabled(reason: reason, cause: cause, stats: stats))
    }
}

enum FrameToneMapperError: Error, CustomStringConvertible {
    case noMetalDevice

    var description: String {
        switch self {
        case .noMetalDevice: return "no Metal device"
        }
    }
}
#endif
