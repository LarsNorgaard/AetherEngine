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
/// The curve starts from the frame's own HDR10 metadata and falls back to the plan's (the source's
/// declaration) for a frame that carries none. A frame the stage does not apply to (not PQ, not 4:2:0, a
/// peak at or below the target) passes through, logged once. Repeated failures, a sustained overrun of the
/// frame budget, or HDR10+ metadata in the stream switch it off for good, logged once: a display applies
/// HDR10+ to the picture it receives, which would then be mapped twice.
///
/// In FEL mode (`.fel`) the stage maps composed FEL frames to the plan's target instead: each marked
/// frame carries its own per-frame RPU peak, so the one chain is retargeted per frame rather than rebuilt
/// per title. Unmarked frames are the base layer and pass through as decoded; marked frames are mapped,
/// handed off with rewritten HDR10 attachments when they need no curve, or dropped — never passed through
/// raw, since their pixels are graded for the master peak, not the target. The one exception is a plan that
/// generates HDR10+: the marked frame then goes out unmapped with metadata for the display to map it by.
/// The host's pipeline drops a
/// marked frame its completion never mapped (its pass-through gate), so a failure or overrun can never
/// deliver an unmapped composed frame; disabling also latches the decoder to the base layer at once.
@available(tvOS 26, iOS 26, macOS 26, visionOS 26, *)
final class FrameToneMapper: @unchecked Sendable {

    /// Which frames the stage maps and where their source peak comes from. Fixed at creation: a stage
    /// never runs both modes.
    enum Mode: Sendable {
        /// An HDR10 title's frames (#957): the source peak is each frame's own HDR10 metadata, falling
        /// back to the plan's declaration.
        case hdr10(VideoProcessingPlan)
#if DualLayerDolbyVision
        /// Composed FEL frames (FEL-to-HDR10): the source peak is each marked frame's own RPU values,
        /// and unmarked base-layer frames pass through.
        case fel(DualLayerHDR10Plan)
#endif
    }

    struct Stats: Equatable, Sendable {
        var framesProcessed = 0
        var failures = 0
        var meanMs = 0.0
        var maxMs = 0.0
    }

    enum Event: Sendable {
        /// The first processed frame, and every later one whose curve differs from the last published
        /// (its own metadata rebuilt the chain). In FEL mode the first delivery only: the L1 peak
        /// varies frame to frame, so every change would churn the published status.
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

    let mode: Mode

    /// The target peak the stage maps to, whichever mode it runs in.
    var targetPeakNits: Double {
        switch mode {
        case .hdr10(let plan): plan.targetPeakNits
#if DualLayerDolbyVision
        case .fel(let felPlan): felPlan.targetPeakNits
#endif
        }
    }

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

    /// What the last published frame ran (the first processed one, or one that rebuilt the curve; in
    /// FEL mode always the first delivery), nil before it.
    var delivered: VideoProcessingStatus? { stateLock.lock(); defer { stateLock.unlock() }; return _delivered }

    var stats: Stats { stateLock.lock(); defer { stateLock.unlock() }; return _stats }

    /// The overrun budget per frame, from the live frame interval.
    var frameBudgetMs: Double {
        processLock.lock(); defer { processLock.unlock() }
        return Self.budgetFraction * frameInterval * 1000
    }

    /// `[VideoProcessing]`, or `[DualLayerHDR10]` in FEL mode, so the stage's lines group with its route's.
    private var logPrefix: String {
#if DualLayerDolbyVision
        if case .fel = mode { return "[DualLayerHDR10]" }
#endif
        return "[VideoProcessing]"
    }

    /// Why HDR10+ in the stream switches the stage off: on the HDR10 path the display would map the
    /// mapped picture again, while on the FEL path the base layer carries the HDR10+ to the display
    /// from here, which is the correct single-layer picture.
    private var hdr10PlusDisableReason: String {
#if DualLayerDolbyVision
        if case .fel = mode {
            return "HDR10+ metadata in the stream (the base layer carries it to the display from here)"
        }
#endif
        return "HDR10+ metadata in the stream (the display would map the mapped picture again)"
    }

    private let stateLock = NSLock()
    private var _onEvent: (@Sendable (Event) -> Void)?
#if DualLayerDolbyVision
    /// The host's synchronous decoder latch on the FEL path, called with the disable reason when the
    /// stage disables itself, so no new composition is queued after that. Set by the host at creation,
    /// before the first frame.
    var onFELDisable: (@Sendable (String) -> Void)? {
        get { stateLock.lock(); defer { stateLock.unlock() }; return _onFELDisable }
        set { stateLock.lock(); _onFELDisable = newValue; stateLock.unlock() }
    }
    private var _onFELDisable: (@Sendable (String) -> Void)?
#endif
    private var _disabledReason: String?
    private var _disabledCause = DisableCause.failures
    private var _delivered: VideoProcessingStatus?
    private var _stats = Stats()

    private let processLock = NSLock()
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    /// True in FEL mode: the L1 peak varies frame to frame, so only the first delivery publishes a
    /// status. False on the HDR10 path, where every curve rebuild republishes.
    private let firstStatusOnly: Bool
    private let configuredInterval: Double
    private var frameInterval: Double
    private var recentPTS: [Double] = []
    private var chain: FrameChain?
    private var chainSize: (width: Int, height: Int)?
    /// The source metadata the chain's curve was built from; a frame with other values rebuilds it.
    private var chainSource: HDR10StaticMetadata?
    /// The `DolbyVisionIPTInput` of a Profile 5 plan's chain (typed loosely: the class exists only with the trait).
    private var iptInput: AnyObject?
    private var droppedWithoutParametersNoted = false
    /// A Profile 5 plan that follows Level 1: which params each frame gets. Nil for any other plan.
    private var sceneSelector: SceneToneMapSelector?
    private var sceneLinesLogged = 0
    /// Scene lines logged per title; a title with many shots would otherwise fill the log.
    static let sceneLines = 30
    /// The frame that built a Profile 5 chain holds the decode thread for the chain's setup, not its work:
    /// it is left out of the overrun window.
    private var excludeNextFromTiming = false
    /// How many frames the pipeline driving this stage keeps in flight; the IPT input keeps that many
    /// parameter slots, so the host hands the same value to its `PipelinedFrameStage`.
    let pipelineDepth: Int
    private var recentMs: [Double] = []
    private var totalMs = 0.0
    private var timingLinesLogged = 0
    private var consecutiveFailures = 0
    private var lastPassThroughNote: String?
    private var isDisabled = false
    private var backgroundRefusalNoted = false
    /// Frames sent with generated HDR10+ and the time that took, for the one timing line.
    private var describedFrames = 0
    private var describeMs = 0.0
    private var undescribedNoted = false
#if DualLayerDolbyVision
    /// Steadies the generated HDR10+ over each scene.
    private var sceneLight = HDR10PlusSceneLight()
#endif
    private var _forcedCommandBufferError: Error?

    /// Test seam: stands in for the command buffer's error on every frame that completes while set.
    var forcedCommandBufferError: Error? {
        get { processLock.lock(); defer { processLock.unlock() }; return _forcedCommandBufferError }
        set { processLock.lock(); _forcedCommandBufferError = newValue; processLock.unlock() }
    }

    init(plan: VideoProcessingPlan, frameInterval: Double, pipelineDepth: Int = PipelinedFrameStage.defaultDepth,
         device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        self.mode = .hdr10(plan)
        self.pipelineDepth = max(1, pipelineDepth)
        self.device = device
        queue = device?.makeCommandQueue()
        firstStatusOnly = false
        configuredInterval = frameInterval
        self.frameInterval = frameInterval
    }

#if DualLayerDolbyVision
    /// The FEL-to-HDR10 stage: maps the composed frames of `felPlan`'s load to its target. The host
    /// sets `onFELDisable` to the decoder's `forceBaseLayer` and runs this through a pipeline whose
    /// pass-through gate drops marked frames, so the contract in the type doc holds.
    init(felPlan: DualLayerHDR10Plan, frameInterval: Double, device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        self.mode = .fel(felPlan)
        self.pipelineDepth = PipelinedFrameStage.defaultDepth
        self.device = device
        queue = device?.makeCommandQueue()
        firstStatusOnly = true
        configuredInterval = frameInterval
        self.frameInterval = frameInterval
    }
#endif

    /// `begin` start to finish on the calling thread. nil means the caller delivers the original
    /// frame — except a dropped FEL frame, which also reads nil here, so production FEL delivery goes
    /// through `begin` and the pipeline's pass-through gate, never this. Tests only, in practice.
    func process(_ input: CVPixelBuffer, pts: CMTime, carriesHDR10Plus: Bool,
                 ipt: FrameIPTParams? = nil) -> CVPixelBuffer? {
        let start = DispatchTime.now().uptimeNanoseconds
        switch begin(input, pts: pts, carriesHDR10Plus: carriesHDR10Plus, ipt: ipt) {
        case .passThrough, .later, .drop: return nil
        case let .ready(output), let .readyWithHDR10Plus(output, _): return output
        case let .gpu(work, complete):
            work.commandBuffer.commit()
            work.commandBuffer.waitUntilCompleted()
            return complete(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }
    }

    /// `process` without the commit and the wait (AE#957). The completion records the frame with the time
    /// it held the caller's thread, which the overrun check compares with the frame interval. In FEL mode
    /// a marked frame that cannot be mapped is dropped (`.drop`), never passed through: the host's
    /// pipeline delivers it as nothing, and the pass-through gate drops a marked frame whose completion
    /// never mapped it, so neither failure nor overrun delivers an unmapped composed frame.
    ///
    /// `ipt` is this frame's Dolby Vision Profile 5 parameters; it is read for a Profile 5 plan only (nil
    /// there drops the frame, and is no failure) and ignored for any other. A Profile 5 frame is never
    /// passed through: as decoded it is IPT, not a picture.
    func begin(_ input: CVPixelBuffer, pts: CMTime, carriesHDR10Plus: Bool,
               ipt: FrameIPTParams? = nil) -> PipelinedFrameStage.Begun {
        processLock.lock()
        defer { processLock.unlock() }
        let iptPlan: Bool
        if case .hdr10(let plan) = mode, plan.ipt { iptPlan = true } else { iptPlan = false }
        guard !isDisabled else { return iptPlan ? .drop : .passThrough }
        if iptPlan { return beginIPT(input, pts: pts, ipt: ipt) }
        if carriesHDR10Plus {
            disable(reason: hdr10PlusDisableReason, cause: .hdr10Plus)
            return .passThrough
        }
        if pts.isNumeric {
            recentPTS = FrameUpscaler.recentPTS(recentPTS, adding: pts.seconds)
            frameInterval = FrameUpscaler.liveInterval(deltas: FrameUpscaler.framePeriods(recentPTS),
                                                       configured: configuredInterval)
        }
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
        #if DualLayerDolbyVision
        if case .fel = mode {
            return beginFEL(input, pts: pts, picture: picture)
        }
        #endif
        guard case .hdr10(let plan) = mode else { return .passThrough }
        let source = HDR10StaticMetadata(
            masteringDisplayColorVolume: CVBufferCopyAttachment(input, kCVImageBufferMasteringDisplayColorVolumeKey, nil) as? Data,
            contentLightLevel: CVBufferCopyAttachment(input, kCVImageBufferContentLightLevelInfoKey, nil) as? Data)
            ?? plan.source

        do {
            guard let built = try chain(for: source, width: picture.width, height: picture.height) else {
                return .passThrough
            }
            let (output, work) = try built.chain.encode(input, picture: picture)
            built.chain.attach(from: input, to: output)
            lastPassThroughNote = nil
            let delivered = UncheckedSendable(output)
            let status = built.status
            return .gpu(work) { [weak self] holdMs in
                self?.complete(work, output: delivered.value, status: status, holdMs: holdMs)
            }
        } catch {
            recordFailure(error)
            return .passThrough
        }
    }

    private func complete(_ work: EncodedGPUWork, output: CVPixelBuffer, status: VideoProcessingStatus,
                          holdMs: Double) -> CVPixelBuffer? {
        processLock.lock()
        defer { processLock.unlock() }
        do {
            _ = try work.finish(forcedError: _forcedCommandBufferError)
        } catch {
            if !isDisabled { recordFailure(error) }
            return nil
        }
        if !isDisabled { recordSuccess(holdMs, status: status) }
        return output
    }

    /// The chain for `source` at this size, built when either changed; nil (and a pass-through note) when
    /// this source's peak gives no curve to the target.
    private func chain(for source: HDR10StaticMetadata, width: Int, height: Int) throws
        -> (chain: FrameChain, status: VideoProcessingStatus)? {
        let target = targetPeakNits
        guard let peak = ToneMapSourcePeak.choose(masteringPeakNits: source.masteringPeakNits, maxCLL: source.maxCLL),
              let curve = BT2390ToneCurve(sourcePeakNits: peak.nits, targetPeakNits: target) else {
            notePassThrough("the frame's metadata gives no curve to the \(String(format: "%g", target)) nit target")
            return nil
        }
        let status = VideoProcessingStatus(stages: [.toneMap], sourcePeakNits: curve.sourcePeakNits,
                                           sourcePeak: peak.from, targetPeakNits: target)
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
        EngineLog.emit(String(format: "[VideoProcessing] chain %@ for %dx%d: tone map %g nit (%@) to %g nit, "
                              + "knee at %.0f nit, %@", rebuilt ? "rebuilt" : "built", width, height,
                              curve.sourcePeakNits, peak.from.rawValue, target, curve.kneeNits,
                              built.isRoundTripOnly ? "one kernel" : "two passes"),
                       category: .swPlayback)
        return (built, status)
    }

    /// A Dolby Vision Profile 5 plan's frame. Caller holds `processLock`. No HDR10+ rule and no PQ check: the
    /// frame is IPT coded and the chain's input kernel makes it PQ. A frame without parameters is dropped (the
    /// original is not a picture) and is no GPU failure; so is every frame the stage cannot take.
    private func beginIPT(_ input: CVPixelBuffer, pts: CMTime, ipt: FrameIPTParams?) -> PipelinedFrameStage.Begun {
        guard let ipt else {
            if !droppedWithoutParametersNoted {
                droppedWithoutParametersNoted = true
                EngineLog.emit("[VideoProcessing] dropping a Dolby Vision Profile 5 frame without parameters",
                               category: .swPlayback)
            }
            return .drop
        }
        if pts.isNumeric {
            recentPTS = FrameUpscaler.recentPTS(recentPTS, adding: pts.seconds)
            frameInterval = FrameUpscaler.liveInterval(deltas: FrameUpscaler.framePeriods(recentPTS),
                                                       configured: configuredInterval)
        }
        let format = CVPixelBufferGetPixelFormatType(input)
        guard format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange else {
            notePassThrough("pixel format \(format) is not 10-bit 4:2:0", verb: "dropping frames")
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
            let (output, work) = try built.chain.encode(input, picture: picture)
            built.chain.attach(from: input, to: output)
            lastPassThroughNote = nil
            let delivered = UncheckedSendable(output)
            let status = built.status
            return .gpu(work) { [weak self] holdMs in
                self?.complete(work, output: delivered.value, status: status, holdMs: holdMs)
            }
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
        EngineLog.emit(String(format: "[VideoProcessing] P5 scene peak %g nit (L1 max %.4f PQ)%@",
                              selection.scenePeakNits, l1MaxPQ ?? 0, selection.toneMaps ? "" : ", no tone map"),
                       category: .swPlayback)
    }

    /// The Profile 5 chain at this size, built when the size changed. Its curve is the plan's; a plan that
    /// follows Level 1 swaps the params per frame (`beginIPT`), the kernel and the declared output stay as built.
    private func iptChain(width: Int, height: Int) throws
        -> (chain: FrameChain, input: DolbyVisionIPTInput, status: VideoProcessingStatus) {
        guard case .hdr10(let plan) = mode else { throw FrameToneMapperError.noMetalDevice }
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
        EngineLog.emit(String(format: "[VideoProcessing] P5 own conversion: chain %@ for %dx%d, Dolby Vision Profile 5 "
                              + "(IPT, reshaping + MMR) to PQ, %@%@, %@",
                              rebuilt ? "rebuilt" : "built", width, height,
                              plan.curve.map { String(format: "tone map %g nit to %g nit on IPT intensity",
                                                      $0.sourcePeakNits, $0.targetPeakNits) } ?? "no tone map",
                              plan.followsLevel1 ? ", following Dolby Vision L1" : "",
                              built.isRoundTripOnly ? "one kernel" : "two passes"),
                       category: .swPlayback)
        return (built, input, status)
    }

    /// One frame on the FEL-to-HDR10 path. Unmarked frames are the base layer and pass through as
    /// decoded, silently: bypassing is this path's designed fallback, and the decoder's summaries
    /// already say why each frame bypassed. Marked frames are composed FEL pixels, graded for the master
    /// peak: one above the target is mapped to it with its own per-frame curve, one at or below it (or
    /// with an unknown peak) takes the no-curve handoff, and one that cannot be encoded is dropped and
    /// counted as a failure. A marked frame is never passed through raw; the shared checks above already
    /// returned `.passThrough` for one that is not PQ, not 4:2:0 or odd-sized, and the host pipeline's
    /// pass-through gate drops it there too. The caller holds `processLock`.
    private func beginFEL(_ input: CVPixelBuffer, pts: CMTime,
                          picture: FrameUpscaler.PictureRegion) -> PipelinedFrameStage.Begun {
        guard let toneMap = DualLayerToneMapAttachment.read(from: input), toneMap.composed else {
            sceneLight.reset()
            return .passThrough
        }
        if case .fel(let plan) = mode, plan.generatesHDR10Plus,
           let described = describeForHDR10Plus(input, pts: pts, picture: picture, toneMap: toneMap) {
            return described
        }
        let source = toneMap.hdr10Source()
        guard let peak = toneMap.sourcePeak(),
              let curve = BT2390ToneCurve(sourcePeakNits: peak.nits, targetPeakNits: targetPeakNits) else {
            // The no-curve handoff: no highlight compression, but the same HDR10 output — the frame's
            // own light levels with the target as the mastering peak, so the display never sees the
            // master's ceiling on this path. No GPU work, so no stats; the first handoff with a known
            // peak still publishes the status, since a dark title may never map a frame.
            let output = toneMap.hdr10Output(targetPeakNits: targetPeakNits)
            CVBufferSetAttachment(input, kCVImageBufferMasteringDisplayColorVolumeKey,
                                  output.masteringDisplayColorVolume as CFData, .shouldPropagate)
            CVBufferSetAttachment(input, kCVImageBufferContentLightLevelInfoKey,
                                  output.contentLightLevel as CFData, .shouldPropagate)
            lastPassThroughNote = nil
            if let peak = toneMap.sourcePeak() {
                let handoff = VideoProcessingStatus(stages: [.toneMap], sourcePeakNits: peak.nits,
                                                    sourcePeak: peak.from, targetPeakNits: targetPeakNits)
                if let handler = publishDelivered(handoff) { handler(.processed(handoff)) }
            }
            return .ready(input)
        }
        let status = VideoProcessingStatus(stages: [.toneMap], sourcePeakNits: curve.sourcePeakNits,
                                           sourcePeak: peak.from, targetPeakNits: targetPeakNits)
        do {
            let built = try felChain(for: curve, source: source, width: picture.width, height: picture.height,
                                     l2Trims: toneMap.l2Trims, sourceMaxPQ: toneMap.sourceMaxPQ)
            let (output, work) = try built.encode(input, picture: picture)
            built.attach(from: input, to: output)
            lastPassThroughNote = nil
            let delivered = UncheckedSendable(output)
            return .gpu(work) { [weak self] holdMs in
                self?.complete(work, output: delivered.value, status: status, holdMs: holdMs)
            }
        } catch {
            recordFailure(error)
            return .drop
        }
    }

    /// A composed frame as it is, with HDR10+ metadata generated from its own pixels, for a display that
    /// tone maps it itself. Its static metadata names the master, not the target: nothing was mapped, and
    /// a display that ignores HDR10+ has only these values to go by. Nil when the frame cannot be
    /// described; the caller then maps it to the target. The caller holds `processLock`.
    private func describeForHDR10Plus(_ input: CVPixelBuffer, pts: CMTime, picture: FrameUpscaler.PictureRegion,
                                      toneMap: DualLayerFrameToneMapMetadata) -> PipelinedFrameStage.Begun? {
        let start = DispatchTime.now().uptimeNanoseconds
        // The stream's own active area knows the bars on all four sides, also in a scene too dark to see them.
        let active = toneMap.activeArea?.picture(width: picture.width, height: picture.height)
        let measured = HDR10PlusFrameStatistics.measure(input, x: picture.x + (active?.x ?? 0),
                                                        y: picture.y + (active?.y ?? 0),
                                                        width: active?.width ?? picture.width,
                                                        height: active?.height ?? picture.height,
                                                        findsBars: active == nil)
        let statistics = measured.map {
            sceneLight.steadied($0, at: pts.isNumeric ? pts.seconds : .nan, startsScene: toneMap.sceneRefresh)
        }
        guard let statistics,
              let payload = HDR10PlusGeneratedMetadata.coreMediaPayload(statistics: statistics,
                                                                        l1MaxPQ: toneMap.l1MaxPQ) else {
            sceneLight.reset()
            if !undescribedNoted {
                undescribedNoted = true
                EngineLog.emit("[DualLayerHDR10] no HDR10+ metadata for a composed frame, tone mapping it instead",
                               category: .swPlayback)
            }
            return nil
        }
        let source = toneMap.hdr10Source()
        let output = HDR10StaticMetadata(maxCLL: source.maxCLL, maxFALL: source.maxFALL,
                                         masteringPeakNits: toneMap.sourceMaxPQ > 0 ? source.masteringPeakNits : 10_000,
                                         masteringMinNits: 0)
        CVBufferSetAttachment(input, kCVImageBufferMasteringDisplayColorVolumeKey,
                              output.masteringDisplayColorVolume as CFData, .shouldPropagate)
        CVBufferSetAttachment(input, kCVImageBufferContentLightLevelInfoKey,
                              output.contentLightLevel as CFData, .shouldPropagate)
        lastPassThroughNote = nil
        if let peak = toneMap.sourcePeak() {
            // No stage: the display does the mapping.
            let status = VideoProcessingStatus(stages: [], sourcePeakNits: peak.nits,
                                               sourcePeak: peak.from, targetPeakNits: targetPeakNits)
            if let handler = publishDelivered(status) { handler(.processed(status)) }
        }
        describedFrames += 1
        describeMs += Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
        if describedFrames == Self.budgetWindow {
            EngineLog.emit(String(format: "[DualLayerHDR10] generated HDR10+: %.2f ms mean over %d frames at %.1f ms interval",
                                  describeMs / Double(describedFrames), describedFrames, frameInterval * 1000),
                           category: .swPlayback)
        }
        return .readyWithHDR10Plus(input, payload)
    }

    /// The FEL chain for this frame's curve at this size: built once, then retargeted per frame
    /// (`FrameChain.updateToneMap`), which reallocates nothing; rebuilt only when the size changes.
    /// `l2Trims` are the frame's CM2.9 Level 2 blocks: `DoviL2TrimShape.select` picks the shape for
    /// this target peak and master (`sourceMaxPQ`), and the chain composes it after the BT.2390 roll-off,
    /// so the creative trim rides the same per-frame retarget as the curve (no trim blocks: neutral, the
    /// base curve alone).
    /// Throws when there is no Metal device, like the HDR10 chain.
    private func felChain(for curve: BT2390ToneCurve, source: HDR10StaticMetadata, width: Int, height: Int,
                          l2Trims: [DoviL2TrimAnchor], sourceMaxPQ: UInt16) throws -> FrameChain {
        let trim = DoviL2TrimShape.select(anchors: l2Trims, targetPeakNits: curve.targetPeakNits,
                                          sourceMaxPQ: sourceMaxPQ)
        if let chain, chainSize.map({ $0 == (width, height) }) == true {
            try chain.updateToneMap(curve: curve, source: source, trim: trim)
            return chain
        }
        guard let device, let queue else { throw FrameToneMapperError.noMetalDevice }
        let built = try FrameChain(device: device, queue: queue, sourceWidth: width, sourceHeight: height,
                                   targetWidth: width, targetHeight: height,
                                   stages: [ToneMapStage(curve: curve, source: source, trim: trim)])
        let rebuilt = chain != nil
        chain = built
        chainSize = (width, height)
        EngineLog.emit(String(format: "[DualLayerHDR10] chain %@ for %dx%d: tone map per-frame L1 to %g nit, %@",
                              rebuilt ? "rebuilt" : "built", width, height, curve.targetPeakNits,
                              built.isRoundTripOnly ? "one kernel" : "two passes"),
                       category: .swPlayback)
        return built
    }
#endif

    private func recordSuccess(_ ms: Double, status: VideoProcessingStatus) {
        consecutiveFailures = 0
        let excludedFromTiming = excludeNextFromTiming
        excludeNextFromTiming = false
        if !excludedFromTiming {
            totalMs += ms
            recentMs.append(ms)
            if recentMs.count > Self.budgetWindow { recentMs.removeFirst() }
        }
        stateLock.lock()
        _stats.framesProcessed += 1
        if !excludedFromTiming {
            _stats.meanMs = totalMs / Double(max(1, _stats.framesProcessed))
            _stats.maxMs = max(_stats.maxMs, ms)
        }
        let frames = _stats.framesProcessed
        stateLock.unlock()
        if let handler = publishDelivered(status) { handler(.processed(status)) }
        if excludedFromTiming || recentMs.isEmpty { return }

        let windowMean = recentMs.reduce(0, +) / Double(recentMs.count)
        if frames % Self.budgetWindow == 0, timingLinesLogged < Self.timingLines {
            timingLinesLogged += 1
            EngineLog.emit(String(format: "\(logPrefix) timing: %.2f ms mean over %d frames at %.1f ms interval",
                                  windowMean, recentMs.count, frameInterval * 1000), category: .swPlayback)
        }
        let budgetMs = Self.budgetFraction * frameInterval * 1000
        if recentMs.count == Self.budgetWindow, windowMean > budgetMs {
            disable(reason: String(format: "over budget, %.2f ms mean over %d frames against %.2f ms",
                                   windowMean, Self.budgetWindow, budgetMs), cause: .overrun)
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

    /// `verb` is what happens to the frame: a Profile 5 plan drops it, every other plan passes it through.
    private func notePassThrough(_ note: String, verb: String = "passing frames through") {
        guard note != lastPassThroughNote else { return }
        lastPassThroughNote = note
        EngineLog.emit("\(logPrefix) \(verb): \(note)", category: .swPlayback)
    }

    /// Records `status` as the last published one when the mode calls for it — every change on the
    /// HDR10 path, the first delivery on the FEL path, whose L1 peak varies frame to frame — and returns
    /// the event handler when it did. Takes `stateLock`; the caller holds `processLock`, the same order
    /// `recordSuccess` has always locked in.
    private func publishDelivered(_ status: VideoProcessingStatus) -> (@Sendable (Event) -> Void)? {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard firstStatusOnly ? _delivered == nil : _delivered != status else { return nil }
        _delivered = status
        return _onEvent
    }

    private func disable(reason: String, cause: DisableCause) {
        guard !isDisabled else { return }
        isDisabled = true
        chain = nil
        iptInput = nil
#if DualLayerDolbyVision
        if case .fel = mode {
            // First, synchronously: the decoder must stop composing before anything downstream observes
            // the disable. Under `processLock`, and the decoder's lock never nests back into this one
            // (the decoder never calls into the stage), so the order cannot deadlock.
            stateLock.lock()
            let felLatch = _onFELDisable
            stateLock.unlock()
            felLatch?(reason)
        }
#endif
        stateLock.lock()
        _disabledReason = reason
        _disabledCause = cause
        let stats = _stats
        let handler = _onEvent
        stateLock.unlock()
        EngineLog.emit(String(format: "\(logPrefix) disabled: %@ (frames %d, failures %d, mean %.2f ms, max %.2f ms)",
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
