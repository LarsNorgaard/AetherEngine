// Only with the DualLayerDolbyVision trait, and never in the simulator (no frame chain there).
#if DualLayerDolbyVision && !targetEnvironment(simulator)
import Testing
import CoreMedia
import CoreVideo
import Foundation
@testable import AetherEngine

/// The FEL-to-HDR10 delivery contract, without a GPU: the stage maps, hands off or drops marked
/// frames and passes the base layer through; the host pipeline's pass-through gate drops a marked
/// frame the stage never mapped; and a disable latches the decoder to the base layer at once, with
/// the disable's reason. (Mapped pixels per se are the GPU suite's, in `FrameChainTests`.)
@Suite(.serialized, .timeLimit(.minutes(3)))
struct FELHostDeliveryTests {

    // MARK: - Fixtures

    private static let felPlan = DualLayerHDR10Plan(width: 64, height: 64, targetPeakNits: 800)

    /// L1 3079 is ~1000 nit: above the 800 nit target, so it maps. L1 2800 is ~534 nit: below it,
    /// so it takes the no-curve handoff. Guarded, not trusted.
    private static func mappedValues() throws -> DualLayerFrameToneMapMetadata {
        let values = DualLayerFrameToneMapMetadata(l1MaxPQ: 3079, l1AvgPQ: 1500, sourceMaxPQ: 3500,
                                                  composed: true)
        let peak = try #require(values.sourcePeak())
        #expect(peak.nits > Self.felPlan.targetPeakNits)
        #expect(BT2390ToneCurve(sourcePeakNits: peak.nits, targetPeakNits: Self.felPlan.targetPeakNits) != nil)
        return values
    }

    private static func handoffValues() throws -> DualLayerFrameToneMapMetadata {
        let values = DualLayerFrameToneMapMetadata(l1MaxPQ: 2800, l1AvgPQ: 1500, sourceMaxPQ: 3500,
                                                  composed: true)
        let peak = try #require(values.sourcePeak())
        #expect(peak.nits < Self.felPlan.targetPeakNits)
        #expect(BT2390ToneCurve(sourcePeakNits: peak.nits, targetPeakNits: Self.felPlan.targetPeakNits) == nil)
        return values
    }

    private static func makeBuffer() -> CVPixelBuffer? {
        var out: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, 64, 64,
                                         kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                                         [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary,
                                         &out)
        guard status == kCVReturnSuccess, let buffer = out else { return nil }
        CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey,
                              kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, .shouldPropagate)
        return buffer
    }

    private static func markedBuffer(values: DualLayerFrameToneMapMetadata) throws -> CVPixelBuffer {
        let buffer = try #require(Self.makeBuffer())
        DualLayerToneMapAttachment.attach(values, to: buffer)
        return buffer
    }

    private static func metadata(of buffer: CVPixelBuffer) -> HDR10StaticMetadata? {
        HDR10StaticMetadata(
            masteringDisplayColorVolume: CVBufferCopyAttachment(buffer, kCVImageBufferMasteringDisplayColorVolumeKey, nil) as? Data,
            contentLightLevel: CVBufferCopyAttachment(buffer, kCVImageBufferContentLightLevelInfoKey, nil) as? Data)
    }

    private final class BufferDeliveries: @unchecked Sendable {
        private let lock = NSLock()
        private var buffers: [CVPixelBuffer] = []
        private var metadata: [Data?] = []
        func record(_ buffer: CVPixelBuffer, _ pts: CMTime, _ hdr10: Data?) {
            lock.lock()
            buffers.append(buffer)
            metadata.append(hdr10)
            lock.unlock()
        }
        /// The HDR10+ payload each frame was delivered with.
        var hdr10Plus: [Data?] { lock.lock(); defer { lock.unlock() }; return metadata }
        var snapshot: [CVPixelBuffer] { lock.lock(); defer { lock.unlock() }; return buffers }
        var count: Int { lock.lock(); defer { lock.unlock() }; return buffers.count }
    }

    private final class LatchReasons: @unchecked Sendable {
        private let lock = NSLock()
        private var reasons: [String] = []
        func append(_ reason: String) { lock.lock(); reasons.append(reason); lock.unlock() }
        var snapshot: [String] { lock.lock(); defer { lock.unlock() }; return reasons }
    }

    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    private final class EventBox: @unchecked Sendable {
        private let lock = NSLock()
        private var events: [FrameToneMapper.Event] = []
        func append(_ e: FrameToneMapper.Event) { lock.lock(); events.append(e); lock.unlock() }
        func count(where match: (FrameToneMapper.Event) -> Bool) -> Int {
            lock.lock(); defer { lock.unlock() }
            return events.filter(match).count
        }
    }

    /// Hands compositions straight back as composed, so the decoder engages with no GPU.
    private final class SucceedingComposer: FelComposing, @unchecked Sendable {
        func acquireSlot() {}
        func acquireSlot(timeout: DispatchTime) -> Bool { true }
        func releaseSlot() {}
        func flush() {}
        func composeAsync(baseBuffer: CVPixelBuffer, enhancementBuffer: CVPixelBuffer,
                          params: DoviMetalParams, frameIndex: UInt32,
                          completion: @escaping @Sendable (CVPixelBuffer?) -> Void) {
            completion(baseBuffer)
        }
        func composeAsyncWithAcquiredSlot(baseBuffer: CVPixelBuffer, enhancementBuffer: CVPixelBuffer,
                                          params: DoviMetalParams, frameIndex: UInt32,
                                          completion: @escaping @Sendable (CVPixelBuffer?) -> Void) {
            completion(baseBuffer)
        }
    }

    // MARK: - The pass-through gate

    @Test("the gate drops marked frames and passes everything else")
    func passThroughGate() throws {
        let marked = try Self.markedBuffer(values: DualLayerFrameToneMapMetadata(
            l1MaxPQ: 3079, l1AvgPQ: 1500, sourceMaxPQ: 3500, composed: true))
        #expect(SoftwarePlaybackHost.felPassThroughGate(marked) == nil)

        let plain = try #require(Self.makeBuffer())
        #expect(SoftwarePlaybackHost.felPassThroughGate(plain) === plain)

        // Present but not composed: not a composed frame, so it passes.
        let uncomposed = try #require(Self.makeBuffer())
        DualLayerToneMapAttachment.attach(DualLayerFrameToneMapMetadata(
            l1MaxPQ: 3079, l1AvgPQ: 1500, sourceMaxPQ: 3500, composed: false), to: uncomposed)
        #expect(SoftwarePlaybackHost.felPassThroughGate(uncomposed) === uncomposed)

        // Malformed payloads read as absent, never as marked.
        let malformed = try #require(Self.makeBuffer())
        CVBufferSetAttachment(malformed, DualLayerToneMapAttachment.key as CFString,
                              Data([0]) as CFData, .shouldNotPropagate)
        #expect(SoftwarePlaybackHost.felPassThroughGate(malformed) === malformed)
    }

    // MARK: - The stage without a GPU

    /// No Metal device: a frame above the target cannot be encoded, so it is dropped, and three in a
    /// row switch the stage off and fire the decoder latch with the reason. Base-layer frames still
    /// pass through.
    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func encodeFailuresDropMarkedFramesAndLatchTheDecoder() throws {
        let stage = FrameToneMapper(felPlan: Self.felPlan, frameInterval: 1.0 / 24, device: nil)
        let latch = LatchReasons()
        stage.onFELDisable = { latch.append($0) }
        let values = try Self.mappedValues()

        for _ in 0..<FrameToneMapper.maxConsecutiveFailures {
            guard case .drop = stage.begin(try Self.markedBuffer(values: values),
                                           pts: .zero, carriesHDR10Plus: false) else {
                Issue.record("a marked frame that cannot be encoded is dropped, never passed through")
                return
            }
        }
        #expect(stage.disabled?.cause == .failures)
        #expect(stage.stats.failures == FrameToneMapper.maxConsecutiveFailures)
        let reasons = latch.snapshot
        #expect(reasons.count == 1)
        #expect(reasons.first == stage.disabledReason)
        #expect(reasons.first?.hasPrefix("3 consecutive failures") == true)

        guard case .passThrough = stage.begin(try #require(Self.makeBuffer()),
                                              pts: .zero, carriesHDR10Plus: false) else {
            Issue.record("the base layer still passes through after the disable")
            return
        }
        // Disabled: the stage passes everything through, and the host gate drops the marked frames.
        guard case .passThrough = stage.begin(try Self.markedBuffer(values: values),
                                              pts: .zero, carriesHDR10Plus: false) else {
            Issue.record("a marked frame after the disable")
            return
        }
    }

    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func hdr10PlusDisablesWithTheFELReasonAndLatches() throws {
        let stage = FrameToneMapper(felPlan: Self.felPlan, frameInterval: 1.0 / 24, device: nil)
        let latch = LatchReasons()
        stage.onFELDisable = { latch.append($0) }
        let values = try Self.mappedValues()

        guard case .passThrough = stage.begin(try Self.markedBuffer(values: values),
                                              pts: .zero, carriesHDR10Plus: true) else {
            Issue.record("HDR10+ in the stream switches the stage off at once")
            return
        }
        #expect(stage.disabled?.cause == .hdr10Plus)
        #expect(stage.disabledReason
                == "HDR10+ metadata in the stream (the base layer carries it to the display from here)")
        let reasons = latch.snapshot
        #expect(reasons.count == 1)
        #expect(reasons.first == stage.disabledReason)
    }

    /// A marked frame at or below the target goes out as the same buffer with the no-curve handoff
    /// attachments: its own light levels, mastering at the target. No GPU work either way.
    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func noCurveHandoffRewritesTheAttachmentsInPlace() throws {
        let stage = FrameToneMapper(felPlan: Self.felPlan, frameInterval: 1.0 / 24, device: nil)
        let values = try Self.handoffValues()
        let input = try Self.markedBuffer(values: values)
        guard case .ready(let output) = stage.begin(input, pts: .zero, carriesHDR10Plus: false) else {
            Issue.record("a frame below the target takes the no-curve handoff, with no GPU work")
            return
        }
        #expect(output === input)
        #expect(Self.metadata(of: output) == values.hdr10Output(targetPeakNits: Self.felPlan.targetPeakNits))
        #expect(Self.metadata(of: output)?.masteringPeakNits == Self.felPlan.targetPeakNits)
        #expect(stage.disabledReason == nil)
        #expect(stage.stats.framesProcessed == 0, "the handoff costs no GPU time, so it counts no stats")
    }

    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func unknownPeakHandsOffWithUnknownLevelsAtTheTarget() throws {
        let stage = FrameToneMapper(felPlan: Self.felPlan, frameInterval: 1.0 / 24, device: nil)
        let values = DualLayerFrameToneMapMetadata(l1MaxPQ: nil, l1AvgPQ: nil, sourceMaxPQ: 0, composed: true)
        #expect(values.sourcePeak() == nil)
        let input = try Self.markedBuffer(values: values)
        guard case .ready(let output) = stage.begin(input, pts: .zero, carriesHDR10Plus: false) else {
            Issue.record("an unknown peak takes the no-curve handoff")
            return
        }
        let meta = try #require(Self.metadata(of: output))
        #expect(meta.maxCLL == 0 && meta.maxFALL == 0)
        #expect(meta.masteringPeakNits == Self.felPlan.targetPeakNits)
        #expect(stage.delivered == nil, "no measured peak, nothing to publish")
    }

    /// The L1 peak varies frame to frame, so only the first delivery publishes a status — two handoffs
    /// with different peaks publish once, with the first frame's.
    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func onlyTheFirstDeliveryPublishesAStatus() throws {
        let stage = FrameToneMapper(felPlan: Self.felPlan, frameInterval: 1.0 / 24, device: nil)
        let events = EventBox()
        stage.onEvent = { events.append($0) }
        let first = try Self.handoffValues()
        let second = DualLayerFrameToneMapMetadata(l1MaxPQ: 2500, l1AvgPQ: 1200, sourceMaxPQ: 3500,
                                                  composed: true)
        #expect(second.sourcePeak() != nil)
        guard case .ready = stage.begin(try Self.markedBuffer(values: first),
                                        pts: .zero, carriesHDR10Plus: false),
              case .ready = stage.begin(try Self.markedBuffer(values: second),
                                        pts: .zero, carriesHDR10Plus: false) else {
            Issue.record("both frames take the no-curve handoff")
            return
        }
        let peak = try #require(first.sourcePeak())
        #expect(stage.delivered == VideoProcessingStatus(stages: [.toneMap], sourcePeakNits: peak.nits,
                                                         sourcePeak: peak.from,
                                                         targetPeakNits: Self.felPlan.targetPeakNits))
        #expect(events.count(where: { if case .processed = $0 { true } else { false } }) == 1,
                "the first delivery only, not every peak")
    }

    // MARK: - Through the host's pipeline

    @MainActor
    private static func felHost() -> SoftwarePlaybackHost {
        let host = SoftwarePlaybackHost()
        host.dualLayerHDR10Plan = Self.felPlan
        return host
    }

    private static func primedDecoder() -> DualLayerVideoDecoder {
        let decoder = DualLayerVideoDecoder(composer: SucceedingComposer())
        decoder.primeForTesting(enhancementLayer: true)
        return decoder
    }

    @Test
    @MainActor
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func handoffAndBaseLayerFlowThroughTheHost() throws {
        let host = Self.felHost()
        let decoder = Self.primedDecoder()
        let deliveries = BufferDeliveries()
        let handler = host.upscaledFrameHandler(
            { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) },
            decoder: decoder, frameRate: 24)
        #expect(host.frameToneMapper != nil && host.framePipeline != nil)

        let values = try Self.handoffValues()
        let handoff = try Self.markedBuffer(values: values)
        let plain = try #require(Self.makeBuffer())
        handler(handoff, CMTime(value: 0, timescale: 24), nil)
        handler(plain, CMTime(value: 1, timescale: 24), nil)
        host.settleFramePipeline()

        let got = deliveries.snapshot
        try #require(got.count == 2)
        #expect(got[0] === handoff)
        #expect(Self.metadata(of: got[0]) == values.hdr10Output(targetPeakNits: Self.felPlan.targetPeakNits))
        #expect(got[1] === plain)
        #expect(decoder.forcedBaseLayerReason == nil, "mapping and handing off latch nothing")
        decoder.close()
    }

    /// HDR10+ in the stream disables the stage on that frame: the frame itself is dropped by the gate,
    /// the decoder latches to the base layer with the reason, and from there base frames pass while
    /// marked ones are dropped.
    @Test
    @MainActor
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func hdr10PlusThroughTheHostLatchesAndGates() throws {
        let host = Self.felHost()
        let decoder = Self.primedDecoder()
        let deliveries = BufferDeliveries()
        let handler = host.upscaledFrameHandler(
            { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) },
            decoder: decoder, frameRate: 24)
        #expect(host.frameToneMapper != nil)

        handler(try Self.markedBuffer(values: try Self.mappedValues()),
                CMTime(value: 0, timescale: 24), Data([0xFF]))
        host.settleFramePipeline()
        #expect(deliveries.count == 0, "the frame that disables the stage is dropped, not mapped")
        #expect(decoder.forcedBaseLayerReason
                == "HDR10+ metadata in the stream (the base layer carries it to the display from here)")

        let plain = try #require(Self.makeBuffer())
        handler(plain, CMTime(value: 1, timescale: 24), nil)
        host.settleFramePipeline()
        #expect(deliveries.count == 1)
        #expect(deliveries.snapshot.first === plain)

        handler(try Self.markedBuffer(values: try Self.handoffValues()),
                CMTime(value: 2, timescale: 24), nil)
        host.settleFramePipeline()
        #expect(deliveries.count == 1, "marked frames are dropped once the stage is disabled")
        decoder.close()
    }

    // MARK: - Generated HDR10+

    private static let generatingPlan = DualLayerHDR10Plan(width: 64, height: 64, targetPeakNits: 800,
                                                           generatesHDR10Plus: true)

    /// A frame above the target goes out as composed, with a valid HDR10+ message and the master's peak in
    /// its static metadata; the base layer gets none. No GPU work, so this also runs without a device.
    @Test
    @MainActor
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func aGeneratingPlanSendsComposedFramesUnmappedWithHDR10Plus() throws {
        let host = SoftwarePlaybackHost()
        host.dualLayerHDR10Plan = Self.generatingPlan
        let decoder = Self.primedDecoder()
        let deliveries = BufferDeliveries()
        let handler = host.upscaledFrameHandler(
            { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) },
            decoder: decoder, frameRate: 24)
        let stage = try #require(host.frameToneMapper as? FrameToneMapper)

        let values = try Self.mappedValues()
        let composed = try Self.markedBuffer(values: values)
        let plain = try #require(Self.makeBuffer())
        handler(composed, CMTime(value: 0, timescale: 24), nil)
        handler(plain, CMTime(value: 1, timescale: 24), nil)
        host.settleFramePipeline()

        let got = deliveries.snapshot
        try #require(got.count == 2)
        #expect(got[0] === composed, "the display maps it, so the engine must not")
        let payload = try #require(deliveries.hdr10Plus[0])
        let valid = payload.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            return HDR10PlusMetadataScan.validT35(base.assumingMemoryBound(to: UInt8.self), raw.count)
        }
        #expect(valid)
        let mastering = try #require(Self.metadata(of: composed)).masteringPeakNits
        #expect(abs(mastering - values.hdr10Source().masteringPeakNits) < 0.001)
        #expect(got[1] === plain)
        #expect(deliveries.hdr10Plus[1] == nil, "a base-layer frame has no RPU statistics to go with it")
        #expect(stage.delivered?.stages == [], "no tone map ran")
        #expect(stage.disabledReason == nil)
        decoder.close()
    }

    /// The stream's own HDR10+ always wins: the stage stops and the base layer carries it.
    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func aStreamWithItsOwnHDR10PlusGetsNoneGenerated() throws {
        let stage = FrameToneMapper(felPlan: Self.generatingPlan, frameInterval: 1.0 / 24, device: nil)
        guard case .passThrough = stage.begin(try Self.markedBuffer(values: try Self.mappedValues()),
                                              pts: .zero, carriesHDR10Plus: true) else {
            Issue.record("HDR10+ in the stream switches the stage off at once")
            return
        }
        #expect(stage.disabled?.cause == .hdr10Plus)
    }

    /// Stripping would remove the message on the way out, so the frame takes the mapped path instead.
    @Test
    @MainActor
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func strippingHDR10PlusKeepsTheEnginesOwnToneMap() throws {
        let host = SoftwarePlaybackHost()
        host.dualLayerHDR10Plan = Self.generatingPlan
        host.stripsHDR10Plus = true
        let decoder = Self.primedDecoder()
        let deliveries = BufferDeliveries()
        let handler = host.upscaledFrameHandler(
            { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) },
            decoder: decoder, frameRate: 24)
        let handoff = try Self.markedBuffer(values: try Self.handoffValues())
        handler(handoff, CMTime(value: 0, timescale: 24), nil)
        host.settleFramePipeline()
        try #require(deliveries.count == 1)
        #expect(deliveries.hdr10Plus[0] == nil)
        #expect(Self.metadata(of: handoff)?.masteringPeakNits == Self.generatingPlan.targetPeakNits)
        decoder.close()
    }

    /// Failed completions count like encode failures: three switch the stage off, latch the decoder,
    /// and drop every marked frame from there. Deterministic with or without a GPU: without one the
    /// encodes throw before any completion runs.
    @Test
    @MainActor
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func failedCompletionsThroughTheHostLatchTheDecoder() throws {
        let host = Self.felHost()
        let decoder = Self.primedDecoder()
        let deliveries = BufferDeliveries()
        let handler = host.upscaledFrameHandler(
            { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) },
            decoder: decoder, frameRate: 24)
        let stage = try #require(host.frameToneMapper as? FrameToneMapper)
        stage.forcedCommandBufferError = NSError(domain: "FELHostDeliveryTests", code: 1)

        let values = try Self.mappedValues()
        for frame in 0..<FrameToneMapper.maxConsecutiveFailures {
            handler(try Self.markedBuffer(values: values), CMTime(value: Int64(frame), timescale: 24), nil)
        }
        host.settleFramePipeline()
        #expect(deliveries.count == 0)
        #expect(stage.disabled?.cause == .failures)
        #expect(stage.stats.failures == FrameToneMapper.maxConsecutiveFailures)
        #expect(decoder.forcedBaseLayerReason == stage.disabledReason)

        let plain = try #require(Self.makeBuffer())
        handler(plain, CMTime(value: 9, timescale: 24), nil)
        host.settleFramePipeline()
        #expect(deliveries.count == 1)
        #expect(deliveries.snapshot.first === plain)
        decoder.close()
    }
}
#endif
