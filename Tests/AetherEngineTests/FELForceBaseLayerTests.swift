// Only with the DualLayerDolbyVision trait: the composer is not built without it.
#if DualLayerDolbyVision
import Testing
import CoreMedia
import CoreVideo
import Foundation
@testable import AetherEngine

/// `DualLayerVideoDecoder.forceBaseLayer(reason:)`: once the FEL-to-HDR10 tone-mapping stage gives
/// up, the decoder stops composing for the session. Waiting base frames bypass now under their own
/// tickets, queued enhancement frames are dropped, the enhancement decoder is closed and never
/// reopens, and every later frame goes out as its base layer, unmarked. A seek keeps the latch; only
/// `close()` — the next load's fresh decoder — clears it.
@Suite(.serialized, .timeLimit(.minutes(3)))
struct FELForceBaseLayerTests {

    // MARK: - Fixtures

    /// 23.976 fps at 90 kHz, rounded; only monotonic, well-separated keys matter here.
    private static let frameTicks: Int64 = 3754

    private static func pts(_ frame: Int64) -> CMTime {
        CMTime(value: frame * frameTicks, timescale: 90000)
    }

    private static func makeBuffer() -> CVPixelBuffer? {
        var out: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, 64, 64,
                                         kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                                         [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary,
                                         &out)
        return status == kCVReturnSuccess ? out : nil
    }

    /// Hands compositions straight back as composed, so pairing is covered with no GPU.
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

    /// Records what reached `onFrame`, reading the tone-map marker at delivery time.
    private final class MarkerDeliveries: @unchecked Sendable {
        struct Frame {
            let pts: CMTime
            let marker: DualLayerFrameToneMapMetadata?
        }
        private let lock = NSLock()
        private var frames: [Frame] = []
        func record(_ buffer: CVPixelBuffer, _ pts: CMTime, _ hdr10: Data?) {
            let marker = DualLayerToneMapAttachment.read(from: buffer)
            lock.lock()
            frames.append(Frame(pts: pts, marker: marker))
            lock.unlock()
        }
        var snapshot: [Frame] { lock.lock(); defer { lock.unlock() }; return frames }
        var count: Int { lock.lock(); defer { lock.unlock() }; return frames.count }
    }

    private static func decoder(composer: (any FelComposing)? = SucceedingComposer(),
                                recordingInto deliveries: MarkerDeliveries) -> DualLayerVideoDecoder {
        let decoder = DualLayerVideoDecoder(composer: composer)
        decoder.onFrame = { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) }
        decoder.primeForTesting(enhancementLayer: true)
        return decoder
    }

    // MARK: - The latch

    @Test("forceBaseLayer bypasses waiting frames unmarked and latches with its reason")
    func waitingFramesBypassUnmarked() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(recordingInto: deliveries)
        #expect(decoder.forcedBaseLayerReason == nil)
        #expect(decoder.engagesEnhancementLayerForTesting())

        // A base frame with no enhancement layer queued waits for its partner.
        let waiting = try #require(Self.makeBuffer())
        // A stale marker from a recycled pool buffer, as production recycles them.
        DualLayerToneMapAttachment.attach(
            DualLayerFrameToneMapMetadata(l1MaxPQ: 3079, l1AvgPQ: 1500, sourceMaxPQ: 3500, composed: true),
            to: waiting)
        decoder.handleBaseLayerFrame(baseBuffer: waiting, pts: Self.pts(0), hdr10Data: nil)
        #expect(decoder.stateSnapshotForTesting.blQueueCount == 1)

        decoder.forceBaseLayer(reason: "over budget")
        #expect(decoder.forcedBaseLayerReason == "over budget")
        #expect(decoder.stateSnapshotForTesting.forcedBaseLayer)
        #expect(!decoder.engagesEnhancementLayerForTesting())
        #expect(decoder.stateSnapshotForTesting.blQueueCount == 0)

        try await waitFor { deliveries.count == 1 }
        let got = try #require(deliveries.snapshot.first)
        #expect(got.marker == nil, "a bypass carries no tone-map values, and the stale marker is cleared")
        decoder.close()
    }

    @Test("queued enhancement frames are dropped and later ones never pair")
    func enhancementFramesDroppedAfterLatch() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(recordingInto: deliveries)

        // An enhancement frame queued before its base, then the latch.
        decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()), pts: Self.pts(1))
        #expect(decoder.stateSnapshotForTesting.elQueueCount == 1)
        decoder.forceBaseLayer(reason: "3 consecutive failures")
        #expect(decoder.stateSnapshotForTesting.elQueueCount == 0)

        // A late enhancement frame decoded from a packet fed before the latch is dropped quietly.
        decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()), pts: Self.pts(2))
        #expect(decoder.stateSnapshotForTesting.elQueueCount == 0)

        // And the base layer flows on as unmarked single-layer bypasses.
        decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()), pts: Self.pts(2), hdr10Data: nil)
        try await waitFor { deliveries.count == 1 }
        #expect(deliveries.snapshot.first?.marker == nil)
        decoder.close()
    }

    @Test("a second call keeps the first reason")
    func secondCallKeepsFirstReason() {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(recordingInto: deliveries)
        decoder.forceBaseLayer(reason: "over budget")
        decoder.forceBaseLayer(reason: "HDR10+ metadata in the stream")
        #expect(decoder.forcedBaseLayerReason == "over budget")
        decoder.close()
    }

    @Test("a seek keeps the latch")
    func flushKeepsLatch() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(recordingInto: deliveries)
        decoder.forceBaseLayer(reason: "over budget")
        decoder.flush()
        #expect(decoder.forcedBaseLayerReason == "over budget")
        #expect(decoder.stateSnapshotForTesting.forcedBaseLayer)
        #expect(!decoder.engagesEnhancementLayerForTesting())

        // Post-seek frames still go out as the base layer, unmarked.
        decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()), pts: Self.pts(9), hdr10Data: nil)
        try await waitFor { deliveries.count == 1 }
        #expect(deliveries.snapshot.first?.marker == nil)
        decoder.close()
    }

    @Test("close clears the latch, so the next load starts unlatched")
    func closeClearsLatch() {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(recordingInto: deliveries)
        decoder.forceBaseLayer(reason: "over budget")
        #expect(decoder.stateSnapshotForTesting.forcedBaseLayer)
        decoder.close()
        #expect(decoder.forcedBaseLayerReason == nil)
        #expect(!decoder.stateSnapshotForTesting.forcedBaseLayer)
    }
}
#endif
