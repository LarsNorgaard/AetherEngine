// Only with the DualLayerDolbyVision trait: the composer is not built without it.
#if DualLayerDolbyVision
import Testing
import CoreMedia
import CoreVideo
import Foundation
@testable import AetherEngine

/// The FEL-to-HDR10 tone-map metadata stays bound to its exact frame from the RPU to the
/// delivered buffer: extraction keys it by canonical PTS, the side-data ring and the decoder's
/// `FrameSideData` carry it with the frame's ticket, the compose request carries it onto the
/// compose queue, and only a frame the composer actually produced is delivered marked. Dropped
/// frames, EL stalls, missing RPUs and every bypass path deliver unmarked, so metadata never
/// leaks or shifts onto an adjacent frame.
@Suite(.serialized, .timeLimit(.minutes(3)))
struct FELToneMapMetadataCorrelationTests {

    // MARK: - Fixtures

    /// 23.976 fps at 90 kHz, rounded; only monotonic, well-separated keys matter here.
    private static let frameTicks: Int64 = 3754

    private static func pts(_ frame: Int64, offsetTicks: Int64 = 0) -> CMTime {
        CMTime(value: frame * frameTicks + offsetTicks, timescale: 90000)
    }

    private static func makeBuffer() -> CVPixelBuffer? {
        var out: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, 64, 64,
                                         kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                                         [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary,
                                         &out)
        return status == kCVReturnSuccess ? out : nil
    }

    private static func toneMap(l1Max: UInt16? = 2081, l1Avg: UInt16? = 1500,
                                sourceMax: UInt16 = 3079) -> DualLayerFrameToneMapMetadata {
        DualLayerFrameToneMapMetadata(l1MaxPQ: l1Max, l1AvgPQ: l1Avg, sourceMaxPQ: sourceMax,
                                      composed: false)
    }

    /// Hands compositions straight back as composed, so pairing and delivery are covered with no GPU.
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

    /// Refuses every composition, so frames fall back to the base layer.
    private final class FailingComposer: FelComposing, @unchecked Sendable {
        func acquireSlot() {}
        func acquireSlot(timeout: DispatchTime) -> Bool { true }
        func releaseSlot() {}
        func flush() {}
        func composeAsync(baseBuffer: CVPixelBuffer, enhancementBuffer: CVPixelBuffer,
                          params: DoviMetalParams, frameIndex: UInt32,
                          completion: @escaping @Sendable (CVPixelBuffer?) -> Void) {
            completion(nil)
        }
        func composeAsyncWithAcquiredSlot(baseBuffer: CVPixelBuffer, enhancementBuffer: CVPixelBuffer,
                                          params: DoviMetalParams, frameIndex: UInt32,
                                          completion: @escaping @Sendable (CVPixelBuffer?) -> Void) {
            completion(nil)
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

    private static func decoder(composer: any FelComposing,
                                recordingInto deliveries: MarkerDeliveries) -> DualLayerVideoDecoder {
        let decoder = DualLayerVideoDecoder(composer: composer)
        decoder.onFrame = { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) }
        decoder.primeForTesting(enhancementLayer: true)
        return decoder
    }

    private static func params() -> DoviMetalParams {
        var p = DoviMetalParams()
        p.blWidth = 64; p.blHeight = 64; p.elWidth = 64; p.elHeight = 64
        return p
    }

    // MARK: - Source peak selection

    @Test("the source peak is the frame L1 max, else the RPU source max, else nothing")
    func sourcePeakSelection() {
        // L1 wins over the source max.
        let l1 = Self.toneMap(l1Max: 2081, sourceMax: 3079).sourcePeak()
        #expect(l1?.from == .l1Max)
        #expect(abs((l1?.nits ?? 0) - DualLayerFrameToneMapMetadata.nits(pq12: 2081)) < 0.001)
        // No L1 block: the source max is the fallback.
        let fallback = Self.toneMap(l1Max: nil, l1Avg: nil, sourceMax: 3079).sourcePeak()
        #expect(fallback?.from == .sourceMaxPQ)
        #expect(abs((fallback?.nits ?? 0) - DualLayerFrameToneMapMetadata.nits(pq12: 3079)) < 0.001)
        // Neither: no peak, so the frame takes the no-curve handoff.
        #expect(Self.toneMap(l1Max: nil, l1Avg: nil, sourceMax: 0).sourcePeak() == nil)
    }

    @Test("an L1 max of zero is a true black frame, not a missing one")
    func zeroL1MaxIsNotAbsent() {
        let peak = Self.toneMap(l1Max: 0, l1Avg: 0, sourceMax: 3079).sourcePeak()
        #expect(peak?.from == .l1Max)
        #expect(peak?.nits == 0)
    }

    @Test("12-bit PQ codes convert to nit on ST.2084")
    func pqCodeConversion() {
        #expect(DualLayerFrameToneMapMetadata.nits(pq12: 0) == 0)
        #expect(abs(DualLayerFrameToneMapMetadata.nits(pq12: 4095) - 10_000) < 1)
        let mid = DualLayerFrameToneMapMetadata.nits(pq12: 2081)
        #expect(mid > 0 && mid < 10_000)
        #expect(DualLayerFrameToneMapMetadata.nits(pq12: 2080) < mid)
    }

    @Test("the HDR10 source metadata comes only from L1 and the source max, never L6")
    func hdr10SourceValues() {
        // The API takes no container light level: MaxCLL is L1 max, MaxFALL is L1 avg, the
        // mastering peak is the RPU source max.
        let source = Self.toneMap(l1Max: 2081, l1Avg: 1500, sourceMax: 3079).hdr10Source()
        #expect(source.maxCLL == Int(DualLayerFrameToneMapMetadata.nits(pq12: 2081).rounded()))
        #expect(source.maxFALL == Int(DualLayerFrameToneMapMetadata.nits(pq12: 1500).rounded()))
        #expect(source.masteringPeakNits == DualLayerFrameToneMapMetadata.nits(pq12: 3079))
        #expect(source.masteringMinNits == 0)
        // No L1: unknown light levels, source max still known.
        let unknown = Self.toneMap(l1Max: nil, l1Avg: nil, sourceMax: 3079).hdr10Source()
        #expect(unknown.maxCLL == 0 && unknown.maxFALL == 0)
        // MaxFALL never exceeds MaxCLL.
        let clamped = Self.toneMap(l1Max: 1500, l1Avg: 2081, sourceMax: 3079).hdr10Source()
        #expect(clamped.maxFALL == clamped.maxCLL)
    }

    // MARK: - Attachment codec

    @Test("the marker round-trips through the buffer attachment")
    func markerRoundTrip() throws {
        let buffer = try #require(Self.makeBuffer())
        let values = Self.toneMap(l1Max: 2081, l1Avg: 1500, sourceMax: 3079)
        var marked = values
        marked.composed = true
        DualLayerToneMapAttachment.attach(marked, to: buffer)
        #expect(DualLayerToneMapAttachment.read(from: buffer) == marked)
        // Absent L1 and an unknown source max survive too.
        let sparse = DualLayerFrameToneMapMetadata(l1MaxPQ: nil, l1AvgPQ: nil, sourceMaxPQ: 0,
                                                   composed: true)
        DualLayerToneMapAttachment.attach(sparse, to: buffer)
        #expect(DualLayerToneMapAttachment.read(from: buffer) == sparse)
        // The active area and the scene start, each without the other.
        var barred = values
        barred.activeArea = DoviActiveArea(left: 2, right: 4, top: 276, bottom: 278)
        DualLayerToneMapAttachment.attach(barred, to: buffer)
        #expect(DualLayerToneMapAttachment.read(from: buffer) == barred)
        var cut = marked
        cut.sceneRefresh = true
        DualLayerToneMapAttachment.attach(cut, to: buffer)
        #expect(DualLayerToneMapAttachment.read(from: buffer) == cut)
    }

    @Test("the active area gives the picture between the bars, or nothing when there are none")
    func activeAreaPicture() throws {
        let letterbox = try #require(DoviActiveArea(left: 0, right: 0, top: 276, bottom: 276)
            .picture(width: 3840, height: 2160))
        #expect([letterbox.x, letterbox.y, letterbox.width, letterbox.height] == [0, 276, 3840, 1608])
        // An odd offset moves inward to the next even position.
        let odd = try #require(DoviActiveArea(left: 3, right: 5, top: 1, bottom: 0).picture(width: 100, height: 60))
        #expect([odd.x, odd.y, odd.width, odd.height] == [4, 2, 91, 58])
        #expect(DoviActiveArea(left: 0, right: 0, top: 0, bottom: 0).picture(width: 3840, height: 2160) == nil)
        #expect(DoviActiveArea(left: 0, right: 0, top: 1080, bottom: 1080).picture(width: 3840, height: 2160) == nil)
        #expect(DoviActiveArea(left: 65_535, right: 0, top: 0, bottom: 0).picture(width: 3840, height: 2160) == nil)
    }

    @Test("a malformed marker reads as absent, never as a guess")
    func malformedMarkerReadsAbsent() throws {
        let buffer = try #require(Self.makeBuffer())
        #expect(DualLayerToneMapAttachment.read(from: buffer) == nil)
        for payload in [Data(),
                        Data([0x41, 0x45, 0x54, 0x4D, 0x01]),
                        Data([0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x08, 0x21, 0x05, 0xDC, 0x0C, 0x07]),
                        Data([0x41, 0x45, 0x54, 0x4D, 0x02, 0x01, 0x08, 0x21, 0x05, 0xDC, 0x0C, 0x07]),
                        Data([0x41, 0x45, 0x54, 0x4D, 0x01, 0x02, 0x08, 0x21, 0x05, 0xDC, 0x0C, 0x07]),
                        Data([0x41, 0x45, 0x54, 0x4D, 0x01, 0x01, 0x08, 0x21, 0x05, 0xDC, 0x0C, 0x07, 0x00])] {
            CVBufferSetAttachment(buffer, DualLayerToneMapAttachment.key as CFString, payload as CFData,
                                  .shouldNotPropagate)
            #expect(DualLayerToneMapAttachment.read(from: buffer) == nil)
        }
    }

    @Test("clearing removes the marker and it never propagates")
    func markerClearAndPropagation() throws {
        let buffer = try #require(Self.makeBuffer())
        var marked = Self.toneMap()
        marked.composed = true
        DualLayerToneMapAttachment.attach(marked, to: buffer)
        #expect(DualLayerToneMapAttachment.read(from: buffer) != nil)
        let propagating = CVBufferCopyAttachments(buffer, .shouldPropagate) as? [String: Any] ?? [:]
        #expect(propagating[DualLayerToneMapAttachment.key] == nil)
        DualLayerToneMapAttachment.clear(from: buffer)
        #expect(DualLayerToneMapAttachment.read(from: buffer) == nil)
    }

    // MARK: - Ring

    @Test("tone-map values are stored, found and removed like the other side data")
    func ringToneMap() {
        var ring = FrameSideDataRing()
        let values = Self.toneMap()
        ring.insert(key: 10_000, params: DoviMetalParams(), dmNAL: [0x01], toneMap: values)
        #expect(ring.toneMapCount == 1)
        #expect(ring.find(key: 10_150)?.toneMap == values)
        #expect(ring.find(key: 10_301)?.toneMap == nil)
        #expect(ring.removeToneMap(key: 10_050) == values)
        #expect(ring.toneMapCount == 0)
        #expect(ring.removeToneMap(key: 10_000) == nil)
        // The other fields are untouched by the tone-map removal.
        #expect(ring.paramsCount == 1 && ring.dmNALCount == 1)
    }

    @Test("an insert for an existing key updates the tone-map values in place")
    func ringUpdateInPlace() {
        var ring = FrameSideDataRing()
        ring.insert(key: 10_000, params: DoviMetalParams(), toneMap: Self.toneMap(l1Max: 1000))
        ring.insert(key: 10_000, toneMap: Self.toneMap(l1Max: 2000))
        #expect(ring.count == 1)
        #expect(ring.find(key: 10_000)?.toneMap?.l1MaxPQ == 2000)
        #expect(ring.paramsCount == 1)
    }

    // MARK: - Decoder correlation

    @Test("a composed frame is delivered marked with its own frame L1")
    func composedFrameMarkedWithOwnL1() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(composer: SucceedingComposer(), recordingInto: deliveries)
        defer { decoder.close() }
        decoder.seedRPUForTesting(pts: Self.pts(0), params: Self.params(), displayMetadataNAL: [0x7C, 0x01],
                                  toneMap: Self.toneMap(l1Max: 2081, l1Avg: 1500, sourceMax: 3079))
        decoder.seedRPUForTesting(pts: Self.pts(1), params: Self.params(), displayMetadataNAL: [0x7C, 0x01],
                                  toneMap: Self.toneMap(l1Max: 2500, l1Avg: 1600, sourceMax: 3079))
        for frame in 0..<2 {
            decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()),
                                                pts: Self.pts(Int64(frame)))
            decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()),
                                         pts: Self.pts(Int64(frame)), hdr10Data: nil)
        }
        try await waitFor { deliveries.count == 2 }
        let got = deliveries.snapshot
        #expect(got.count == 2)
        #expect(got[0].marker?.composed == true)
        #expect(got[0].marker?.l1MaxPQ == 2081 && got[0].marker?.l1AvgPQ == 1500)
        #expect(got[1].marker?.composed == true)
        #expect(got[1].marker?.l1MaxPQ == 2500 && got[1].marker?.l1AvgPQ == 1600)
    }

    @Test("pairing order does not move metadata between frames")
    func pairingOrderKeepsMetadataOnItsFrame() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(composer: SucceedingComposer(), recordingInto: deliveries)
        defer { decoder.close() }
        for frame in 0..<4 {
            decoder.seedRPUForTesting(pts: Self.pts(Int64(frame)), params: Self.params(),
                                      displayMetadataNAL: [0x7C, 0x01],
                                      toneMap: Self.toneMap(l1Max: UInt16(2000 + frame * 100),
                                                            l1Avg: 1500, sourceMax: 3079))
        }
        // Frames 0 and 3 pair base-first, 1 and 2 enhancement-first.
        for frame in [0, 3] {
            decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()),
                                         pts: Self.pts(Int64(frame)), hdr10Data: nil)
        }
        for frame in [1, 2] {
            decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()),
                                                pts: Self.pts(Int64(frame)))
        }
        for frame in [0, 3] {
            decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()),
                                                pts: Self.pts(Int64(frame)))
        }
        for frame in [1, 2] {
            decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()),
                                         pts: Self.pts(Int64(frame)), hdr10Data: nil)
        }
        try await waitFor { deliveries.count == 4 }
        let got = deliveries.snapshot
        #expect(got.count == 4)
        for frame in got {
            let index = Int(frame.pts.value / Self.frameTicks)
            #expect(frame.marker?.composed == true)
            #expect(frame.marker?.l1MaxPQ == UInt16(2000 + index * 100))
        }
    }

    @Test("a use_prev frame borrows the previous frame tone map with its mapping")
    func usePreviousBorrowsToneMap() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(composer: SucceedingComposer(), recordingInto: deliveries)
        defer { decoder.close() }
        var first = Self.toneMap(l1Max: 2081, l1Avg: 1500, sourceMax: 3079)
        first.sceneRefresh = true
        decoder.seedRPUForTesting(pts: Self.pts(0), params: Self.params(), displayMetadataNAL: [0x7C, 0x01],
                                  toneMap: first)
        decoder.seedRPUForTesting(pts: Self.pts(1), params: nil, displayMetadataNAL: nil, usesPrevious: true)
        for frame in 0..<2 {
            decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()),
                                                pts: Self.pts(Int64(frame)))
            decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()),
                                         pts: Self.pts(Int64(frame)), hdr10Data: nil)
        }
        try await waitFor { deliveries.count == 2 }
        let got = deliveries.snapshot
        #expect(got.count == 2)
        #expect(got[1].marker?.composed == true)
        #expect(got[1].marker?.l1MaxPQ == 2081 && got[1].marker?.l1AvgPQ == 1500)
        #expect(got[0].marker?.sceneRefresh == true)
        #expect(got[1].marker?.sceneRefresh == false, "the scene starts once, at the frame that says so")
    }

    @Test("a missing RPU borrows the tone map for three frames, then bypasses unmarked")
    func missingRPUBorrowsThenBypasses() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(composer: SucceedingComposer(), recordingInto: deliveries)
        defer { decoder.close() }
        decoder.seedRPUForTesting(pts: Self.pts(0), params: Self.params(), displayMetadataNAL: [0x7C, 0x01],
                                  toneMap: Self.toneMap(l1Max: 2081, l1Avg: 1500, sourceMax: 3079))
        for frame in 1..<6 {
            decoder.seedRPUForTesting(pts: Self.pts(Int64(frame)), params: nil, displayMetadataNAL: nil)
        }
        for frame in 0..<6 {
            decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()),
                                                pts: Self.pts(Int64(frame)))
            decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()),
                                         pts: Self.pts(Int64(frame)), hdr10Data: nil)
        }
        try await waitFor { deliveries.count == 6 }
        let got = deliveries.snapshot
        #expect(got.count == 6)
        // Frames 1 to 3 borrow the parameters and the tone map; 4 and 5 have neither and bypass.
        for i in 1...3 {
            #expect(got[i].marker?.l1MaxPQ == 2081, "frame \(i) keeps the borrowed tone map")
        }
        #expect(got[4].marker == nil && got[5].marker == nil)
    }

    @Test("a failed composition falls back to the base layer unmarked")
    func failedComposeDeliversUnmarked() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(composer: FailingComposer(), recordingInto: deliveries)
        defer { decoder.close() }
        decoder.seedRPUForTesting(pts: Self.pts(0), params: Self.params(), displayMetadataNAL: [0x7C, 0x01],
                                  toneMap: Self.toneMap())
        decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()), pts: Self.pts(0))
        decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()), pts: Self.pts(0),
                                     hdr10Data: nil)
        try await waitFor { deliveries.count == 1 }
        #expect(deliveries.snapshot.count == 1)
        #expect(deliveries.snapshot.first?.marker == nil)
    }

    @Test("a frame whose enhancement layer never arrives bypasses unmarked and shifts nothing")
    func stalledEnhancementLayerBypassesUnmarked() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(composer: SucceedingComposer(), recordingInto: deliveries)
        defer { decoder.close() }
        for frame in 0..<5 {
            decoder.seedRPUForTesting(pts: Self.pts(Int64(frame)), params: Self.params(),
                                      displayMetadataNAL: [0x7C, 0x01],
                                      toneMap: Self.toneMap(l1Max: UInt16(2000 + frame * 100),
                                                            l1Avg: 1500, sourceMax: 3079))
        }
        // Frame 1 gets no enhancement layer; with no render clock it bypasses once three newer
        // base-layer frames have arrived.
        for frame in 0..<5 {
            if frame != 1 {
                decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()),
                                                    pts: Self.pts(Int64(frame)))
            }
            decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()),
                                         pts: Self.pts(Int64(frame)), hdr10Data: nil)
        }
        try await waitFor { deliveries.count == 5 }
        let got = deliveries.snapshot
        #expect(got.count == 5)
        for frame in got {
            let index = Int(frame.pts.value / Self.frameTicks)
            if index == 1 {
                #expect(frame.marker == nil)
            } else {
                #expect(frame.marker?.composed == true)
                #expect(frame.marker?.l1MaxPQ == UInt16(2000 + index * 100))
            }
        }
    }

    @Test("a flush drops the borrowed tone map with the rest of the side data")
    func flushDropsBorrowedToneMap() async throws {
        let deliveries = MarkerDeliveries()
        let decoder = Self.decoder(composer: SucceedingComposer(), recordingInto: deliveries)
        defer { decoder.close() }
        decoder.seedRPUForTesting(pts: Self.pts(0), params: Self.params(), displayMetadataNAL: [0x7C, 0x01],
                                  toneMap: Self.toneMap(l1Max: 2081))
        decoder.flush()
        // After the flush there is nothing to borrow: a frame with no RPU of its own bypasses.
        decoder.seedRPUForTesting(pts: Self.pts(10), params: nil, displayMetadataNAL: nil)
        decoder.handleEnhancementLayerFrame(elBuffer: try #require(Self.makeBuffer()), pts: Self.pts(10))
        decoder.handleBaseLayerFrame(baseBuffer: try #require(Self.makeBuffer()), pts: Self.pts(10),
                                     hdr10Data: nil)
        try await waitFor { deliveries.count == 1 }
        #expect(deliveries.snapshot.first?.marker == nil)
    }
}
#endif
