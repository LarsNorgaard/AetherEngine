// Only with the DualLayerDolbyVision trait: the composer is not built without it.
#if DualLayerDolbyVision
import Testing
import CoreMedia
import CoreVideo
import Foundation
import AetherLibavutil
@testable import AetherEngine

/// The FEL-to-HDR10 output policy: every frame on the path goes out with the Dolby Vision RPU and
/// compatibility attachments removed, composed frames carry the HDR10 static metadata of their
/// mapped ceiling, and the route reports HDR10. A frame whose peak needs no curve takes the exact
/// same handoff (stripped, HDR10 metadata, HDR10 route) rather than short-circuiting out of it.
@Suite(.serialized, .timeLimit(.minutes(3)))
struct FELHDR10OutputPolicyTests {

    // MARK: - Fixtures

    private static func makeBuffer() -> CVPixelBuffer? {
        var out: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, 64, 64,
                                         kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                                         [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary,
                                         &out)
        return status == kCVReturnSuccess ? out : nil
    }

    private static func toneMap(l1Max: UInt16? = 3079, l1Avg: UInt16? = 1500,
                                sourceMax: UInt16 = 3500) -> DualLayerFrameToneMapMetadata {
        DualLayerFrameToneMapMetadata(l1MaxPQ: l1Max, l1AvgPQ: l1Avg, sourceMaxPQ: sourceMax,
                                      composed: true)
    }

    private final class BufferDeliveries: @unchecked Sendable {
        private let lock = NSLock()
        private var buffers: [CVPixelBuffer] = []
        func record(_ buffer: CVPixelBuffer, _ pts: CMTime, _ hdr10: Data?) {
            lock.lock()
            buffers.append(buffer)
            lock.unlock()
        }
        var snapshot: [CVPixelBuffer] { lock.lock(); defer { lock.unlock() }; return buffers }
        var count: Int { lock.lock(); defer { lock.unlock() }; return buffers.count }
    }

    private static func attachments(of buffer: CVPixelBuffer) -> [String: Any] {
        CVBufferCopyAttachments(buffer, .shouldPropagate) as? [String: Any] ?? [:]
    }

    // MARK: - Output metadata rule

    @Test("a frame above the target maps its light levels and masters at the target")
    func mappedOutputMetadata() {
        let values = Self.toneMap(l1Max: 3079, l1Avg: 1500, sourceMax: 3500)
        let peak = values.sourcePeak()!.nits
        let target = peak / 2
        let out = values.hdr10Output(targetPeakNits: target)
        let source = values.hdr10Source()
        // The mapped ceiling, not the master's: the display must not roll off a second time.
        #expect(out.masteringPeakNits == target)
        #expect(out.maxCLL < source.maxCLL && out.maxCLL > 0)
        #expect(out.maxFALL <= out.maxCLL)
        // The same values the tone-map stage writes from its own curve.
        let curve = BT2390ToneCurve(sourcePeakNits: peak, targetPeakNits: target)!
        #expect(out == curve.outputMetadata(from: source))
    }

    @Test("a frame at or below the target keeps its levels and still masters at the target")
    func noCurveOutputMetadata() {
        let values = Self.toneMap(l1Max: 2081, l1Avg: 1500, sourceMax: 3500)
        let peak = values.sourcePeak()!.nits
        let target = peak * 2
        #expect(BT2390ToneCurve(sourcePeakNits: peak, targetPeakNits: target) == nil)
        let out = values.hdr10Output(targetPeakNits: target)
        let source = values.hdr10Source()
        // No highlight compression, but the same handoff: HDR10 metadata mastering at the target.
        #expect(out.maxCLL == source.maxCLL && out.maxFALL == source.maxFALL)
        #expect(out.masteringPeakNits == target)
        #expect(out.masteringMinNits == 0)
    }

    @Test("an unknown peak masters at the target with unknown light levels")
    func unknownPeakOutputMetadata() {
        let values = DualLayerFrameToneMapMetadata(l1MaxPQ: nil, l1AvgPQ: nil, sourceMaxPQ: 0,
                                                   composed: true)
        #expect(values.sourcePeak() == nil)
        let out = values.hdr10Output(targetPeakNits: 800)
        #expect(out.maxCLL == 0 && out.maxFALL == 0)
        #expect(out.masteringPeakNits == 800)
    }

    // MARK: - Delivery stripping

    @Test("HDR10 mode removes the Dolby Vision attachments from every frame")
    func hdr10ModeStripsEveryFrame() async throws {
        let delivery = OrderedDelivery(maxFramesInFlight: 3, maxLayerSkew: 3, label: "test.fel-hdr10.strip")
        delivery.setHDR10Output(true)
        let deliveries = BufferDeliveries()
        delivery.setOnFrame { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) }

        // A composed frame and a bypass, each carrying stale Dolby Vision attachments the way a
        // recycled pool buffer would.
        let composed = try #require(Self.makeBuffer())
        let bypass = try #require(Self.makeBuffer())
        for buffer in [composed, bypass] {
            CVBufferSetAttachment(buffer, DoviDisplayMetadata.rpuDataKey as CFString,
                                  Data([1, 2, 3]) as CFData, .shouldPropagate)
            CVBufferSetAttachment(buffer, DoviDisplayMetadata.compatibilityIDKey as CFString,
                                  "1" as CFString, .shouldPropagate)
        }
        let nal: [UInt8] = [0x7C, 0x01, 0x19, 0x42]
        delivery.fulfil(ticket: 0, epoch: 0,
                        DeliveredFrame(buffer: SendableBuffer(value: composed), pts: .zero, hdr10Data: nil,
                                       dmNAL: nal, toneMap: Self.toneMap()))
        delivery.fulfil(ticket: 1, epoch: 0,
                        DeliveredFrame(buffer: SendableBuffer(value: bypass), pts: .zero, hdr10Data: nil,
                                       dmNAL: nal, toneMap: nil))
        try await waitFor { deliveries.count == 2 }
        let got = deliveries.snapshot
        #expect(got.count == 2)
        for buffer in got {
            let attachments = Self.attachments(of: buffer)
            #expect(attachments[DoviDisplayMetadata.rpuDataKey] == nil)
            #expect(attachments[DoviDisplayMetadata.compatibilityIDKey] == nil)
        }
        // The composed frame is still marked for the tone-mapping stage; the bypass is not.
        #expect(DualLayerToneMapAttachment.read(from: got[0])?.composed == true)
        #expect(DualLayerToneMapAttachment.read(from: got[1]) == nil)
    }

    @Test("stripping leaves colour tags and HDR10 metadata intact")
    func strippingPreservesHDR10Signaling() async throws {
        let delivery = OrderedDelivery(maxFramesInFlight: 3, maxLayerSkew: 3, label: "test.fel-hdr10.tags")
        delivery.setHDR10Output(true)
        let deliveries = BufferDeliveries()
        delivery.setOnFrame { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) }

        let buffer = try #require(Self.makeBuffer())
        CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey,
                              kCVImageBufferColorPrimaries_ITU_R_2020, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey,
                              kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey,
                              kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
        let mastering = HDR10StaticMetadata(maxCLL: 800, maxFALL: 400, masteringPeakNits: 800,
                                            masteringMinNits: 0)
        CVBufferSetAttachment(buffer, kCVImageBufferMasteringDisplayColorVolumeKey,
                              mastering.masteringDisplayColorVolume as CFData, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferContentLightLevelInfoKey,
                              mastering.contentLightLevel as CFData, .shouldPropagate)
        CVBufferSetAttachment(buffer, DoviDisplayMetadata.rpuDataKey as CFString,
                              Data([1, 2, 3]) as CFData, .shouldPropagate)
        delivery.fulfil(ticket: 0, epoch: 0,
                        DeliveredFrame(buffer: SendableBuffer(value: buffer), pts: .zero, hdr10Data: nil,
                                       dmNAL: [0x7C, 0x01, 0x19], toneMap: Self.toneMap()))
        try await waitFor { deliveries.count == 1 }
        let got = try #require(deliveries.snapshot.first)
        let attachments = Self.attachments(of: got)
        #expect(attachments[DoviDisplayMetadata.rpuDataKey] == nil)
        #expect(attachments[kCVImageBufferColorPrimariesKey as String] as? String
            == kCVImageBufferColorPrimaries_ITU_R_2020 as String)
        #expect(attachments[kCVImageBufferTransferFunctionKey as String] as? String
            == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String)
        #expect(attachments[kCVImageBufferYCbCrMatrixKey as String] as? String
            == kCVImageBufferYCbCrMatrix_ITU_R_2020 as String)
        #expect(attachments[kCVImageBufferMasteringDisplayColorVolumeKey as String] as? Data
            == mastering.masteringDisplayColorVolume)
        #expect(attachments[kCVImageBufferContentLightLevelInfoKey as String] as? Data
            == mastering.contentLightLevel)
    }

    @Test("Dolby Vision mode still attaches the RPU")
    func dolbyVisionModeUnchanged() async throws {
        let delivery = OrderedDelivery(maxFramesInFlight: 3, maxLayerSkew: 3, label: "test.fel-hdr10.dv")
        let deliveries = BufferDeliveries()
        delivery.setOnFrame { buffer, pts, hdr10 in deliveries.record(buffer, pts, hdr10) }
        let buffer = try #require(Self.makeBuffer())
        let nal: [UInt8] = [0x7C, 0x01, 0x19, 0x42]
        delivery.fulfil(ticket: 0, epoch: 0,
                        DeliveredFrame(buffer: SendableBuffer(value: buffer), pts: .zero, hdr10Data: nil,
                                       dmNAL: nal, toneMap: Self.toneMap()))
        try await waitFor { deliveries.count == 1 }
        let got = try #require(deliveries.snapshot.first)
        let attachments = Self.attachments(of: got)
        #expect(attachments[DoviDisplayMetadata.rpuDataKey] as? Data == Data(nal.dropFirst(2)))
        #expect(attachments[DoviDisplayMetadata.compatibilityIDKey] as? String == "1")
    }

    // MARK: - Route reporting

    @Test("a dual-layer decoder in HDR10 mode attaches no Dolby Vision RPU")
    func routeReportsHDR10() {
        let plain = DualLayerVideoDecoder(composer: nil)
        #expect(SoftwarePlaybackHost.dualLayerAttachesDolbyVisionRPU(plain))
        let hdr10 = DualLayerVideoDecoder(composer: nil)
        hdr10.hdr10OutputTargetPeakNits = 800
        #expect(!SoftwarePlaybackHost.dualLayerAttachesDolbyVisionRPU(hdr10))
        #expect(!SoftwarePlaybackHost.dualLayerAttachesDolbyVisionRPU(HardwareVideoDecoder()))
        // PQ without an RPU presents HDR10.
        #expect(AetherEngine.softwareRouteVideoFormat(transfer: AVCOL_TRC_SMPTE2084,
                                                     attachesDolbyVisionRPU: false) == .hdr10)
        plain.close()
        hdr10.close()
    }
}
#endif
