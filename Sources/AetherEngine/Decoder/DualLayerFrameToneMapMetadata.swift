// Only with the DualLayerDolbyVision trait (off by default).
#if DualLayerDolbyVision
import CoreVideo
import Foundation

/// Per-frame tone-mapping metadata for the FEL-to-HDR10 path on the software host.
///
/// A composed FEL frame is a finished 12-bit reconstruction in a 10-bit container, graded for the
/// master's peak. On a display without Dolby Vision the engine tone maps it to the configured
/// target peak (BT.2390) and presents HDR10. The curve's source peak comes from this frame's own
/// RPU: the L1 `max_pq`, falling back to the RPU's `source_max_pq`. It never comes from the
/// container's L6 MaxCLL, which on Profile 7 base layers is routinely a 9975 placeholder.
///
/// The values travel with the frame, never in a shared cache the delivery path reads back:
/// `separateDualLayers` extracts them from the RPU, `FrameSideDataRing` holds them keyed by
/// canonical PTS, the decoder's `FrameSideData` carries them with a waiting base layer, the
/// `ComposeRequest` carries them onto the compose queue, and the `DeliveredFrame` carries them
/// to `OrderedDelivery.emit`. A bypassed frame (no EL, a stall, a missing RPU, a failed compose)
/// carries none, so metadata can never leak or shift onto an adjacent frame.
struct DualLayerFrameToneMapMetadata: Sendable, Equatable {
    /// The frame's L1 statistics, 12-bit PQ codes. nil when the RPU carries no L1 block, in
    /// which case `sourceMaxPQ` is the fallback. A present 0 is a true reading (a black frame),
    /// not an absent one, and takes the no-curve handoff rather than the fallback.
    var l1MaxPQ: UInt16?
    var l1AvgPQ: UInt16?
    /// The RPU's `source_max_pq`, a 12-bit PQ code. 0 when the RPU names none.
    var sourceMaxPQ: UInt16
    /// The frame's CM2.9 Level 2 creative trim blocks (`DoviL2TrimAnchor`), as many as the RPU
    /// carries (capped by the attachment at `DualLayerToneMapAttachment.maxTrims`). Empty when the
    /// RPU has no L2 blocks, in which case the tone map keeps its base BT.2390 shape. Defaults to
    /// empty so the members stay optional in that order.
    var l2Trims: [DoviL2TrimAnchor] = []
    /// True only on a delivered frame whose pixels went through the composer. Side data and
    /// compose requests carry false; bypass and fallback paths carry no metadata at all.
    var composed: Bool

    /// The peak the BT.2390 curve maps from, in nit, and which value set it. nil when neither
    /// the frame's L1 nor its RPU names a peak; such a frame takes the no-curve handoff.
    func sourcePeak() -> (nits: Double, from: ToneMapSourcePeak)? {
        if let l1MaxPQ {
            return (Self.nits(pq12: l1MaxPQ), .l1Max)
        }
        if sourceMaxPQ > 0 {
            return (Self.nits(pq12: sourceMaxPQ), .sourceMaxPQ)
        }
        return nil
    }

    /// The frame's HDR10 source metadata: MaxCLL from L1 max, MaxFALL from L1 avg (0, unknown,
    /// when the RPU carries no L1), and the RPU's source max as the mastering peak. The mapped
    /// output keeps the light levels through the curve and sets the mastering peak to the target
    /// (`BT2390ToneCurve.outputMetadata`).
    func hdr10Source() -> HDR10StaticMetadata {
        let maxCLL = l1MaxPQ.map { Int(Self.nits(pq12: $0).rounded()) } ?? 0
        let maxFALL = l1AvgPQ.map { Int(Self.nits(pq12: $0).rounded()) } ?? 0
        return HDR10StaticMetadata(maxCLL: maxCLL, maxFALL: max(0, min(maxFALL, max(0, maxCLL))),
                                   masteringPeakNits: Self.nits(pq12: sourceMaxPQ),
                                   masteringMinNits: 0)
    }

    /// The HDR10 static metadata the frame goes out with on the FEL-to-HDR10 path. When the
    /// frame's peak builds a BT.2390 curve to the target, the light levels go through it and the
    /// mastering peak is the target, so the display does not roll the highlights off a second
    /// time. When it does not (the peak is at or below the target, or unknown), the frame takes
    /// the no-curve handoff: the same attachments with the frame's own light levels and the
    /// target as the mastering peak, so the output handoff never depends on whether this frame
    /// needed a curve.
    func hdr10Output(targetPeakNits: Double) -> HDR10StaticMetadata {
        let source = hdr10Source()
        guard let peak = sourcePeak(),
              let curve = BT2390ToneCurve(sourcePeakNits: peak.nits, targetPeakNits: targetPeakNits) else {
            return HDR10StaticMetadata(maxCLL: source.maxCLL, maxFALL: source.maxFALL,
                                       masteringPeakNits: targetPeakNits, masteringMinNits: 0)
        }
        return curve.outputMetadata(from: source)
    }

    /// ST.2084 (PQ) EOTF on a 12-bit code value, in nit.
    static func nits(pq12 code: UInt16) -> Double {
        BT2390ToneCurve.nits(pq: Double(code) / 4095.0)
    }
}

/// The buffer attachment that carries a composed frame's tone-map metadata across the decoder's
/// `onFrame` boundary to the host's tone-mapping stage.
///
/// Engine-internal, never a platform contract: it is attached `.shouldNotPropagate`, so it stays
/// on the `CVPixelBuffer` and never reaches the `IOSurface`, the sample buffer, or the display
/// layer. `OrderedDelivery.emit` sets it on every composed frame and removes it from every
/// bypassed one, since decoder output buffers are recycled from pools and would otherwise carry
/// a previous frame's marker. A malformed payload reads as absent (unmarked), never as a guess.
enum DualLayerToneMapAttachment {
    /// The one key this channel uses. A plain engine string, unrelated to the platform's
    /// undocumented Dolby Vision keys in `DoviDisplayMetadata`.
    static let key = "AetherEngineFELToneMap"

    /// 12 bytes of header — "AETM", version, flags (bit 0: composed), L1 max, L1 avg (0xFFFF when
    /// absent), source max, all big endian — then the trim count and each CM2.9 L2 anchor as four
    /// big-endian 16-bit words (target max, slope, offset, power). Version 1 payloads (the header
    /// alone) read as absent: a frame from an older build in the same process does not exist, so
    /// the version only ever moves forward with the code that writes it.
    private static let magic: [UInt8] = [0x41, 0x45, 0x54, 0x4D]
    private static let version: UInt8 = 2
    private static let absent16: UInt16 = 0xFFFF
    /// The most anchors one payload carries. CM2.9 streams carry a handful; an RPU with more keeps
    /// the lowest-target ones, the ones nearest any realistic display peak.
    static let maxTrims = 8

    static func attach(_ metadata: DualLayerFrameToneMapMetadata, to buffer: CVPixelBuffer) {
        CVBufferSetAttachment(buffer, key as CFString, encode(metadata) as CFData, .shouldNotPropagate)
    }

    static func read(from buffer: CVPixelBuffer) -> DualLayerFrameToneMapMetadata? {
        guard let data = CVBufferCopyAttachment(buffer, key as CFString, nil) as? Data else { return nil }
        return decode(data)
    }

    static func clear(from buffer: CVPixelBuffer) {
        CVBufferRemoveAttachment(buffer, key as CFString)
    }

    static func encode(_ metadata: DualLayerFrameToneMapMetadata) -> Data {
        var bytes = magic
        bytes += [version, metadata.composed ? 1 : 0]
        for value in [metadata.l1MaxPQ ?? absent16, metadata.l1AvgPQ ?? absent16, metadata.sourceMaxPQ] {
            bytes += [UInt8(value >> 8), UInt8(value & 0xFF)]
        }
        // Sorted by target peak so the cap below drops the anchors farthest above any display.
        let trims = Array(metadata.l2Trims.sorted { $0.targetMaxPQ < $1.targetMaxPQ }.prefix(maxTrims))
        bytes += [UInt8(trims.count)]
        for trim in trims {
            for value in [trim.targetMaxPQ, trim.slope, trim.offset, trim.power] {
                bytes += [UInt8(value >> 8), UInt8(value & 0xFF)]
            }
        }
        return Data(bytes)
    }

    static func decode(_ data: Data) -> DualLayerFrameToneMapMetadata? {
        let bytes = [UInt8](data)
        guard bytes.count >= 12,
              Array(bytes[0..<4]) == magic,
              bytes[4] == version,
              bytes[5] <= 1 else { return nil }
        func u16(_ i: Int) -> UInt16 { UInt16(bytes[i]) << 8 | UInt16(bytes[i + 1]) }
        let max = u16(6), avg = u16(8)
        let count = bytes.count > 12 ? Int(bytes[12]) : 0
        guard bytes.count == 13 + count * 8, count <= maxTrims else { return nil }
        var trims: [DoviL2TrimAnchor] = []
        trims.reserveCapacity(count)
        for i in 0..<count {
            let base = 13 + i * 8
            trims.append(DoviL2TrimAnchor(targetMaxPQ: u16(base), slope: u16(base + 2),
                                          offset: u16(base + 4), power: u16(base + 6)))
        }
        return DualLayerFrameToneMapMetadata(
            l1MaxPQ: max == absent16 ? nil : max,
            l1AvgPQ: avg == absent16 ? nil : avg,
            sourceMaxPQ: u16(10),
            l2Trims: trims,
            composed: bytes[5] == 1)
    }
}
#endif
