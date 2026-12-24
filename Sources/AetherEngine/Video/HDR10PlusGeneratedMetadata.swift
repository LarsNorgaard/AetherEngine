import Foundation
import AetherLibavutil

/// Generated ST 2094-40 (HDR10+) dynamic metadata for a frame the engine composed itself.
///
/// A Dolby Vision title without HDR10+ in its base layer arrives on the software host's FEL route
/// as a composed frame plus the RPU's own scene statistics, and the display gets static HDR10
/// only: its tone mapping then has no per-scene guidance. This generator turns the RPU's Level 1
/// statistics into the ST 2094-40 (application type 4) message the same display would have
/// received from an HDR10+ stream, in the shape `kCMSampleAttachmentKey_HDR10PlusPerFrameData`
/// documents: the registered T.35 bytes from the country code (0xB5) on, ready for
/// `SampleBufferRenderer` to attach to the frame. An HDR10+ receiver (the TV) then tone maps each
/// scene from its own statistics, the receiver-applies-it-once contract CB1's HDR10+ recipe
/// states for generated metadata.
///
/// Level 1 only, one processing window (the whole frame): `MaxSCL` and `AverageMaxRGB` from the
/// RPU's L1 `max_pq` / `avg_pq`, as normalized linear light with 1 equal to 10000 nit — ST 2094-40's
/// 0.00001-step unit, which `AVDynamicHDRPlus` carries as rationals over 100000, and the wire holds
/// as 17-bit codes (a tenth of a nit each). No distribution percentiles, no L2 tone-mapping curve:
/// with `tone_mapping_flag` 0 the receiver applies its own scene curve from the statistics. A
/// generated Bezier curve (CB1's fit) is a later chunk; this one reports the scene and leaves the
/// mapping to the display.
///
/// The output is validated with the engine's own complete ST 2094-40 validation
/// (`HDR10PlusMetadataScan.validT35`, the same check a stream's metadata must pass) before it
/// leaves, so a message that would not survive the scan is never attached to a frame.
enum HDR10PlusGeneratedMetadata {

    /// The field scale of `maxscl` / `average_maxrgb`: `AVDynamicHDRPlus` rationals over 100000.
    private static let linearDen: Int32 = 100_000
    /// The largest code a normalized linear-light field holds: 100000 × 0.00001 = 1.0 = 10000 nit.
    private static let maxLinearCode: Int32 = 100_000

    /// The ST 2094-40 message for one frame's Dolby Vision Level 1 statistics, as T.35 bytes from
    /// the country code on; nil when the values give no message that passes validation.
    ///
    /// `l1MaxPQ` and `l1AvgPQ` are the frame's RPU L1 `max_pq` / `avg_pq` (12-bit PQ codes; the
    /// frame's brightest and average level). `sourceMaxPQ` is the RPU's `source_max_pq`, the
    /// mastering display's peak, which ST 2094-40's `targeted_system_display_maximum_luminance`
    /// names; 0 (the RPU names none) falls back to full PQ, 10000 nit. The three `MaxSCL` channels
    /// all carry the L1 maximum: the RPU's statistic is one value over the frame, not per channel,
    /// and a display mapper reads the brightest of the three anyway.
    static func coreMediaPayload(l1MaxPQ: UInt16, l1AvgPQ: UInt16, sourceMaxPQ: UInt16) -> Data? {
        let maxCode = linearCode(pq12: l1MaxPQ)
        // A scene's average never tops its maximum; an RPU that says otherwise is malformed, and
        // the receiver must not see an average brighter than the frame's brightest pixel.
        let averageCode = min(linearCode(pq12: l1AvgPQ), maxCode)
        let masteringNits = sourceMaxPQ > 0 ? BT2390ToneCurve.nits(pq: Double(sourceMaxPQ) / 4095) : 10_000
        // 27-bit field, 0.0001 nit per code; the RPU's own ceiling (PQ full scale) fits.
        let displayCode = min((masteringNits * 10_000).rounded(), 100_000_000)

        var metadata = AVDynamicHDRPlus()
        metadata.application_version = 0
        metadata.num_windows = 1
        metadata.targeted_system_display_maximum_luminance = AVRational(num: Int32(displayCode), den: 1)
        metadata.targeted_system_display_actual_peak_luminance_flag = 0
        metadata.mastering_display_actual_peak_luminance_flag = 0
        var window = metadata.params.0
        window.maxscl.0 = AVRational(num: maxCode, den: linearDen)
        window.maxscl.1 = AVRational(num: maxCode, den: linearDen)
        window.maxscl.2 = AVRational(num: maxCode, den: linearDen)
        window.average_maxrgb = AVRational(num: averageCode, den: linearDen)
        window.num_distribution_maxrgb_percentiles = 0
        window.fraction_bright_pixels = AVRational(num: 0, den: 1000)
        window.tone_mapping_flag = 0
        window.color_saturation_mapping_flag = 0
        metadata.params.0 = window

        guard let payload = HDR10PlusMetadataScan.coreMediaPayload(&metadata),
              payload.withUnsafeBytes({ raw in
                  raw.baseAddress.map {
                      HDR10PlusMetadataScan.validT35($0.assumingMemoryBound(to: UInt8.self), raw.count)
                  } ?? false
              }) else { return nil }
        return payload
    }

    /// One L1 PQ code (12 bits) to its normalized linear-light field code: nits through PQ, times
    /// ten (0.1 nit per code), bounded by the field's 10000-nit ceiling.
    private static func linearCode(pq12 code: UInt16) -> Int32 {
        let nits = BT2390ToneCurve.nits(pq: Double(code) / 4095)
        return Int32(min((nits * 10).rounded(), Double(maxLinearCode)))
    }
}
