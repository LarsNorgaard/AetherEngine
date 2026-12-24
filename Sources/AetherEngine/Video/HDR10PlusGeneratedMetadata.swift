import Foundation
import AetherLibavutil

/// Generated ST 2094-40 (HDR10+) dynamic metadata for a composed FEL frame whose stream has none.
///
/// The message describes the frame and leaves the mapping to the display: HDR10+ Profile A, which has no
/// tone curve (`tone_mapping_flag` 0) and names no target display (0). The pixels must then go out
/// unmapped, or the picture is mapped twice.
///
/// It is written as application version 1, one window, with all nine distribution entries. An HDMI source
/// cannot build the HDR10+ packet from fewer. In version 1 the second and third entry hold
/// `DistributionY99` and `DistributionY100nit` instead of the 5th and 10th percentile.
enum HDR10PlusGeneratedMetadata {

    /// `AVDynamicHDRPlus` holds light as a fraction of 10000 nit, in steps of 1/100000 (0.1 nit).
    private static let lightDenominator: Int32 = 100_000

    /// The message as the T.35 bytes `kCMSampleAttachmentKey_HDR10PlusPerFrameData` takes, from the country
    /// code on. Nil when it does not pass the validation a stream's own metadata has to pass.
    ///
    /// `l1MaxPQ` is the frame's Level 1 `max_pq` (12-bit PQ). It raises the brightest `MaxSCL` channel when
    /// it is above every sample, since the sampling can miss a small highlight.
    static func coreMediaPayload(statistics: HDR10PlusFrameStatistics, l1MaxPQ: UInt16?) -> Data? {
        guard statistics.distribution.count == HDR10PlusFrameStatistics.percentages.count else { return nil }

        var maxSCL = statistics.maxSCL
        if let l1MaxPQ {
            let l1Peak = BT2390ToneCurve.nits(pq: Double(min(l1MaxPQ, 4095)) / 4095)
            if l1Peak > maxSCL.max() {
                if maxSCL.x == maxSCL.max() {
                    maxSCL.x = l1Peak
                } else if maxSCL.y == maxSCL.max() {
                    maxSCL.y = l1Peak
                } else {
                    maxSCL.z = l1Peak
                }
            }
        }

        var window = AVHDRPlusColorTransformParams()
        window.maxscl.0 = light(maxSCL.x)
        window.maxscl.1 = light(maxSCL.y)
        window.maxscl.2 = light(maxSCL.z)
        window.average_maxrgb = light(min(statistics.averageMaxRGB, maxSCL.max()))
        window.num_distribution_maxrgb_percentiles = UInt8(HDR10PlusFrameStatistics.percentages.count)
        withUnsafeMutableBytes(of: &window.distribution_maxrgb) { storage in
            let entries = storage.bindMemory(to: AVHDRPlusPercentile.self)
            for (index, percentage) in HDR10PlusFrameStatistics.percentages.enumerated() {
                let value: AVRational
                switch index {
                case 1: value = light(statistics.luminance99)
                case 2:
                    // A plain percentage in this slot, not light.
                    let percent = min(max(statistics.percentAtOrBelow100Nits, 0), 100)
                    value = AVRational(num: Int32(percent.rounded()), den: lightDenominator)
                default: value = light(statistics.distribution[index])
                }
                entries[index].percentage = percentage
                entries[index].percentile = value
            }
        }
        window.fraction_bright_pixels = AVRational(num: 0, den: 1000)
        window.tone_mapping_flag = 0
        window.color_saturation_mapping_flag = 0

        var metadata = AVDynamicHDRPlus()
        metadata.itu_t_t35_country_code = 0xB5
        metadata.application_version = 1
        metadata.num_windows = 1
        // In nit, not in 0.0001 nit steps: streams carry 400 or 1000 here. 0 goes with having no curve.
        metadata.targeted_system_display_maximum_luminance = AVRational(num: 0, den: 1)
        metadata.targeted_system_display_actual_peak_luminance_flag = 0
        metadata.mastering_display_actual_peak_luminance_flag = 0
        metadata.params.0 = window

        guard let payload = HDR10PlusMetadataScan.coreMediaPayload(&metadata) else { return nil }
        let valid = payload.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            return HDR10PlusMetadataScan.validT35(base.assumingMemoryBound(to: UInt8.self), raw.count)
        }
        return valid ? payload : nil
    }

    private static func light(_ nits: Double) -> AVRational {
        AVRational(num: Int32((min(max(nits, 0), 10_000) * 10).rounded()), den: lightDenominator)
    }
}
