import Testing
import Foundation
import AetherLibavutil
@testable import AetherEngine

/// Generated HDR10+ dynamic metadata (ST 2094-40) carries the RPU's own scene statistics: the
/// message survives the same complete validation a stream's metadata must pass, its fields read
/// back exactly as generated, and the conversions from the RPU's 12-bit PQ codes hold the
/// published units (normalized linear light, 1 = 10000 nit, 0.1 nit per code;
/// `targeted_system_display_maximum_luminance` in 0.0001-nit codes).
@Suite("Generated HDR10+ metadata carries the scene's own statistics (ST 2094-40)")
struct HDR10PlusGeneratedMetadataTests {

    private static let t35Header: [UInt8] = [0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04]

    // MARK: - The payload

    @Test func theMessageSurvivesTheStreamsOwnValidation() throws {
        let payload = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(l1MaxPQ: 3079,
                                                                              l1AvgPQ: 1500,
                                                                              sourceMaxPQ: 3696))
        #expect(payload.starts(with: Self.t35Header))
        #expect(payload.withUnsafeBytes {
            $0.baseAddress.map { HDR10PlusMetadataScan.validT35($0.assumingMemoryBound(to: UInt8.self), $0.count) } ?? false
        })
    }

    /// The fields read back through FFmpeg's own parser exactly as generated — the same round trip
    /// a receiver's parse performs.
    @Test func theFieldsReadBackAsGenerated() throws {
        let payload = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(l1MaxPQ: 3079,
                                                                              l1AvgPQ: 1500,
                                                                              sourceMaxPQ: 3696))
        let parsed = try #require(Self.parse(payload))
        #expect(parsed.num_windows == 1)
        #expect(parsed.targeted_system_display_maximum_luminance.num == 39_996_922)
        #expect(parsed.targeted_system_display_maximum_luminance.den == 1)
        #expect(parsed.targeted_system_display_actual_peak_luminance_flag == 0)
        #expect(parsed.mastering_display_actual_peak_luminance_flag == 0)
        let window = parsed.params.0
        // 3079 is a 1000.6-nit L1 maximum: 10006 tenth-of-nit codes of normalized linear light.
        #expect(window.maxscl.0.num == 10_006 && window.maxscl.0.den == 100_000)
        #expect(window.maxscl.1.num == 10_006 && window.maxscl.2.num == 10_006)
        // 1500 is a 22.25-nit L1 average: 223 codes.
        #expect(window.average_maxrgb.num == 223 && window.average_maxrgb.den == 100_000)
        #expect(window.num_distribution_maxrgb_percentiles == 0)
        #expect(window.fraction_bright_pixels.num == 0)
        #expect(window.tone_mapping_flag == 0)
        #expect(window.color_saturation_mapping_flag == 0)
    }

    // MARK: - The conversions

    @Test func theConversionsHoldAtTheRails() throws {
        // PQ full scale: the 10000-nit ceiling of the normalized linear-light fields.
        let brightest = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(l1MaxPQ: 4095,
                                                                                l1AvgPQ: 4095,
                                                                                sourceMaxPQ: 4095))
        let parsedBright = try #require(Self.parse(brightest))
        #expect(parsedBright.params.0.maxscl.0.num == 100_000)
        #expect(parsedBright.params.0.average_maxrgb.num == 100_000)
        #expect(parsedBright.targeted_system_display_maximum_luminance.num == 100_000_000)
        // A black scene still validates, with every statistic at zero.
        let black = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(l1MaxPQ: 0, l1AvgPQ: 0,
                                                                            sourceMaxPQ: 3696))
        let parsedBlack = try #require(Self.parse(black))
        #expect(parsedBlack.params.0.maxscl.0.num == 0)
        #expect(parsedBlack.params.0.average_maxrgb.num == 0)
    }

    @Test func theAverageNeverTopsTheMaximum() throws {
        // A malformed RPU (average above maximum) must not reach the receiver as one.
        let payload = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(l1MaxPQ: 1500,
                                                                              l1AvgPQ: 3079,
                                                                              sourceMaxPQ: 3696))
        let parsed = try #require(Self.parse(payload))
        #expect(parsed.params.0.maxscl.0.num == 223)
        #expect(parsed.params.0.average_maxrgb.num == 223)
    }

    @Test func aMissingMasteringPeakFallsBackToFullPQ() throws {
        let payload = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(l1MaxPQ: 3079,
                                                                              l1AvgPQ: 1500,
                                                                              sourceMaxPQ: 0))
        let parsed = try #require(Self.parse(payload))
        #expect(parsed.targeted_system_display_maximum_luminance.num == 100_000_000)
    }

    // MARK: - Helpers

    /// Parses the ST 2094-40 body (everything past the six T.35 header bytes) the way a receiver
    /// does, through FFmpeg's own `av_dynamic_hdr_plus_from_t35`.
    private static func parse(_ payload: Data) -> AVDynamicHDRPlus? {
        guard let metadata = av_dynamic_hdr_plus_alloc(nil) else { return nil }
        let body = payload.suffix(from: t35Header.count)
        let ok = body.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            return av_dynamic_hdr_plus_from_t35(metadata, base.assumingMemoryBound(to: UInt8.self),
                                                raw.count) >= 0
        }
        guard ok else { av_free(metadata); return nil }
        defer { av_free(metadata) }
        return metadata.pointee
    }
}
