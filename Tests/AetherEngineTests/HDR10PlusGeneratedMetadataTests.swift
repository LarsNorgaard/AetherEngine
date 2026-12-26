import Testing
import CoreVideo
import Foundation
import AetherLibavutil
@testable import AetherEngine

/// Generated HDR10+ (ST 2094-40) describes the frame it goes out with: the statistics are the picture's
/// own, and the message is one an HDR10+ receiver takes (Profile A: version 1, nine distribution
/// entries, no curve, target display 0).
@Suite("Generated HDR10+ metadata describes the frame's own light (ST 2094-40)")
struct HDR10PlusGeneratedMetadataTests {

    private static let t35Header: [UInt8] = [0xB5, 0x00, 0x3C, 0x00, 0x01, 0x04]

    private static let statistics = HDR10PlusFrameStatistics(
        maxSCL: SIMD3(900, 800, 700), averageMaxRGB: 22.25,
        distribution: [0.1, 0.5, 1, 5, 10, 40, 120, 300, 850],
        luminance99: 780, percentAtOrBelow100Nits: 87.6)

    // MARK: - The message

    @Test func theMessageSurvivesTheStreamsOwnValidation() throws {
        let payload = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(statistics: Self.statistics,
                                                                              l1MaxPQ: 3079))
        #expect(payload.starts(with: Self.t35Header))
        let valid = payload.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            return HDR10PlusMetadataScan.validT35(base.assumingMemoryBound(to: UInt8.self), raw.count)
        }
        #expect(valid)
    }

    /// Read back through FFmpeg's own parser, as a receiver would.
    @Test func theFieldsReadBackAsGenerated() throws {
        let payload = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(statistics: Self.statistics,
                                                                              l1MaxPQ: nil))
        let parsed = try #require(Self.parse(payload))
        #expect(parsed.application_version == 1)
        #expect(parsed.num_windows == 1)
        #expect(parsed.targeted_system_display_maximum_luminance.num == 0, "no curve, so no target display")
        let window = parsed.params.0
        #expect(window.tone_mapping_flag == 0)
        #expect(window.color_saturation_mapping_flag == 0)
        // 0.1 nit per code.
        #expect(window.maxscl.0.num == 9000 && window.maxscl.0.den == 100_000)
        #expect(window.maxscl.1.num == 8000 && window.maxscl.2.num == 7000)
        #expect(window.average_maxrgb.num == 223)

        let entries = Self.entries(window)
        #expect(entries.map(\.percentage) == [1, 5, 10, 25, 50, 75, 90, 95, 99])
        // The second is DistributionY99 (780 nit), the third DistributionY100nit, a plain percentage.
        #expect(entries.map(\.code) == [1, 7800, 88, 50, 100, 400, 1200, 3000, 8500])
    }

    @Test func aHigherLevel1PeakRaisesOnlyTheBrightestChannel() throws {
        let payload = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(statistics: Self.statistics,
                                                                              l1MaxPQ: 4095))
        let window = try #require(Self.parse(payload)).params.0
        #expect(window.maxscl.0.num == 100_000)
        #expect(window.maxscl.1.num == 8000 && window.maxscl.2.num == 7000)

        // A Level 1 below what the pixels hold is wrong about the frame and changes nothing.
        let lower = try #require(HDR10PlusGeneratedMetadata.coreMediaPayload(statistics: Self.statistics,
                                                                            l1MaxPQ: 1500))
        let unchanged = try #require(Self.parse(lower)).params.0
        #expect(unchanged.maxscl.0.num == 9000)
    }

    // MARK: - The measurement

    /// Video-range luma 723 is about 1000 nit.
    @Test func aFlatGreyFrameMeasuresItsOwnLevelEverywhere() throws {
        let buffer = try Self.frame(width: 640, height: 360) { _, _ in 723 }
        let measured = try #require(HDR10PlusFrameStatistics.measure(buffer, x: 0, y: 0, width: 640, height: 360))
        let expected = BT2390ToneCurve.nits(pq: Double(723 - 64) / 876)
        // One 10-bit PQ step is about 1% of light.
        #expect(abs(measured.averageMaxRGB / expected - 1) < 0.01)
        #expect(abs(measured.maxSCL.x / expected - 1) < 0.01)
        #expect(measured.maxSCL.x == measured.maxSCL.y && measured.maxSCL.y == measured.maxSCL.z)
        #expect(measured.distribution.allSatisfy { abs($0 / expected - 1) < 0.01 })
        #expect(abs(measured.luminance99 / expected - 1) < 0.02)
        #expect(measured.percentAtOrBelow100Nits == 0)
    }

    @Test func theDistributionSplitsWhereThePictureDoes() throws {
        // The left three quarters dark, the right quarter bright.
        let buffer = try Self.frame(width: 640, height: 360) { x, _ in x < 480 ? 200 : 723 }
        let measured = try #require(HDR10PlusFrameStatistics.measure(buffer, x: 0, y: 0, width: 640, height: 360))
        let dark = BT2390ToneCurve.nits(pq: Double(200 - 64) / 876)
        let bright = BT2390ToneCurve.nits(pq: Double(723 - 64) / 876)
        #expect(measured.distribution[4] < dark * 1.05, "the median is in the dark part")
        #expect(measured.distribution[6] > bright * 0.95, "the 90th percentile is in the bright part")
        #expect(abs(measured.percentAtOrBelow100Nits - 75) < 0.01)
        #expect(abs(measured.averageMaxRGB / (dark * 0.75 + bright * 0.25) - 1) < 0.01,
                "a mean of light, not of PQ values")
    }

    @Test func blackBarsAreNotPartOfThePicture() throws {
        let barred = try Self.frame(width: 640, height: 360) { _, y in (60..<300).contains(y) ? 723 : 64 }
        let measured = try #require(HDR10PlusFrameStatistics.measure(barred, x: 0, y: 0, width: 640, height: 360))
        #expect(measured.percentAtOrBelow100Nits == 0)
        #expect(measured.distribution[0] == measured.distribution[8])

        let black = try Self.frame(width: 640, height: 360) { _, _ in 64 }
        let blackMeasured = try #require(HDR10PlusFrameStatistics.measure(black, x: 0, y: 0, width: 640, height: 360))
        #expect(blackMeasured.averageMaxRGB == 0 && blackMeasured.maxSCL == SIMD3(repeating: 0))
        #expect(blackMeasured.percentAtOrBelow100Nits == 100)
        #expect(HDR10PlusGeneratedMetadata.coreMediaPayload(statistics: blackMeasured, l1MaxPQ: 0) != nil)
    }

    /// A dark picture's own black rows look like bars. A caller that knows the picture keeps them in.
    @Test func aKnownPictureIsMeasuredWithItsOwnBlackRows() throws {
        let buffer = try Self.frame(width: 640, height: 360) { _, y in (180..<300).contains(y) ? 723 : 64 }
        let known = try #require(HDR10PlusFrameStatistics.measure(buffer, x: 0, y: 60, width: 640, height: 240,
                                                                  findsBars: false))
        #expect(abs(known.percentAtOrBelow100Nits - 50) < 0.01)
        let guessed = try #require(HDR10PlusFrameStatistics.measure(buffer, x: 0, y: 60, width: 640, height: 240))
        #expect(guessed.percentAtOrBelow100Nits == 0)
    }

    /// At 1920 wide the columns are 8 pixels apart: a line between them is seen by the shifted rows only.
    @Test func aThinUprightHighlightIsNotMissed() throws {
        let buffer = try Self.frame(width: 1920, height: 1080) { x, _ in (964..<966).contains(x) ? 723 : 200 }
        let measured = try #require(HDR10PlusFrameStatistics.measure(buffer, x: 0, y: 0, width: 1920, height: 1080))
        #expect(measured.maxSCL.x > 900)
    }

    // MARK: - The scene

    @Test func aSceneKeepsItsHighestPeakAndItsMeanShare() {
        var scene = HDR10PlusSceneLight()
        let first = scene.steadied(Self.light(400, 90), at: 10, startsScene: true)
        #expect(first.luminance99 == 400 && first.percentAtOrBelow100Nits == 90)
        let second = scene.steadied(Self.light(800, 70), at: 10.04, startsScene: false)
        #expect(second.luminance99 == 800 && second.percentAtOrBelow100Nits == 80)
        let third = scene.steadied(Self.light(200, 80), at: 10.08, startsScene: false)
        #expect(third.luminance99 == 800 && third.percentAtOrBelow100Nits == 80)
        #expect(third.maxSCL == Self.statistics.maxSCL && third.distribution == Self.statistics.distribution
                && third.averageMaxRGB == Self.statistics.averageMaxRGB, "the rest is the frame's own")

        let cut = scene.steadied(Self.light(100, 99), at: 10.12, startsScene: true)
        #expect(cut.luminance99 == 100 && cut.percentAtOrBelow100Nits == 99, "a cut starts over")
    }

    /// Frames come in decode order: one from before the cut can follow the frame that made it.
    @Test func aFrameFromBeforeTheCutJoinsItsOwnScene() {
        var scene = HDR10PlusSceneLight()
        _ = scene.steadied(Self.light(800, 60), at: 10, startsScene: true)
        _ = scene.steadied(Self.light(100, 99), at: 10.2, startsScene: true)
        let late = scene.steadied(Self.light(300, 80), at: 10.1, startsScene: false)
        #expect(late.luminance99 == 800 && late.percentAtOrBelow100Nits == 70)
        let next = scene.steadied(Self.light(50, 99), at: 10.24, startsScene: false)
        #expect(next.luminance99 == 100 && next.percentAtOrBelow100Nits == 99)
    }

    @Test func withoutAKnownSceneAFrameKeepsItsOwnValues() {
        var scene = HDR10PlusSceneLight()
        _ = scene.steadied(Self.light(800, 60), at: 10, startsScene: false)
        #expect(scene.steadied(Self.light(100, 90), at: 10.04, startsScene: false) == Self.light(100, 90))

        _ = scene.steadied(Self.light(800, 60), at: 10.08, startsScene: true)
        #expect(scene.steadied(Self.light(100, 90), at: 600, startsScene: false) == Self.light(100, 90), "a seek")

        _ = scene.steadied(Self.light(800, 60), at: 600.04, startsScene: true)
        scene.reset()
        #expect(scene.steadied(Self.light(100, 90), at: 600.08, startsScene: false) == Self.light(100, 90))
        #expect(scene.steadied(Self.light(100, 90), at: .nan, startsScene: true) == Self.light(100, 90))
    }

    // MARK: - What cannot be measured

    @Test func aFrameItCannotReadIsNotMeasured() throws {
        var out: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault, 64, 64, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, nil, &out)
        let eightBit = try #require(out)
        #expect(HDR10PlusFrameStatistics.measure(eightBit, x: 0, y: 0, width: 64, height: 64) == nil)
        let small = try Self.frame(width: 64, height: 64) { _, _ in 500 }
        #expect(HDR10PlusFrameStatistics.measure(small, x: 0, y: 0, width: 128, height: 64) == nil)
    }

    // MARK: - Helpers

    /// `statistics` with another Y99 (nit) and Y100nit (percent).
    private static func light(_ luminance99: Double, _ percentAtOrBelow100Nits: Double) -> HDR10PlusFrameStatistics {
        var light = statistics
        light.luminance99 = luminance99
        light.percentAtOrBelow100Nits = percentAtOrBelow100Nits
        return light
    }

    /// A neutral 10-bit video-range frame with `luma`'s codes.
    private static func frame(width: Int, height: Int, luma: (Int, Int) -> UInt16) throws -> CVPixelBuffer {
        var out: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &out)
        let buffer = try #require(out)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        for plane in 0..<2 {
            let base = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, plane))
            let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane)
            for y in 0..<(plane == 0 ? height : height / 2) {
                let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt16.self)
                // The chroma plane is half as wide with two values per sample: `width` values either way.
                for x in 0..<width { row[x] = (plane == 0 ? luma(x, y) : 512) << 6 }
            }
        }
        return buffer
    }

    private struct Entry {
        let percentage: Int
        let code: Int
    }

    private static func entries(_ window: AVHDRPlusColorTransformParams) -> [Entry] {
        withUnsafeBytes(of: window.distribution_maxrgb) { storage in
            storage.bindMemory(to: AVHDRPlusPercentile.self)
                .prefix(Int(window.num_distribution_maxrgb_percentiles))
                .map { Entry(percentage: Int($0.percentage), code: Int($0.percentile.num)) }
        }
    }

    /// Parses the body past the six T.35 header bytes with FFmpeg's `av_dynamic_hdr_plus_from_t35`.
    private static func parse(_ payload: Data) -> AVDynamicHDRPlus? {
        guard let metadata = av_dynamic_hdr_plus_alloc(nil) else { return nil }
        defer { av_free(metadata) }
        let body = payload.dropFirst(t35Header.count)
        let parsed = body.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            return av_dynamic_hdr_plus_from_t35(metadata, base.assumingMemoryBound(to: UInt8.self), raw.count) >= 0
        }
        return parsed ? metadata.pointee : nil
    }
}
