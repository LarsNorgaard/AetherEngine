import Testing
import AetherLibavcodec
@testable import AetherEngine

@Suite("Deband route decision")
struct DebandRouteDecisionTests {

    /// 1080p24 H.264 at 10 Mbps unless a test says otherwise (0.20 bits per pixel per frame).
    private func decide(
        mode: DebandMode = .lowBitrate, os: Bool = true, width: Int = 1920, height: Int = 1080,
        codec: DebandCodec = .h264, sdr: Bool = true, dv: Bool = false, eightBit: Bool = true,
        bitrate: Int64? = 10_000_000, frameRate: Double? = 24,
        airPlay: Bool = false, demuxedLive: Bool = false, failedEarlier: Bool = false
    ) -> DebandRouteDecision {
        DebandRouteDecision.decide(
            mode: mode, osSupportsStage: os, width: width, height: height, codec: codec,
            isSDR: sdr, isDolbyVision: dv, isEightBit420: eightBit,
            videoBitsPerSecond: bitrate, frameRate: frameRate,
            wirelessAirPlayRoute: airPlay, demuxedAudioLive: demuxedLive, stageFailedEarlier: failedEarlier)
    }

    @Test func offByDefaultLogsNothing() {
        let d = decide(mode: .off)
        #expect(d == .notTaken(.preferenceOff))
        #expect(d.logLine == nil)
    }

    @Test func aWebRipNear10MbpsIsTakenAndLogged() throws {
        let plan = try #require(decide().plan)
        #expect(plan.width == 1920 && plan.height == 1080 && plan.codec == .h264)
        let bpp = try #require(plan.bitsPerPixel)
        #expect(abs(bpp - 0.2009) < 0.001)
        #expect(decide().logLine == "[Deband] taken: 1920x1080, codec h264, 0.20 bpp (threshold 0.25), libplacebo defaults")
    }

    @Test func aBlurayAt25MbpsIsNotTaken() {
        #expect(decide(bitrate: 25_000_000) == .notTaken(.bitrateHighEnough))
        #expect(decide(bitrate: 25_000_000).logLine == "[Deband] not taken (bitrate is high enough for its codec)")
    }

    @Test func thresholdsPerCodec() {
        // 1080p24: 0.25 bpp is 12.44 Mbps, 0.13 bpp is 6.47 Mbps.
        for codec in [DebandCodec.h264, .mpeg2, .vc1, .mpeg4, .other] {
            #expect(codec.bitsPerPixelThreshold == 0.25)
            #expect(decide(codec: codec, bitrate: 12_000_000).plan != nil)
            #expect(decide(codec: codec, bitrate: 13_000_000) == .notTaken(.bitrateHighEnough))
        }
        for codec in [DebandCodec.hevc, .vp9, .av1] {
            #expect(codec.bitsPerPixelThreshold == 0.13)
            #expect(decide(codec: codec, bitrate: 6_000_000).plan != nil)
            #expect(decide(codec: codec, bitrate: 7_000_000) == .notTaken(.bitrateHighEnough))
        }
    }

    @Test func theThresholdItselfIsNotTaken() {
        // Exactly 0.25 bpp: 100 x 100 at 1 fps, 2500 bits per second.
        #expect(decide(width: 100, height: 100, bitrate: 2500, frameRate: 1) == .notTaken(.bitrateHighEnough))
        #expect(decide(width: 100, height: 100, bitrate: 2499, frameRate: 1).plan != nil)
    }

    @Test func codecIDsMapToTheirFamily() {
        #expect(DebandCodec(codecID: AV_CODEC_ID_H264) == .h264)
        #expect(DebandCodec(codecID: AV_CODEC_ID_HEVC) == .hevc)
        #expect(DebandCodec(codecID: AV_CODEC_ID_MPEG2VIDEO) == .mpeg2)
        #expect(DebandCodec(codecID: AV_CODEC_ID_VC1) == .vc1)
        #expect(DebandCodec(codecID: AV_CODEC_ID_MPEG4) == .mpeg4)
        #expect(DebandCodec(codecID: AV_CODEC_ID_VP9) == .vp9)
        #expect(DebandCodec(codecID: AV_CODEC_ID_AV1) == .av1)
        #expect(DebandCodec(codecID: AV_CODEC_ID_VP8) == .other)
    }

    @Test func everyReasonIsCheckedInOrder() {
        // Each step starts from a source that fails every later check, so the earlier reason must win.
        func all(mode: DebandMode = .lowBitrate, os: Bool = false, sdr: Bool = false, dv: Bool = true,
                 eightBit: Bool = false, width: Int = 0, bitrate: Int64? = nil, frameRate: Double? = nil,
                 airPlay: Bool = true, demuxed: Bool = true, failed: Bool = true) -> DebandRouteDecision {
            decide(mode: mode, os: os, width: width, height: 1080, sdr: sdr, dv: dv, eightBit: eightBit,
                   bitrate: bitrate, frameRate: frameRate, airPlay: airPlay, demuxedLive: demuxed, failedEarlier: failed)
        }
        #expect(all(mode: .off) == .notTaken(.preferenceOff))
        #expect(all() == .notTaken(.unsupportedOS))
        #expect(all(os: true) == .notTaken(.hdrOrDolbyVision))
        #expect(all(os: true, sdr: true) == .notTaken(.hdrOrDolbyVision))
        #expect(all(os: true, sdr: true, dv: false) == .notTaken(.notEightBit420))
        #expect(all(os: true, sdr: true, dv: false, eightBit: true) == .notTaken(.geometryUnknown))
        #expect(all(os: true, sdr: true, dv: false, eightBit: true, width: 1920) == .notTaken(.bitrateUnknown))
        #expect(all(os: true, sdr: true, dv: false, eightBit: true, width: 1920, bitrate: 25_000_000)
                == .notTaken(.frameRateUnknown))
        #expect(all(os: true, sdr: true, dv: false, eightBit: true, width: 1920, bitrate: 25_000_000, frameRate: 24)
                == .notTaken(.bitrateHighEnough))
        #expect(all(os: true, sdr: true, dv: false, eightBit: true, width: 1920, bitrate: 10_000_000, frameRate: 24)
                == .notTaken(.wirelessAirPlayRoute))
        #expect(all(os: true, sdr: true, dv: false, eightBit: true, width: 1920, bitrate: 10_000_000, frameRate: 24,
                    airPlay: false) == .notTaken(.demuxedAudioLive))
        #expect(all(os: true, sdr: true, dv: false, eightBit: true, width: 1920, bitrate: 10_000_000, frameRate: 24,
                    airPlay: false, demuxed: false) == .notTaken(.stageFailedEarlier))
        #expect(all(os: true, sdr: true, dv: false, eightBit: true, width: 1920, bitrate: 10_000_000, frameRate: 24,
                    airPlay: false, demuxed: false, failed: false).plan != nil)
    }

    @Test func hdrAndDolbyVisionAreNeverTaken() {
        #expect(decide(sdr: false) == .notTaken(.hdrOrDolbyVision))
        #expect(decide(mode: .always, sdr: false) == .notTaken(.hdrOrDolbyVision))
        #expect(decide(mode: .always, dv: true) == .notTaken(.hdrOrDolbyVision))
    }

    @Test func alwaysIgnoresTheBitrate() throws {
        #expect(decide(mode: .always, bitrate: 80_000_000).plan != nil)
        let unknown = try #require(decide(mode: .always, bitrate: nil, frameRate: nil).plan)
        #expect(unknown.bitsPerPixel == nil)
        #expect(decide(mode: .always, bitrate: nil, frameRate: nil).logLine
                == "[Deband] taken: 1920x1080, codec h264, always, bitrate unknown, libplacebo defaults")
        #expect(decide(mode: .always, bitrate: 25_000_000).logLine
                == "[Deband] taken: 1920x1080, codec h264, always, 0.50 bpp, libplacebo defaults")
    }

    @Test func alwaysStillHonoursTheRouteChecks() {
        #expect(decide(mode: .always, eightBit: false) == .notTaken(.notEightBit420))
        #expect(decide(mode: .always, airPlay: true) == .notTaken(.wirelessAirPlayRoute))
        #expect(decide(mode: .always, demuxedLive: true) == .notTaken(.demuxedAudioLive))
        #expect(decide(mode: .always, failedEarlier: true) == .notTaken(.stageFailedEarlier))
        #expect(decide(mode: .always, width: 0) == .notTaken(.geometryUnknown))
    }

    @Test func aNonPositiveBitrateCountsAsUnknown() {
        #expect(decide(bitrate: 0) == .notTaken(.bitrateUnknown))
        #expect(decide(bitrate: nil) == .notTaken(.bitrateUnknown))
    }

    // MARK: - Bitrate sources

    @Test func theVideoStreamsOwnRateWins() {
        #expect(DebandBitrate.resolve(videoStreamBitsPerSecond: 8_000_000, containerBitsPerSecond: 12_000_000,
                                      audioStreamBitsPerSecond: [640_000], hostHintKbps: 5000) == 8_000_000)
    }

    @Test func theContainerRateMinusAudioIsTheSecondChoice() {
        #expect(DebandBitrate.resolve(videoStreamBitsPerSecond: 0, containerBitsPerSecond: 10_000_000,
                                      audioStreamBitsPerSecond: [640_000, 160_000, 0], hostHintKbps: 5000) == 9_200_000)
    }

    @Test func aContainerRateTheAudioUsesUpFallsToTheHint() {
        #expect(DebandBitrate.resolve(videoStreamBitsPerSecond: 0, containerBitsPerSecond: 640_000,
                                      audioStreamBitsPerSecond: [640_000], hostHintKbps: 9800) == 9_800_000)
    }

    @Test func theHostHintIsTheLastChoice() {
        #expect(DebandBitrate.resolve(videoStreamBitsPerSecond: 0, containerBitsPerSecond: 0,
                                      audioStreamBitsPerSecond: [], hostHintKbps: 9800) == 9_800_000)
    }

    @Test func noRateAnywhereIsUnknown() {
        #expect(DebandBitrate.resolve(videoStreamBitsPerSecond: 0, containerBitsPerSecond: 0,
                                      audioStreamBitsPerSecond: [], hostHintKbps: nil) == nil)
        #expect(DebandBitrate.resolve(videoStreamBitsPerSecond: 0, containerBitsPerSecond: 0,
                                      audioStreamBitsPerSecond: [], hostHintKbps: 0) == nil)
    }

    @Test func bitsPerPixelNeedsEveryInput() {
        #expect(DebandBitrate.bitsPerPixelPerFrame(bitsPerSecond: 0, width: 1920, height: 1080, frameRate: 24) == nil)
        #expect(DebandBitrate.bitsPerPixelPerFrame(bitsPerSecond: 1, width: 0, height: 1080, frameRate: 24) == nil)
        #expect(DebandBitrate.bitsPerPixelPerFrame(bitsPerSecond: 1, width: 1920, height: 1080, frameRate: 0) == nil)
        #expect(DebandBitrate.bitsPerPixelPerFrame(bitsPerSecond: 1, width: 1920, height: 1080,
                                                   frameRate: .infinity) == nil)
    }

    // MARK: - Option and failure memory

    @Test func debandingDefaultsToOffAndNeedsNoHint() {
        let options = LoadOptions()
        #expect(options.debanding == .off)
        #expect(options.sourceVideoBitrateKbps == nil)
        #expect(DebandMode.allCases == [.off, .lowBitrate, .always])
    }

    @Test func aCustomSourceCannotTurnDebandingOnInPlace() {
        var off = LoadOptions()
        off.debanding = .off
        var low = off
        low.debanding = .lowBitrate
        var always = off
        always.debanding = .always
        func refusal(custom: Bool, from: LoadOptions, to: LoadOptions) -> SessionReloadRefusal? {
            SessionOptionCorrection.debandRouteRefusal(isCustomSource: custom, current: from, proposed: to)
        }
        #expect(refusal(custom: true, from: off, to: low) == .debandRouteNeedsFreshLoad)
        #expect(refusal(custom: true, from: low, to: always) == .debandRouteNeedsFreshLoad)
        #expect(refusal(custom: true, from: low, to: off) == nil)
        #expect(refusal(custom: true, from: low, to: low) == nil)
        #expect(refusal(custom: false, from: off, to: low) == nil)
        #expect(!SessionReloadRefusal.debandRouteNeedsFreshLoad.description.isEmpty)
    }

    @Test func failureMemoryCoversAtLeastAsLargeAndFastSources() {
        DebandFailureMemory.reset()
        defer { DebandFailureMemory.reset() }
        #expect(!DebandFailureMemory.contains(width: 1920, height: 1080, frameRate: 60))
        DebandFailureMemory.record(width: 1920, height: 1080, frameRate: 30)
        #expect(DebandFailureMemory.contains(width: 1920, height: 1080, frameRate: 30))
        #expect(DebandFailureMemory.contains(width: 1920, height: 1080, frameRate: 60))
        #expect(DebandFailureMemory.contains(width: 3840, height: 2160, frameRate: 29.97))
        #expect(!DebandFailureMemory.contains(width: 1920, height: 1080, frameRate: 24))
        #expect(!DebandFailureMemory.contains(width: 1280, height: 720, frameRate: 30))
    }
}
