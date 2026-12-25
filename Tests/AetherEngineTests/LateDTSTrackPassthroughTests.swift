import Testing
@testable import AetherEngine
import AetherLibavcodec

/// A DTS track that starts after the probe's budget has no profile when the load picks its transport.
/// Needs no media, unlike `SpdifMuxerTests`.
@Suite("A DTS track the probe saw no frame of")
struct LateDTSTrackPassthroughTests {

    private let all = BitstreamCodec.compressed.union(BitstreamCodec.lossless)
    private let stereo192 = SpdifMuxer.Codec.dtsHD.transport(sourceSampleRate: 48_000)
    private let eight192 = SpdifMuxer.Codec.dtsHDHighBitRate.transport(sourceSampleRate: 48_000)

    private func codec(_ policy: BitstreamPassthroughPolicy, _ profile: Int32 = AV_PROFILE_UNKNOWN) -> SpdifMuxer.Codec? {
        policy.codec(for: AV_CODEC_ID_DTS, profile: profile, sampleRate: 48_000)
    }

    @Test("goes over the DTS-HD transport when both DTS and DTS-HD may go")
    func takesTheDTSHDTransport() {
        #expect(codec(BitstreamPassthroughPolicy(codecs: all)) == .dtsHD)
        #expect(codec(BitstreamPassthroughPolicy(codecs: all), AV_PROFILE_DTS) == .dts, "a known plain track keeps its own")
    }

    @Test("stays the core, or decodes, when the set has only one of the two")
    func needsBothCodecs() {
        #expect(codec(BitstreamPassthroughPolicy(codecs: BitstreamCodec.compressed)) == .dts)
        #expect(codec(BitstreamPassthroughPolicy(codecs: [.dtsHD])) == nil, "it may be plain DTS, which was not asked for")
    }

    @Test("steps down to the core where the session refuses 192 kHz")
    func stepsDownToTheCore() {
        var policy = BitstreamPassthroughPolicy(codecs: all)
        policy.checkedTransports[stereo192] = false
        #expect(codec(policy) == .dts)
    }

    @Test("goes over eight channels only once they are granted")
    func highBitRate() {
        var policy = BitstreamPassthroughPolicy(codecs: all, dtsHDOverHighBitRate: true)
        #expect(codec(policy) == .dtsHD, "never asked")
        policy.checkedTransports[eight192] = true
        #expect(codec(policy) == .dtsHDHighBitRate)
    }

    @Test("stays off the stereo DTS-HD transport while DTS:X is to decode, since it may be DTS:X")
    func keepsClearOfStereoUnderDecodesDTSX() {
        #expect(codec(BitstreamPassthroughPolicy(codecs: all, decodesDTSX: true)) == .dts)
        var wide = BitstreamPassthroughPolicy(codecs: all, dtsHDOverHighBitRate: true, decodesDTSX: true)
        wide.checkedTransports[eight192] = false
        #expect(codec(wide) == .dts)
        wide.checkedTransports[eight192] = true
        #expect(codec(wide) == .dtsHDHighBitRate)
    }

    @Test("a published track without a profile gets the answer its codec parameters get")
    func publishedTrackMatches() {
        let track = TrackInfo(id: 1, name: "", codec: "dts", language: nil, isDefault: true, sampleRate: 48_000)
        #expect(BitstreamPassthroughPolicy.source(of: track)?.profile == AV_PROFILE_UNKNOWN)
        for policy in [BitstreamPassthroughPolicy(codecs: all), BitstreamPassthroughPolicy(codecs: [.dtsHD]),
                       BitstreamPassthroughPolicy(codecs: all, decodesDTSX: true)] {
            #expect(policy.codec(for: track) == codec(policy))
        }
    }
}
