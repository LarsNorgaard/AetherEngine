import Foundation
import AetherLibavcodec
import Testing
@testable import AetherEngine

/// #957: a Matroska title whose mastering display and MaxCLL sit only in its key frames declared nothing
/// to the route decision, so the tone map never ran for the titles that need it. The load now reads the
/// first key frames in-band before it decides.
@Suite("In-band HDR10 SEI is read before the picture processing route is decided (#957)")
struct InBandHDR10ScanReadsKeyFrameSEIBeforeTheRouteTests {

    /// The Adam Project's values: mastering 4000 nit here so that MaxCLL 1634 is the lower peak.
    private static let title = HDR10StaticMetadata(maxCLL: 1634, maxFALL: 400, masteringPeakNits: 4000,
                                                   masteringMinNits: 0.005)

    /// A prefix SEI NAL for HEVC (type 39), emulation prevention applied.
    private static func seiNAL(mastering: Bool = true, lightLevel: Bool = true) -> [UInt8] {
        var rbsp: [UInt8] = []
        if mastering { rbsp += [137, 24] + [UInt8](title.masteringDisplayColorVolume) }
        if lightLevel { rbsp += [144, 4] + [UInt8](title.contentLightLevel) }
        rbsp.append(0x80)
        var escaped: [UInt8] = [39 << 1, 1]
        var zeros = 0
        for byte in rbsp {
            if zeros >= 2, byte <= 3 { escaped.append(3); zeros = 0 }
            escaped.append(byte)
            zeros = byte == 0 ? zeros + 1 : 0
        }
        return escaped
    }

    private static let slice: [UInt8] = [19 << 1, 1, 0xAF, 0x00, 0x11]

    private static func lengthPrefixed(_ nals: [[UInt8]], size: Int = 4) -> [UInt8] {
        nals.flatMap { nal in (0 ..< size).reversed().map { UInt8((nal.count >> (8 * $0)) & 0xFF) } + nal }
    }

    private static func annexB(_ nals: [[UInt8]]) -> [UInt8] {
        nals.flatMap { [0, 0, 0, 1] + $0 }
    }

    private static func feed(_ scan: inout InBandHDR10Scan, _ packet: [UInt8], key: Bool) {
        packet.withUnsafeBufferPointer { scan.add($0.baseAddress!, size: $0.count, isKeyFrame: key) }
    }

    private static let expected = HDR10StaticMetadataSEI.Values(
        masteringDisplay: title.masteringDisplayColorVolume, contentLightLevel: title.contentLightLevel)

    @Test func issue957LengthPrefixedKeyFrameGivesBothValues() {
        var scan = InBandHDR10Scan(codec: .hevc, framing: .lengthPrefixed(size: 4))
        Self.feed(&scan, Self.lengthPrefixed([Self.seiNAL(), Self.slice]), key: true)
        #expect(scan.values == Self.expected)
        #expect(scan.foundInKeyFrame == 1)
        #expect(scan.isDone)
    }

    @Test func issue957AnnexBKeyFrameGivesBothValues() {
        var scan = InBandHDR10Scan(codec: .hevc, framing: .annexB)
        Self.feed(&scan, Self.annexB([Self.seiNAL(), Self.slice]), key: true)
        #expect(scan.values == Self.expected)
        #expect(scan.foundInKeyFrame == 1)
    }

    @Test func issue957PacketsThatAreNotKeyFramesAreNeitherReadNorCounted() {
        var scan = InBandHDR10Scan(codec: .hevc, framing: .lengthPrefixed(size: 4))
        Self.feed(&scan, Self.lengthPrefixed([Self.seiNAL(), Self.slice]), key: false)
        #expect(scan.values.isEmpty)
        #expect(scan.keyFramesSeen == 0)
        #expect(!scan.isDone)
    }

    @Test func issue957LaterKeyFramesFillInWhatIsMissingAndTheScanStopsAfterThree() {
        var scan = InBandHDR10Scan(codec: .hevc, framing: .lengthPrefixed(size: 2))
        Self.feed(&scan, Self.lengthPrefixed([Self.seiNAL(lightLevel: false), Self.slice], size: 2), key: true)
        #expect(scan.values.masteringDisplay != nil && scan.values.contentLightLevel == nil)
        #expect(!scan.isDone)
        Self.feed(&scan, Self.lengthPrefixed([Self.slice], size: 2), key: true)
        Self.feed(&scan, Self.lengthPrefixed([Self.seiNAL(mastering: false), Self.slice], size: 2), key: true)
        #expect(scan.values == Self.expected)
        #expect(scan.foundInKeyFrame == 3)

        var bare = InBandHDR10Scan(codec: .hevc, framing: .lengthPrefixed(size: 4))
        for _ in 0 ..< HDR10StaticMetadataSEI.keyFramesToScan {
            Self.feed(&bare, Self.lengthPrefixed([Self.slice]), key: true)
        }
        #expect(bare.values.isEmpty && bare.isDone && bare.foundInKeyFrame == nil)
    }

    @Test func issue957ScanLineSaysWhereTheValuesCameFrom() {
        let outcome = InBandHDR10Scan.Outcome(values: Self.expected, foundInKeyFrame: 1, keyFramesSeen: 1,
                                              packetsRead: 3, bytesRead: 100)
        #expect(InBandHDR10Scan.logLine(outcome)
                == "[VideoProcessing] static metadata from in-band SEI (key frame 1): mastering 4000 nit, MaxCLL 1634")
        let none = InBandHDR10Scan.Outcome(values: .none, foundInKeyFrame: nil, keyFramesSeen: 3,
                                           packetsRead: 3, bytesRead: 100)
        #expect(InBandHDR10Scan.logLine(none) == nil)
    }

    @Test func issue957OnlyALoadTheRouteCouldTakeReadsInBand() {
        func wanted(processingOn: Bool = true, isPQ: Bool = true, codecID: AVCodecID = AV_CODEC_ID_HEVC,
                    dolbyVisionProfile: Int? = nil, carriesHDR10Plus: Bool = false, displayTakesHDR10: Bool = true,
                    declaredIsEmpty: Bool = true, probeOpened: Bool = true, hasVideoStream: Bool = true,
                    isLive: Bool = false, sourceSeekable: Bool = true) -> Bool {
            InBandHDR10Scan.isWanted(
                processingOn: processingOn, isPQ: isPQ, codecID: codecID, dolbyVisionProfile: dolbyVisionProfile,
                carriesHDR10Plus: carriesHDR10Plus, displayTakesHDR10: displayTakesHDR10,
                declaredIsEmpty: declaredIsEmpty, probeOpened: probeOpened, hasVideoStream: hasVideoStream,
                isLive: isLive, sourceSeekable: sourceSeekable)
        }
        #expect(wanted())
        #expect(wanted(codecID: AV_CODEC_ID_H264))
        #expect(!wanted(processingOn: false))
        #expect(!wanted(isPQ: false))
        #expect(!wanted(codecID: AV_CODEC_ID_AV1))
        #expect(!wanted(dolbyVisionProfile: 5))
        #expect(!wanted(carriesHDR10Plus: true))
        #expect(!wanted(displayTakesHDR10: false))
        #expect(!wanted(declaredIsEmpty: false))
        #expect(!wanted(probeOpened: false))
        #expect(!wanted(hasVideoStream: false))
        #expect(!wanted(isLive: true))
        #expect(!wanted(sourceSeekable: false))
    }

    @Test func issue957FramingFollowsTheRecord() {
        var hvcC = [UInt8](repeating: 0, count: 23)
        hvcC[0] = 1
        hvcC[21] = 0x03 // lengthSizeMinusOne 3
        let lengthPrefixed = hvcC.withUnsafeBufferPointer {
            InBandHDR10Scan.framing(codecID: AV_CODEC_ID_HEVC, extradata: $0.baseAddress, size: $0.count)
        }
        #expect(lengthPrefixed == .lengthPrefixed(size: 4))
        #expect(InBandHDR10Scan.framing(codecID: AV_CODEC_ID_HEVC, extradata: nil, size: 0) == .annexB)
    }

    // MARK: - The route decision

    private static func decide(_ values: HDR10StaticMetadataSEI.Values, target: Double = 1000) -> VideoProcessingRouteDecision {
        let declared = HDR10StaticMetadata(masteringDisplayColorVolume: values.masteringDisplay,
                                           contentLightLevel: values.contentLightLevel)
        return VideoProcessingRouteDecision.decide(
            options: VideoProcessingOptions(targetPeakNits: target), osSupportsStage: true, isPQ: true,
            isDolbyVision: false, carriesHDR10Plus: false, displayTakesHDR10: true, declared: declared,
            width: 3840, height: 2160, isFourTwoZero: true, wirelessAirPlayRoute: false, demuxedAudioLive: false)
    }

    @Test func issue957ValuesFoundInBandTakeTheRouteForA1634NitSource() throws {
        // Without them: the line the device logged.
        #expect(Self.decide(.none) == .notTaken(.noStaticMetadata))
        let plan = try #require(Self.decide(Self.expected).plan)
        #expect(plan.sourcePeak == .maxCLL)
        #expect(plan.curve?.sourcePeakNits == 1634)
        #expect(plan.curve?.targetPeakNits == 1000)
        // MaxCLL alone is enough too.
        let cllOnly = HDR10StaticMetadataSEI.Values(contentLightLevel: Self.title.contentLightLevel)
        #expect(Self.decide(cllOnly).plan?.curve?.sourcePeakNits == 1634)
    }

    @Test func issue957InBandValuesFillWhatTheContainerLacksAndNeverOverrideIt() {
        let container = HDR10StaticMetadataSEI.Values(contentLightLevel: HDR10StaticMetadataSEI.contentLightLevel(maxCLL: 999, maxFALL: 100))
        let merged = container.filling(from: Self.expected)
        #expect(merged.contentLightLevel == container.contentLightLevel)
        #expect(merged.masteringDisplay == Self.expected.masteringDisplay)
    }
}
