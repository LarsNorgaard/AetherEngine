import Foundation
import AetherLibavcodec
import AetherLibavformat
import AetherLibavutil

/// #957: the HDR10 static metadata a stream carries only in-band, read before the picture processing
/// route is decided.
///
/// Many Matroska files (Netflix WEB-DLs, UHD remuxes) state mastering display (SEI 137) and content
/// light level (SEI 144) in the key frames alone: the container has no colour volume and the `hvcC`
/// no SEI, so `HDR10StaticMetadataSEI.declared(by:)` is empty and the route would not be taken for
/// the very titles that need the tone map. The decoder finds the same values later, from the frames;
/// the route decision cannot wait for that.
///
/// The accumulator is pure (bytes in, values out). `scan(demuxer:streamIndex:)` feeds it from the
/// session's probe demuxer, which the caller rewinds afterwards (`AetherEngine.readInBandHDR10ForRoute`).
struct InBandHDR10Scan {

    /// Video packets, and packets of any stream, the walk may read. Three key frames are normally a
    /// few hundred packets; the byte budget is the real ceiling for a stream with huge GOPs.
    static let videoPacketBudget = 512
    static let readBudget = 2048
    static let defaultByteBudget = VideoConfigRecord.inBandScanByteBudget

    let codec: A53SEIParser.CodecKind
    let framing: VideoNALFraming
    private(set) var values = HDR10StaticMetadataSEI.Values.none
    private(set) var keyFramesSeen = 0
    /// The (1-based) key frame in which the values last grew, for the log line.
    private(set) var foundInKeyFrame: Int?

    init(codec: A53SEIParser.CodecKind, framing: VideoNALFraming) {
        self.codec = codec
        self.framing = framing
    }

    /// Done when both messages are known or the key frames the decoder's own scan reads are spent.
    var isDone: Bool {
        values.isComplete || keyFramesSeen >= HDR10StaticMetadataSEI.keyFramesToScan
    }

    /// One video packet (an access unit). Only key frames count and are read; the first value found
    /// wins, a later key frame only fills in what is still missing.
    mutating func add(_ data: UnsafePointer<UInt8>, size: Int, isKeyFrame: Bool) {
        guard isKeyFrame, !isDone, size > 0 else { return }
        keyFramesSeen += 1
        let found = HDR10StaticMetadataSEI.scan(data, size: size, codec: codec, framing: framing)
        let merged = values.filling(from: found)
        if merged != values {
            values = merged
            foundInKeyFrame = keyFramesSeen
        }
    }

    /// Whether the load reads the stream in-band before the route decision: only where the route could
    /// be taken on the strength of such values (option on, PQ, not Dolby Vision, no HDR10+, a display
    /// that takes HDR10), the container and the `hvcC` gave none, and the source can be read from its
    /// head and rewound. Every other load pays nothing.
    static func isWanted(
        processingOn: Bool, isPQ: Bool, codecID: AVCodecID, dolbyVisionProfile: Int?,
        carriesHDR10Plus: Bool, displayTakesHDR10: Bool, declaredIsEmpty: Bool,
        probeOpened: Bool, hasVideoStream: Bool, isLive: Bool, sourceSeekable: Bool
    ) -> Bool {
        processingOn && isPQ && (codecID == AV_CODEC_ID_HEVC || codecID == AV_CODEC_ID_H264)
            && dolbyVisionProfile == nil && !carriesHDR10Plus && displayTakesHDR10 && declaredIsEmpty
            && probeOpened && hasVideoStream && !isLive && sourceSeekable
    }

    /// The SEI's own NAL framing for the stream: length-prefixed from the `hvcC` / `avcC`
    /// `lengthSizeMinusOne`, Annex B for a record that is none (MPEG-TS).
    static func framing(codecID: AVCodecID, extradata: UnsafePointer<UInt8>?, size: Int) -> VideoNALFraming {
        A53SEIParser.nalFraming(codec: codecID == AV_CODEC_ID_H264 ? .h264 : .hevc, extradata: extradata, size: size)
    }

    struct Outcome: Equatable {
        var values: HDR10StaticMetadataSEI.Values
        var foundInKeyFrame: Int?
        var keyFramesSeen: Int
        var packetsRead: Int
        var bytesRead: Int
    }

    /// Reads the head of `streamIndex` from the demuxer's current position (the head, as a load's probe
    /// stands) until both messages are found, `keyFramesToScan` key frames are read, or a budget runs
    /// out. The position afterwards is wherever the walk stopped: the caller rewinds. nil when the
    /// stream is not HEVC or H.264.
    static func scan(demuxer: Demuxer, streamIndex: Int32, byteBudget: Int = defaultByteBudget) -> Outcome? {
        // Stream access goes through `withStream`, never a pointer held across the packet reads: a stop()
        // closes the demuxer from another thread and frees its streams.
        let setup = demuxer.withStream(at: streamIndex) { stream -> InBandHDR10Scan? in
            guard let par = stream.pointee.codecpar else { return nil }
            let id = par.pointee.codec_id
            guard id == AV_CODEC_ID_HEVC || id == AV_CODEC_ID_H264 else { return nil }
            return InBandHDR10Scan(
                codec: id == AV_CODEC_ID_H264 ? .h264 : .hevc,
                framing: InBandHDR10Scan.framing(codecID: id, extradata: par.pointee.extradata, size: Int(par.pointee.extradata_size)))
        } ?? nil
        guard var scan = setup else { return nil }

        var videoPackets = 0
        var packetsRead = 0
        var bytesRead = 0
        // The ceiling is also armed on the input, so one oversized read cannot spend more than the budget
        // between two checks of the loop.
        demuxer.beginInputByteBudget(Int64(byteBudget))
        defer { demuxer.endInputByteBudget() }
        while !scan.isDone,
              VideoConfigRecord.scanMayContinue(
                packetsRead: packetsRead, videoPackets: videoPackets, bytesRead: bytesRead,
                packetBudget: videoPacketBudget, readBudget: readBudget, byteBudget: byteBudget) {
            guard let pkt = try? demuxer.readPacket() else { break }
            var toFree: UnsafeMutablePointer<AVPacket>? = pkt
            defer { trackedPacketFree(&toFree) }
            packetsRead += 1
            bytesRead += Int(max(pkt.pointee.size, 0))
            guard pkt.pointee.stream_index == streamIndex else { continue }
            videoPackets += 1
            guard let data = pkt.pointee.data else { continue }
            scan.add(data, size: Int(pkt.pointee.size), isKeyFrame: pkt.pointee.flags & AV_PKT_FLAG_KEY != 0)
        }
        return Outcome(values: scan.values, foundInKeyFrame: scan.foundInKeyFrame,
                       keyFramesSeen: scan.keyFramesSeen, packetsRead: packetsRead, bytesRead: bytesRead)
    }

    /// The load's log line for values found in-band, or nil when none were.
    static func logLine(_ outcome: Outcome) -> String? {
        guard let frame = outcome.foundInKeyFrame,
              let metadata = HDR10StaticMetadata(masteringDisplayColorVolume: outcome.values.masteringDisplay,
                                                 contentLightLevel: outcome.values.contentLightLevel)
        else { return nil }
        var parts: [String] = []
        if outcome.values.masteringDisplay != nil { parts.append(String(format: "mastering %g nit", metadata.masteringPeakNits)) }
        if outcome.values.contentLightLevel != nil { parts.append("MaxCLL \(metadata.maxCLL)") }
        return "[VideoProcessing] static metadata from in-band SEI (key frame \(frame)): " + parts.joined(separator: ", ")
    }
}
