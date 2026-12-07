// Only where the Profile 5 picture route is built.
#if DualLayerDolbyVision
import Foundation
import CoreMedia
import AetherLibavcodec

/// Reads each Dolby Vision Profile 5 packet's RPU as the packet goes to the decoder and keeps its parameters
/// by presentation time, so the tone mapper can ask for the parameters of the frame it is about to encode.
///
/// A frame reaches the tone mapper after the decoder's reorder delay, so the packet and its frame are
/// matched by PTS, not by order. The key is the same `CMTime` the software decoder gives its frames
/// (`SourceTimestampBounds.cmTime` of the tick count and the stream time base), compared by value and
/// timescale, never by seconds.
///
/// A frame whose own RPU is missing or unusable gets the last good parameters since `reset()`. Before the
/// first good RPU it gets nil, and `framesWithoutParams` counts it.
final class DolbyVisionIPTFrameTap: @unchecked Sendable {
    /// The most keys kept. A frame is asked for within the decoder's reorder window, far below this.
    static let capacity = 64

    private struct Key: Hashable {
        let value: Int64
        let timescale: Int32
    }

    private let framing: VideoNALFraming
    private let lock = NSLock()
    private var byPTS: [Key: DolbyVisionIPTParams] = [:]
    /// Insertion order of `byPTS`, oldest first, for eviction.
    private var order: [Key] = []
    private var lastGood: DolbyVisionIPTParams?
    private var missing = 0

    /// `framing` is the video packets' NAL framing (`A53SEIParser.nalFraming` of the stream's extradata).
    init(framing: VideoNALFraming) {
        self.framing = framing
    }

    /// Frames asked for since the last `reset()` that had neither their own parameters nor an earlier good set.
    var framesWithoutParams: Int { lock.withLock { missing } }

    /// How many PTS keys are held, for the capacity test.
    var keyCount: Int { lock.withLock { byPTS.count } }

    /// Whether the frame stamped `pts` has its own parameters held (no fallback), for the eviction test.
    func contains(pts: CMTime) -> Bool {
        lock.withLock { pts.isValid && byPTS[Key(value: pts.value, timescale: pts.timescale)] != nil }
    }

    /// Reads the packet's RPU, if it has a usable one. Parses on the caller's thread, outside the lock.
    func notePacket(_ packet: UnsafePointer<AVPacket>, timeBase: AVRational) {
        guard let data = packet.pointee.data, packet.pointee.size > 0 else { return }
        let ticks = packet.pointee.pts != Int64.min ? packet.pointee.pts : packet.pointee.dts
        let time = SourceTimestampBounds.cmTime(ticks: ticks, timeBase: timeBase)
        guard time.isValid else { return }

        var parsed: DolbyVisionIPTParams?
        A53SEIParser.forEachNAL(data, Int(packet.pointee.size), framing) { nal, len in
            guard parsed == nil, len > 2, (nal[0] >> 1) & 0x3F == 62 else { return }
            parsed = DolbyVisionIPTParams.parse(rpuNAL: nal, length: len)
        }
        guard let parsed else { return }

        let key = Key(value: time.value, timescale: time.timescale)
        lock.withLock {
            if byPTS.updateValue(parsed, forKey: key) == nil {
                order.append(key)
                if order.count > Self.capacity {
                    byPTS.removeValue(forKey: order.removeFirst())
                }
            }
            lastGood = parsed
        }
    }

    /// The parameters of the frame stamped `pts`: its own, else the last good set, else nil (counted).
    func params(forPTS pts: CMTime) -> DolbyVisionIPTParams? {
        lock.withLock {
            if pts.isValid, let own = byPTS[Key(value: pts.value, timescale: pts.timescale)] { return own }
            if let lastGood { return lastGood }
            missing += 1
            return nil
        }
    }

    /// Drops everything. Called on seek and flush, where the next frames belong to other packets.
    func reset() {
        lock.withLock {
            byPTS.removeAll(keepingCapacity: true)
            order.removeAll(keepingCapacity: true)
            lastGood = nil
            missing = 0
        }
    }
}
#endif
