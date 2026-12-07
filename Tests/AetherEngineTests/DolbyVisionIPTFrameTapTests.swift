#if DualLayerDolbyVision
import Testing
import Foundation
import CoreMedia
import AetherLibavcodec
import AetherLibavutil
@testable import AetherEngine

struct DolbyVisionIPTFrameTapTests {
    private static let timeBase = AVRational(num: 1, den: 90000)
    private static let framing = VideoNALFraming.lengthPrefixed(size: 4)

    /// A packet whose payload is one length-prefixed NAL (`nal`) and whose pts is `pts` ticks.
    private static func withPacket(nal: [UInt8], pts: Int64, _ body: (UnsafePointer<AVPacket>) -> Void) {
        var out: [UInt8] = []
        let n = nal.count
        out += [UInt8((n >> 24) & 0xFF), UInt8((n >> 16) & 0xFF), UInt8((n >> 8) & 0xFF), UInt8(n & 0xFF)]
        out += nal
        let pkt = av_packet_alloc()!
        defer { var p: UnsafeMutablePointer<AVPacket>? = pkt; av_packet_free(&p) }
        _ = av_new_packet(pkt, Int32(out.count))
        out.withUnsafeBytes { src in _ = memcpy(pkt.pointee.data, src.baseAddress, out.count) }
        pkt.pointee.pts = pts
        pkt.pointee.dts = pts
        body(UnsafePointer(pkt))
    }

    private static func note(_ tap: DolbyVisionIPTFrameTap, nal: [UInt8], pts: Int64) {
        withPacket(nal: nal, pts: pts) { tap.notePacket($0, timeBase: timeBase) }
    }

    private static func time(_ ticks: Int64) -> CMTime {
        SourceTimestampBounds.cmTime(ticks: ticks, timeBase: timeBase)
    }

    @Test("stored parameters are found by the frame's PTS")
    func foundByPTS() throws {
        let tap = DolbyVisionIPTFrameTap(framing: Self.framing)
        Self.note(tap, nal: DolbyVisionIPTFixture.rpu, pts: 3600)
        let expected = try #require(DolbyVisionIPTFixture.params())
        #expect(tap.params(forPTS: Self.time(3600)) == expected)
        #expect(tap.framesWithoutParams == 0)
    }

    @Test("a missing PTS reuses the last good parameters")
    func missingReusesLast() throws {
        let tap = DolbyVisionIPTFrameTap(framing: Self.framing)
        Self.note(tap, nal: DolbyVisionIPTFixture.rpu, pts: 3600)
        let expected = try #require(DolbyVisionIPTFixture.params())
        #expect(tap.params(forPTS: Self.time(7200)) == expected)
        #expect(tap.framesWithoutParams == 0)
    }

    @Test("after reset a missing PTS gives nil and is counted")
    func resetThenMissing() {
        let tap = DolbyVisionIPTFrameTap(framing: Self.framing)
        Self.note(tap, nal: DolbyVisionIPTFixture.rpu, pts: 3600)
        tap.reset()
        #expect(tap.params(forPTS: Self.time(3600)) == nil)
        #expect(tap.params(forPTS: Self.time(7200)) == nil)
        #expect(tap.framesWithoutParams == 2)
    }

    @Test("a corrupt RPU keeps the previous parameters")
    func corruptKeepsPrevious() throws {
        let tap = DolbyVisionIPTFrameTap(framing: Self.framing)
        Self.note(tap, nal: DolbyVisionIPTFixture.rpu, pts: 3600)
        Self.note(tap, nal: Array(DolbyVisionIPTFixture.rpu.prefix(40)), pts: 7200)
        let expected = try #require(DolbyVisionIPTFixture.params())
        #expect(tap.params(forPTS: Self.time(7200)) == expected)
        #expect(tap.framesWithoutParams == 0)
        #expect(tap.keyCount == 1)
    }

    @Test("the map never holds more than 64 keys")
    func capacityBound() throws {
        let tap = DolbyVisionIPTFrameTap(framing: Self.framing)
        let total = DolbyVisionIPTFrameTap.capacity + 10
        for i in 0..<total { Self.note(tap, nal: DolbyVisionIPTFixture.rpu, pts: Int64(i) * 3600) }
        let expected = try #require(DolbyVisionIPTFixture.params())
        #expect(tap.params(forPTS: Self.time(Int64(total - 1) * 3600)) == expected)
        #expect(tap.keyCount == DolbyVisionIPTFrameTap.capacity)
        #expect(!tap.contains(pts: Self.time(0)))
        #expect(tap.contains(pts: Self.time(Int64(total - 1) * 3600)))
    }
}
#endif
