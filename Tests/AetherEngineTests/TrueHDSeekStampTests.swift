import Testing
import AetherLibavcodec
import AetherLibavutil
@testable import AetherEngine

/// The first TrueHD unit after a Matroska seek comes out of FFmpeg's parser with the stamp of a unit it
/// skipped, up to 107 ms early. It has to go out one unit before the unit behind it.
@Suite("The first TrueHD unit after a seek gets its own time")
struct TrueHDSeekStampTests {
    private typealias Packet = TrueHDSeekStampRepair.Packet

    private static let audio: Int32 = 1
    private static let video: Int32 = 0
    /// Matroska's usual time base, one millisecond.
    private static let timing = (tick: 0.001, unit: TrueHDSeekStampRepair.unitSeconds(sampleRate: 48_000))

    @Test func anEarlyFirstUnitMovesToOneUnitBeforeTheSecond() throws {
        var repair = Self.armed()
        let out = try Self.run(&repair, [(Self.audio, 10_000), (Self.audio, 10_090), (Self.audio, 10_091)])
        #expect(out.map(\.pts) == [10_089, 10_090, 10_091])
        #expect(out.map(\.dts) == [10_089, 10_090, 10_091])
        #expect(!repair.isActive, "nothing is held once the first two units are through")
    }

    @Test func aFirstUnitThatIsOnTimeKeepsItsStamp() throws {
        for second: Int64 in [10_000, 10_001, 10_002, 10_004] {
            var repair = Self.armed()
            let out = try Self.run(&repair, [(Self.audio, 10_000), (Self.audio, second)])
            #expect(out.map(\.pts) == [10_000, second])
        }
    }

    @Test func aHoleInTheFileIsNotRepaired() throws {
        var repair = Self.armed()
        let out = try Self.run(&repair, [(Self.audio, 10_000), (Self.audio, 10_400)])
        #expect(out.map(\.pts) == [10_000, 10_400])
    }

    @Test func otherStreamsKeepTheirPlaceAndTheirStamps() throws {
        var repair = Self.armed()
        let out = try Self.run(&repair, [(Self.video, 9_900), (Self.audio, 10_000), (Self.video, 9_940),
                                         (Self.video, 9_980), (Self.audio, 10_050)])
        #expect(out.map(\.stream) == [Self.video, Self.audio, Self.video, Self.video, Self.audio])
        #expect(out.map(\.pts) == [9_900, 10_049, 9_940, 9_980, 10_050])
    }

    @Test func aStreamThatEndsAfterOneUnitStillDeliversIt() throws {
        var repair = Self.armed()
        let packet = try Self.packet(Self.audio, 10_000)
        repair.ingest(packet)
        #expect(repair.next() == nil)
        let last = repair.next(atEnd: true)
        let released = try #require(last)
        #expect(released.pointee.pts == 10_000)
        Self.free(released)
        #expect(repair.next(atEnd: true) == nil)
    }

    @Test func theHoldIsBounded() throws {
        var repair = Self.armed()
        repair.ingest(try Self.packet(Self.audio, 10_000))
        for index in 1..<TrueHDSeekStampRepair.maxHeld {
            #expect(repair.next() == nil)
            repair.ingest(try Self.packet(Self.video, Int64(10_000 + index)))
        }
        var released: [Int64] = []
        while let packet = repair.next() {
            released.append(packet.pointee.pts)
            Self.free(packet)
        }
        #expect(released.count == TrueHDSeekStampRepair.maxHeld)
        #expect(released.first == 10_000)
        #expect(!repair.isActive)
    }

    @Test func twoTracksAreRepairedEachOnItsOwn() throws {
        var repair = TrueHDSeekStampRepair()
        repair.arm(streams: [1: Self.timing, 2: Self.timing])
        let out = try Self.run(&repair, [(1, 10_000), (2, 10_010), (1, 10_050), (2, 10_100)])
        #expect(out.map(\.stream) == [1, 2, 1, 2])
        #expect(out.map(\.pts) == [10_049, 10_099, 10_050, 10_100])
    }

    @Test func anUnstampedUnitIsLeftAlone() throws {
        var repair = Self.armed()
        let out = try Self.run(&repair, [(Self.audio, Int64.min), (Self.audio, 10_050)])
        #expect(out.map(\.pts) == [Int64.min, 10_050])
    }

    @Test func aNewSeekGetsBackWhatWasHeld() throws {
        var repair = Self.armed()
        repair.ingest(try Self.packet(Self.audio, 10_000))
        repair.ingest(try Self.packet(Self.video, 10_001))
        let held = repair.drain()
        #expect(held.map(\.pointee.pts) == [10_000, 10_001])
        held.forEach(Self.free)
        #expect(!repair.isActive)
        let again = repair.drain()
        #expect(again.isEmpty)
    }

    @Test func aUnitLastsTheSameAtEveryRateOfItsFamily() {
        for rate: Int32 in [48_000, 96_000, 192_000, 0] {
            #expect(TrueHDSeekStampRepair.unitSeconds(sampleRate: rate) == 40.0 / 48_000)
        }
        for rate: Int32 in [44_100, 88_200, 176_400] {
            #expect(TrueHDSeekStampRepair.unitSeconds(sampleRate: rate) == 40.0 / 44_100)
        }
    }

    // MARK: - Helpers

    private struct Stamp {
        let stream: Int32
        let pts: Int64
        let dts: Int64
    }

    private static func armed() -> TrueHDSeekStampRepair {
        var repair = TrueHDSeekStampRepair()
        repair.arm(streams: [audio: timing])
        return repair
    }

    /// Feeds the packets one at a time, taking out what is ready after each, as the demuxer does.
    private static func run(_ repair: inout TrueHDSeekStampRepair, _ input: [(Int32, Int64)]) throws -> [Stamp] {
        var out: [Stamp] = []
        for (stream, pts) in input {
            repair.ingest(try packet(stream, pts))
            while let ready = repair.next() {
                out.append(Stamp(stream: ready.pointee.stream_index, pts: ready.pointee.pts, dts: ready.pointee.dts))
                free(ready)
            }
        }
        return out
    }

    private static func packet(_ stream: Int32, _ pts: Int64) throws -> Packet {
        let packet = try #require(av_packet_alloc())
        packet.pointee.stream_index = stream
        packet.pointee.pts = pts
        packet.pointee.dts = pts
        return packet
    }

    private static func free(_ packet: Packet) {
        var freed: Packet? = packet
        av_packet_free(&freed)
    }
}
