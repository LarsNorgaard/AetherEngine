// Only where the Profile 5 picture route is built.
#if DualLayerDolbyVision
import Foundation
@testable import AetherEngine

/// One real Dolby Vision Profile 5 RPU (NAL unit type 62, 202 bytes, from its 0x7C01 header to the 0x80
/// trailing byte), the first RPU of "Test Jellyfin 4K DV P5.mp4" from Jellyfin's test-video set
/// (https://repo.jellyfin.org/test-videos/, CC BY-SA 4.0).
enum DolbyVisionIPTFixture {
    /// The fixture RPU parsed into reconstruction parameters, shared by the CPU and GPU tests.
    static func params() -> DolbyVisionIPTParams? {
        rpu.withUnsafeBufferPointer { DolbyVisionIPTParams.parse(rpuNAL: $0.baseAddress!, length: $0.count) }
    }

    static let rpuHex = [
        "7c01190809004061b6506f003ff801ffc00fffd0000008000006800000400000340000030200000301a2000031f06912",
        "000fc5b04432000010bea57000000300008000000300800000042b9fea3fea3fea342b9fea3fea3fea342b9ffff00000",
        "0300000300000300064200f80e15083008004ccac580c028217e38037dd8008004000180564703f000f2f00100080003",
        "00b01e006001ffa0020010000808d5c85e20140000030000030000030048301f40000807a00489004120450b00000300",
        "007fc000401af4267680"
    ].joined()

    /// The RPU as bytes.
    static var rpu: [UInt8] {
        var out = [UInt8]()
        var i = rpuHex.startIndex
        while i < rpuHex.endIndex {
            let j = rpuHex.index(i, offsetBy: 2)
            out.append(UInt8(rpuHex[i..<j], radix: 16)!)
            i = j
        }
        return out
    }
}
#endif
