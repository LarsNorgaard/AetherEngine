import Foundation
import CoreVideo
import AetherLibavformat
import AetherLibavutil
import AetherLibavcodec
import Testing
@testable import AetherEngine

/// A Dolby Vision Profile 5 MP4 names no transfer (its planes are IPT) and leaves `bits_per_raw_sample` at 0,
/// so VideoToolbox was asked for 8-bit buffers and the Profile 5 kernel refused every frame on the device.
/// The record decides now: 10 bits, and a full-range stream keeps full range so the IPT codes arrive as coded.
@Suite("Dolby Vision Profile 5 decodes to 10-bit buffers")
struct DolbyVisionProfile5DecodesTenBitTests {

    /// An HEVC stream as the P5 test clip's MP4 hands it over: unspecified colour, full range, no bit depth.
    private static func withStream(dolbyVisionProfile: UInt8?, _ body: (UnsafeMutablePointer<AVStream>) throws -> Void) throws {
        let context = try #require(avformat_alloc_context())
        defer { avformat_free_context(context) }
        let stream = try #require(avformat_new_stream(context, nil))
        let parameters = try #require(stream.pointee.codecpar)
        parameters.pointee.codec_id = AV_CODEC_ID_HEVC
        parameters.pointee.codec_type = AVMEDIA_TYPE_VIDEO
        parameters.pointee.width = 3840
        parameters.pointee.height = 2160
        parameters.pointee.color_primaries = AVCOL_PRI_UNSPECIFIED
        parameters.pointee.color_trc = AVCOL_TRC_UNSPECIFIED
        parameters.pointee.color_space = AVCOL_SPC_UNSPECIFIED
        parameters.pointee.color_range = AVCOL_RANGE_JPEG
        parameters.pointee.bits_per_raw_sample = 0
        // A minimal hvcC (version 1, no arrays); avformat_free_context frees it.
        let record = [UInt8](repeating: 0, count: 23)
        let extradata = try #require(av_mallocz(record.count + 64)?.assumingMemoryBound(to: UInt8.self))
        extradata.update(from: record, count: record.count)
        extradata[0] = 1
        parameters.pointee.extradata = extradata
        parameters.pointee.extradata_size = Int32(record.count)
        if let profile = dolbyVisionProfile {
            let size = MemoryLayout<AVDOVIDecoderConfigurationRecord>.size
            let sd = try #require(av_packet_side_data_new(
                &parameters.pointee.coded_side_data, &parameters.pointee.nb_coded_side_data,
                AV_PKT_DATA_DOVI_CONF, size, 0))
            memset(sd.pointee.data, 0, size)
            sd.pointee.data.withMemoryRebound(to: AVDOVIDecoderConfigurationRecord.self, capacity: 1) { rec in
                rec.pointee.dv_version_major = 1
                rec.pointee.dv_profile = profile
                rec.pointee.dv_level = 9
                rec.pointee.rpu_present_flag = 1
                rec.pointee.bl_present_flag = 1
                rec.pointee.dv_bl_signal_compatibility_id = 0
            }
        }
        try body(stream)
    }

    @Test("a Profile 5 stream with no transfer and no bit depth decodes at 10 bits")
    func profile5IsTenBit() throws {
        try Self.withStream(dolbyVisionProfile: 5) { stream in
            let configuration = try VideoToolboxVideoFormat.make(stream: stream)
            #expect(configuration.bitDepth == 10)
        }
    }

    @Test("the same stream without a Dolby Vision record stays at 8 bits")
    func plainStreamStaysEightBit() throws {
        try Self.withStream(dolbyVisionProfile: nil) { stream in
            let configuration = try VideoToolboxVideoFormat.make(stream: stream)
            #expect(configuration.bitDepth == 8)
        }
    }

    @Test("a full-range Profile 5 stream keeps full range; everything else decodes as before")
    func outputFormat() {
        #expect(HardwareVideoDecoder.outputPixelFormat(tenBit: true, keepsFullRange: true)
            == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange)
        #expect(HardwareVideoDecoder.outputPixelFormat(tenBit: true, keepsFullRange: false)
            == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
        #expect(HardwareVideoDecoder.outputPixelFormat(tenBit: false, keepsFullRange: false)
            == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)
    }
}
