import Foundation

/// libplacebo's debanding (`pl_shader_deband`, with its `sh_prng`) for one single-channel plane on the CPU:
/// the reference the Metal kernels in `FrameDebander` are ported from, and what the tests check the
/// constants and the arithmetic against. Not used in playback.
///
/// Source: libplacebo (LGPL-2.1), `src/shaders/sampling.c` (`pl_shader_deband`), `src/shaders.c`
/// (`sh_prng`, pcg3d with the 24 high bits), `src/include/libplacebo/shaders/sampling.h`
/// (`PL_DEBAND_DEFAULTS`), `src/renderer.c` (`plane_deband`, the neutral values), master at commit
/// bd819969bc5de677e9ed01bba984d8799a7ea04e.
enum DebandReference {

    /// `PL_DEBAND_DEFAULTS`: iterations 1, threshold 3.0, radius 16.0, grain 4.0.
    static let iterations = 1
    static let radius: Float = 16.0
    /// The shader works on samples normalised to 0...1. For an 8-bit unorm texture libplacebo's sample
    /// scale is 1, so threshold and grain are the parameter divided by 1000.
    static let threshold: Float = 3.0 / 1000
    static let grain: Float = 4.0 / 1000

    /// The grain parameter of an HDR10 plan: one third of libplacebo's default of 4.0. libplacebo's grain is
    /// tuned for SDR, and in PQ the same amplitude shows much more. A first guess, to be tuned on device.
    static let hdrGrainParameter: Float = 4.0 / 3
    static let hdrGrain: Float = hdrGrainParameter / 1000

    /// 8-bit neutral values in the 0...1 sample domain, `renderer.c`: video-range luma 16/256 times
    /// 256/255 = 16/255, full-range luma 0, chroma 0.5 times 256/255 = 128/255.
    static let neutralVideoRangeLuma: Float = 16.0 / 255
    static let neutralFullRangeLuma: Float = 0
    static let neutralChroma: Float = 128.0 / 255

    /// The same neutral values for the 10-bit planes of a P010 buffer, which hold the 10 bits in the top of
    /// a 16-bit word (a `r16Unorm` read is code * 64 / 65535): video-range luma code 64, chroma code 512.
    /// Full-range luma is 0 as for 8 bit.
    static let neutralVideoRangeLuma10: Float = (64.0 * 64.0) / 65535
    static let neutralFullRangeLuma10: Float = 0
    static let neutralChroma10: Float = (512.0 * 64.0) / 65535

    /// The generator's state: gl_FragCoord.xy truncated to integers, and the frame index.
    struct State: Equatable {
        var x: UInt32
        var y: UInt32
        var z: UInt32

        init(x: Int, y: Int, frame: UInt32) {
            self.x = UInt32(truncatingIfNeeded: x)
            self.y = UInt32(truncatingIfNeeded: y)
            z = frame
        }
    }

    /// One step of `sh_prng`'s pcg3d. Returns the three outputs as the 24-bit integers the shader scales
    /// by 1/16777216 into 0..<1.
    static func next(_ s: inout State) -> (x: UInt32, y: UInt32, z: UInt32) {
        s.x = 1664525 &* s.x &+ 1013904223
        s.y = 1664525 &* s.y &+ 1013904223
        s.z = 1664525 &* s.z &+ 1013904223
        s.x = s.x &+ s.y &* s.z
        s.y = s.y &+ s.z &* s.x
        s.z = s.z &+ s.x &* s.y
        s.x ^= s.x >> 16
        s.y ^= s.y >> 16
        s.z ^= s.z >> 16
        s.x = s.x &+ s.y &* s.z
        s.y = s.y &+ s.z &* s.x
        s.z = s.z &+ s.x &* s.y
        return (s.x >> 8, s.y >> 8, s.z >> 8)
    }

    static func unit(_ value: UInt32) -> Float { Float(value) * (1.0 / 16777216.0) }

    /// The debanded and grained value at (`x`, `y`) of a `width` x `height` plane of samples in 0...1.
    /// Neighbours are read with nearest sampling and clamped edges, as the shader does.
    static func pixel(plane: [Float], width: Int, height: Int, x: Int, y: Int, frame: UInt32,
                      neutral: Float) -> Float {
        func get(_ dx: Float, _ dy: Float) -> Float {
            let sx = Int((Float(x) + 0.5 + dx).rounded(.down))
            let sy = Int((Float(y) + 0.5 + dy).rounded(.down))
            return plane[min(max(sy, 0), height - 1) * width + min(max(sx, 0), width - 1)]
        }
        var state = State(x: x, y: y, frame: frame)
        var res = plane[y * width + x]
        if iterations > 0 {
            for i in 1...iterations {
                let r = next(&state)
                let length = unit(r.x) * (Float(i) * radius)
                let angle = unit(r.y) * (Float.pi * 2)
                let dx = length * cos(angle), dy = length * sin(angle)
                var avg = get(dx, dy)
                avg += get(-dx, dy)
                avg += get(-dx, -dy)
                avg += get(dx, -dy)
                avg *= 0.25
                let diff = abs(res - avg)
                let bound = threshold / Float(i)
                res = diff > bound ? res : avg
            }
        }
        let strength = min(abs(res - neutral), grain)
        return res + strength * (unit(next(&state).x) - 0.5)
    }
}
