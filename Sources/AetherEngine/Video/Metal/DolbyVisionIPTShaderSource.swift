// Only with the DualLayerDolbyVision trait (off by default): the reshaping curves are the dual-layer
// composer's, and its shader source is compiled in with this kernel.
#if DualLayerDolbyVision && !targetEnvironment(simulator)
import Foundation

/// The Metal source of the Dolby Vision Profile 5 input kernel (`dovi_ipt_to_pq_rgb`).
///
/// It is the GPU twin of `DolbyVisionIPTParams.reconstructPQ`: the same reshaping (`dovi_eval_curve` from
/// `DoviShaderSource`, linked in rather than copied), the same offset removal, `ycc_to_rgb`, PQ EOTF,
/// `lms_to_rgb * rgb_to_lms` (folded into one matrix on the CPU) and PQ OETF, in float. With function constant 1
/// (`toneMapsInRoundTrip`) the tone map runs on the intensity before the conversion.
enum DolbyVisionIPTShaderSource {
    static let kernelName = "dovi_ipt_to_pq_rgb"
    /// The fused round trip (`dovi_ipt_round_trip`): the same reconstruction, an optional tone map and the
    /// output planes, one thread per 2x2 block, no RGB texture. Function constant 1 (`toneMapsInRoundTrip`)
    /// turns the tone map on.
    static let roundTripKernelName = "dovi_ipt_round_trip"

    /// The composer's whole library (typedefs, `DoviMetalParams`, the curve functions), the frame chain's
    /// shared helpers (`FrameChainShaderSource.helpers`: colour parameters, tone map, block writer) and the
    /// kernels after them.
    static var source: String {
        DoviShaderSource.poolSource + "\n" + FrameChainShaderSource.helpers + "\n" + kernel + "\n" + roundTripKernel + "\n"
    }

    /// Buffers: 0 the chain's colour parameters (only the picture origin is read, its first two words),
    /// 1 `DoviMetalParams`, 2 the MMR table (`DoviFelComposer.populateMmrTable`), 3 `DoviIPTMatrices`, 5 the
    /// reshaping tables (3 x 1024 floats, `DolbyVisionIPTInput.fillReshapeLut`), 4 `FrameChainToneMapParams`
    /// (only with function constant 1 set).
    /// Textures: 0 luma (r16Unorm), 1 chroma (rg16Unorm), 2 the chain's RGB texture (write).
    static let kernel = """
/* ============================================================================
   Dolby Vision Profile 5: IPTPQc2 base layer to PQ-coded BT.2020 RGB
   ========================================================================= */

struct DoviIPTOrigin {
    uint originX;
    uint originY;
};

/* Rows are float4 so the layout is the same in Swift (SIMD4<Float>); the fourth lane is unused. */
struct DoviIPTMatrices {
    float4 ycc_to_rgb0;
    float4 ycc_to_rgb1;
    float4 ycc_to_rgb2;
    float4 lms_to_rgb0;   /* lms_to_rgb * rgb_to_lms, rows */
    float4 lms_to_rgb1;
    float4 lms_to_rgb2;
    float4 ycc_offset;    /* xyz the neutral offset; w the VDR clamp, vdr_max / ((bl_max + 1) * vdr_scale) */
    uint4  lut_flags;     /* x, y, z: the I, Ct, Cp curve is read from `ipt_lut` (else evaluated per sample) */
};

// SMPTE ST 2084, mirrored from DolbyVisionIPTParams.pqEOTF: code 0...1 to linear light, 1.0 = 10000 nit.
// Fast powr (exp2 of log2) instead of precise::pow: six of the twelve pows a sample takes were the biggest
// cost of this kernel at 4K60. Zero is selected out, because powr(0, y) goes through log2(0) = -inf.
static inline float dovi_ipt_pow(float x, float y) {
    return select(0.0f, powr(x, y), x > 0.0f);
}

static inline float dovi_ipt_pq_eotf(float e) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f;
    const float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float ep = dovi_ipt_pow(max(e, 0.0f), 1.0f / m2);
    float num = max(ep - c1, 0.0f);
    float den = max(c2 - c3 * ep, 1e-6f);
    return dovi_ipt_pow(num / den, 1.0f / m1);
}

static inline float dovi_ipt_pq_oetf(float l) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f;
    const float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float lm = dovi_ipt_pow(max(l, 0.0f), m1);
    return dovi_ipt_pow((c1 + c2 * lm) / (1.0f + c3 * lm), m2);
}

// dovi_eval_mmr with every term in a scalar register: the shared one keeps `base[7]` and `t[7]` in local
// arrays indexed by loop counters, which Apple GPUs may put in stack memory. Same terms, same fma order
// (orders in turn, terms y, u, v, yu, yv, uv, yuv within each), so the sum is bit-identical.
static inline float dovi_ipt_eval_mmr(
    constant struct DoviPolynomialParams &curve,
    device const float* k,
    int piece,
    float y, float u, float v)
{
    device const float* c = k + piece * DOVI_MMR_TABLE_PIECE_STRIDE;
    float s = c[0];
    const float b3 = y * u, b4 = y * v, b5 = u * v, b6 = y * u * v;
    uint order = min(curve.order[piece], 3u);
    if (order >= 1u) {
        s = fma(c[1], y, s);  s = fma(c[2], u, s);  s = fma(c[3], v, s);
        s = fma(c[4], b3, s); s = fma(c[5], b4, s); s = fma(c[6], b5, s); s = fma(c[7], b6, s);
    }
    if (order >= 2u) {
        const float y2 = y * y, u2 = u * u, v2 = v * v, q3 = b3 * b3, q4 = b4 * b4, q5 = b5 * b5, q6 = b6 * b6;
        s = fma(c[8], y2, s);   s = fma(c[9], u2, s);   s = fma(c[10], v2, s);
        s = fma(c[11], q3, s);  s = fma(c[12], q4, s);  s = fma(c[13], q5, s); s = fma(c[14], q6, s);
        if (order >= 3u) {
            s = fma(c[15], y2 * y, s);  s = fma(c[16], u2 * u, s);  s = fma(c[17], v2 * v, s);
            s = fma(c[18], q3 * b3, s); s = fma(c[19], q4 * b4, s); s = fma(c[20], q5 * b5, s);
            s = fma(c[21], q6 * b6, s);
        }
    }
    return s;
}

// dovi_eval_curve with the scalar MMR above. Everything else is the shared code.
static inline float dovi_ipt_eval_curve(
    constant struct DoviPolynomialParams &curve,
    device const float* mmr,
    constant struct DoviPolynomialParams &poly_y,
    constant struct DoviPolynomialParams &poly_cb,
    constant struct DoviPolynomialParams &poly_cr,
    int bl_val,
    float y_norm, float u_norm, float v_norm,
    uint bl_max)
{
    if (curve.num_pivots < 2u) {
        return float(bl_val) / float(bl_max);
    }
    int piece = dovi_select_piece(curve, bl_val);
    if (curve.method[piece] == DOVI_MAPPING_MMR) {
        float scale = float(bl_max);
        return dovi_ipt_eval_mmr(curve, mmr, piece,
                                 dovi_clamp_mmr_input(poly_y, y_norm, scale),
                                 dovi_clamp_mmr_input(poly_cb, u_norm, scale),
                                 dovi_clamp_mmr_input(poly_cr, v_norm, scale));
    }
    return dovi_eval_poly(curve, piece, bl_val, bl_max);
}

// One sample's codes (I, Ct, Cp) to PQ-coded BT.2020 RGB, saturated to 0...1. Both kernels below call it,
// so the two-pass and the fused chain compute the same value. Curve inputs are normalised by bl_max + 1,
// the composer's convention, so the prediction matches the CPU reference.
// With `maps` the tone map runs here on the intensity: I goes through the curve and the two chroma
// components are scaled by the same ratio (I' / I), so hue and saturation hold where a per-channel map
// would shift them. Below the knee I' == I, the scale is exactly 1 and the result is the unmapped one. A
// saturated colour can sit below the knee in I and still have a channel above the target's peak, so the
// channels are then limited to the curve's ceiling (the per-channel curve does not run again).
// `t` is read only when `maps` is set; a kernel without the tone map passes a dummy.
static inline float3 dovi_ipt_pq_rgb(constant struct DoviMetalParams& params, device const float* mmr_table,
                                     device const float* ipt_lut, constant DoviIPTMatrices& m,
                                     int code_i, int code_t, int code_p,
                                     bool maps, FrameChainToneMapParams t) {
    uint norm_u = params.bl_max + 1u;
    float norm = float(norm_u);
    float y_norm = float(code_i) / norm;
    float u_norm = float(code_t) / norm;
    float v_norm = float(code_p) / norm;

    // A polynomial curve (every real Profile 5 luma, most chroma) depends on its own code only, so the CPU
    // tabulated it once per frame (`DolbyVisionIPTInput.fillReshapeLut`, the same arithmetic as the shared
    // evaluation) and the sample reads one float. An MMR curve is evaluated here.
    float pred_i, pred_t, pred_p;
    if (m.lut_flags.x != 0u) {
        pred_i = ipt_lut[clamp(code_i, 0, 1023)];
    } else {
        pred_i = dovi_ipt_eval_curve(params.poly_y, mmr_table,
                                     params.poly_y, params.poly_cb, params.poly_cr, code_i,
                                     y_norm, u_norm, v_norm, norm_u);
    }
    if (m.lut_flags.y != 0u) {
        pred_t = ipt_lut[1024 + clamp(code_t, 0, 1023)];
    } else {
        pred_t = dovi_ipt_eval_curve(params.poly_cb, mmr_table + DOVI_MMR_TABLE_COMPONENT_STRIDE,
                                     params.poly_y, params.poly_cb, params.poly_cr, code_t,
                                     y_norm, u_norm, v_norm, norm_u);
    }
    if (m.lut_flags.z != 0u) {
        pred_p = ipt_lut[2048 + clamp(code_p, 0, 1023)];
    } else {
        pred_p = dovi_ipt_eval_curve(params.poly_cr, mmr_table + 2 * DOVI_MMR_TABLE_COMPONENT_STRIDE,
                                     params.poly_y, params.poly_cb, params.poly_cr, code_p,
                                     y_norm, u_norm, v_norm, norm_u);
    }

    // The prediction stays in normalised units, clamped to the VDR range (vdr_max over 2^vdr_bit_depth, a
    // per-frame value the CPU put in ycc_offset.w).
    float3 mapped = clamp(float3(pred_i, pred_t, pred_p), 0.0f, m.ycc_offset.w);

    float3 sig = mapped - m.ycc_offset.xyz;
    if (maps) {
        float i_in = sig.x;
        float i_out = frameChainToneMapScalar(i_in, t);
        float s = i_in > 0.0f ? max(min(i_out / i_in, i_in / i_out), 0.0f) : 1.0f;
        sig = float3(i_out, sig.y * s, sig.z * s);
    }
    float3 lms_pq = float3(dot(m.ycc_to_rgb0.xyz, sig), dot(m.ycc_to_rgb1.xyz, sig), dot(m.ycc_to_rgb2.xyz, sig));
    float3 lin = float3(dovi_ipt_pq_eotf(lms_pq.x), dovi_ipt_pq_eotf(lms_pq.y), dovi_ipt_pq_eotf(lms_pq.z));
    float3 rgb_lin = float3(dot(m.lms_to_rgb0.xyz, lin), dot(m.lms_to_rgb1.xyz, lin), dot(m.lms_to_rgb2.xyz, lin));
    rgb_lin = max(rgb_lin, 0.0f);
    float3 pq = float3(dovi_ipt_pq_oetf(rgb_lin.x), dovi_ipt_pq_oetf(rgb_lin.y), dovi_ipt_pq_oetf(rgb_lin.z));
    pq = saturate(pq);
    if (maps) { pq = min(pq, float3(frameChainToneMapCeiling(t))); }
    return pq;
}

// One thread per output sample, at the full size of the chain's RGB texture. Luma and chroma are read as
// the codes they hold (a 10-bit plane keeps the code in the high bits of 16: unorm * 65535 / 64, floored
// with a quarter-code guard against float error, as the composer's `>> 6` drops the low bits), chroma
// at the 4:2:0 site of the sample's 2x2 block, nearest. Curve inputs are normalised by bl_max + 1, the
// composer's convention, so the prediction matches the CPU reference.
kernel void dovi_ipt_to_pq_rgb(
    constant DoviIPTOrigin&                origin    [[buffer(0)]],
    constant struct DoviMetalParams&       params    [[buffer(1)]],
    device const float*                    mmr_table [[buffer(2)]],
    constant DoviIPTMatrices&              m         [[buffer(3)]],
    constant FrameChainToneMapParams&      t         [[buffer(4), function_constant(toneMapsInRoundTrip)]],
    device const float*                    ipt_lut   [[buffer(5)]],
    texture2d<float, access::read>         luma_tex  [[texture(0)]],
    texture2d<float, access::read>         chroma_tex [[texture(1)]],
    texture2d<half, access::write>         rgb_tex   [[texture(2)]],
    uint2                                  gid       [[thread_position_in_grid]])
{
    if (gid.x >= rgb_tex.get_width() || gid.y >= rgb_tex.get_height()) {
        return;
    }
    const float code_scale = 65535.0f / 64.0f;
    uint2 pos = gid + uint2(origin.originX, origin.originY);
    int code_i = int(floor(luma_tex.read(pos).r * code_scale + 0.25f));
    float2 c = chroma_tex.read(pos >> 1u).rg * code_scale + 0.25f;
    FrameChainToneMapParams tp = {16.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (toneMapsInRoundTrip) { tp = t; }
    float3 pq = dovi_ipt_pq_rgb(params, mmr_table, ipt_lut, m, code_i, int(floor(c.x)), int(floor(c.y)),
                                toneMapsInRoundTrip, tp);
    rgb_tex.write(half4(half3(pq), 1.0h), gid);
}
"""

    /// The fused kernel. Buffers: 0 the chain's `FrameChainColorParams` (origin, 10-bit video-range BT.2020
    /// output), 1 `DoviMetalParams`, 2 the MMR table, 3 `DoviIPTMatrices`, 4 `FrameChainToneMapParams` (only
    /// with the tone map on), 5 the reshaping tables. Textures: 0 luma (r16Unorm), 1 chroma (rg16Unorm), 2 luma out (r16Unorm),
    /// 3 chroma out (rg16Unorm).
    static let roundTripKernel = """
/* One thread per 2x2 output block. Each sample is what dovi_ipt_to_pq_rgb computes (tone mapped on the
   intensity inside dovi_ipt_pq_rgb when the function constant is set), rounded to half (what its RGB
   texture holds), so the fused picture equals the two-pass one. The block has one chroma site: (pos >> 1)
   is the same for its four samples because the origin is even. */
kernel void dovi_ipt_round_trip(
    constant FrameChainColorParams&        p          [[buffer(0)]],
    constant struct DoviMetalParams&       params     [[buffer(1)]],
    device const float*                    mmr_table  [[buffer(2)]],
    constant DoviIPTMatrices&              m          [[buffer(3)]],
    constant FrameChainToneMapParams&      t          [[buffer(4), function_constant(toneMapsInRoundTrip)]],
    device const float*                    ipt_lut    [[buffer(5)]],
    texture2d<float, access::read>         luma_tex   [[texture(0)]],
    texture2d<float, access::read>         chroma_tex [[texture(1)]],
    texture2d<float, access::write>        luma_out   [[texture(2)]],
    texture2d<float, access::write>        chroma_out [[texture(3)]],
    uint2                                  gid        [[thread_position_in_grid]])
{
    if (gid.x * 2 >= luma_out.get_width() || gid.y * 2 >= luma_out.get_height()) {
        return;
    }
    const float code_scale = 65535.0f / 64.0f;
    uint2 origin = uint2(p.originX, p.originY);
    float2 c = chroma_tex.read((gid * 2 + origin) >> 1u).rg * code_scale + 0.25f;
    int code_t = int(floor(c.x));
    int code_p = int(floor(c.y));
    FrameChainToneMapParams tp = {16.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (toneMapsInRoundTrip) { tp = t; }
    float3 rgb[4];
    for (uint k = 0; k < 4; k++) {
        uint2 pos = gid * 2 + uint2(k & 1, k >> 1) + origin;
        int code_i = int(floor(luma_tex.read(pos).r * code_scale + 0.25f));
        rgb[k] = float3(half3(dovi_ipt_pq_rgb(params, mmr_table, ipt_lut, m, code_i, code_t, code_p,
                                              toneMapsInRoundTrip, tp)));
    }
    frameChainWriteBlock(p, rgb, gid, luma_out, chroma_out);
}
"""
}
#endif
