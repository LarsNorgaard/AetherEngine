// Only with the DualLayerDolbyVision trait (off by default): the reshaping curves are the dual-layer
// composer's, and its shader source is compiled in with this kernel.
#if DualLayerDolbyVision && !targetEnvironment(simulator)
import Foundation

/// The Metal source of the Dolby Vision Profile 5 input kernel (`dovi_ipt_to_pq_rgb`).
///
/// It is the GPU twin of `DolbyVisionIPTParams.reconstructPQ`: the same reshaping (`dovi_eval_curve` from
/// `DoviShaderSource`, linked in rather than copied), the same offset removal, `ycc_to_rgb`, PQ EOTF,
/// `lms_to_rgb * rgb_to_lms` (folded into one matrix on the CPU) and PQ OETF, in float. No tone map.
enum DolbyVisionIPTShaderSource {
    static let kernelName = "dovi_ipt_to_pq_rgb"

    /// The composer's whole library (typedefs, `DoviMetalParams`, the curve functions) and the kernel after it.
    static var source: String {
        DoviShaderSource.poolSource + "\n" + kernel + "\n"
    }

    /// Buffers: 0 the chain's colour parameters (only the picture origin is read, its first two words),
    /// 1 `DoviMetalParams`, 2 the MMR table (`DoviFelComposer.populateMmrTable`), 3 `DoviIPTMatrices`.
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
    float4 ycc_offset;
};

// SMPTE ST 2084, mirrored from DolbyVisionIPTParams.pqEOTF: code 0...1 to linear light, 1.0 = 10000 nit.
static inline float dovi_ipt_pq_eotf(float e) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f;
    const float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float ep = precise::pow(max(e, 0.0f), 1.0f / m2);
    float num = max(ep - c1, 0.0f);
    float den = max(c2 - c3 * ep, 1e-6f);
    return precise::pow(num / den, 1.0f / m1);
}

static inline float dovi_ipt_pq_oetf(float l) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f;
    const float c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float lm = precise::pow(max(l, 0.0f), m1);
    return precise::pow((c1 + c2 * lm) / (1.0f + c3 * lm), m2);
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
    int code_t = int(floor(c.x));
    int code_p = int(floor(c.y));

    uint norm_u = params.bl_max + 1u;
    float norm = float(norm_u);
    float y_norm = float(code_i) / norm;
    float u_norm = float(code_t) / norm;
    float v_norm = float(code_p) / norm;

    float pred_i = dovi_eval_curve(params.poly_y, mmr_table,
                                   params.poly_y, params.poly_cb, params.poly_cr, code_i,
                                   y_norm, u_norm, v_norm, norm_u);
    float pred_t = dovi_eval_curve(params.poly_cb, mmr_table + DOVI_MMR_TABLE_COMPONENT_STRIDE,
                                   params.poly_y, params.poly_cb, params.poly_cr, code_t,
                                   y_norm, u_norm, v_norm, norm_u);
    float pred_p = dovi_eval_curve(params.poly_cr, mmr_table + 2 * DOVI_MMR_TABLE_COMPONENT_STRIDE,
                                   params.poly_y, params.poly_cb, params.poly_cr, code_p,
                                   y_norm, u_norm, v_norm, norm_u);

    // The prediction stays in normalised units, clamped to the VDR range (vdr_max over 2^vdr_bit_depth).
    float hi = float(params.vdr_max) / (norm * float(params.vdr_scale));
    float3 mapped = clamp(float3(pred_i, pred_t, pred_p), 0.0f, hi);

    float3 sig = mapped - m.ycc_offset.xyz;
    float3 lms_pq = float3(dot(m.ycc_to_rgb0.xyz, sig), dot(m.ycc_to_rgb1.xyz, sig), dot(m.ycc_to_rgb2.xyz, sig));
    float3 lin = float3(dovi_ipt_pq_eotf(lms_pq.x), dovi_ipt_pq_eotf(lms_pq.y), dovi_ipt_pq_eotf(lms_pq.z));
    float3 rgb_lin = float3(dot(m.lms_to_rgb0.xyz, lin), dot(m.lms_to_rgb1.xyz, lin), dot(m.lms_to_rgb2.xyz, lin));
    rgb_lin = max(rgb_lin, 0.0f);
    float3 pq = float3(dovi_ipt_pq_oetf(rgb_lin.x), dovi_ipt_pq_oetf(rgb_lin.y), dovi_ipt_pq_oetf(rgb_lin.z));
    rgb_tex.write(half4(half3(saturate(pq)), 1.0h), gid);
}
"""
}
#endif
