import Foundation

/// The BT.2390 EETF (ITU-R BT.2390, section 5.4.1) from a source peak to a lower target peak, on PQ values
/// (AE#957). Below the knee the picture is left as it is; from the knee a Hermite spline rolls the rest of
/// the source range off into the target's top. Applied to each PQ-coded R'G'B' component, as BT.2390 does:
/// highlights above the target move toward white rather than clipping a channel.
///
/// Black is not mapped (source and target black are 0, as on an OLED), so everything below the knee is
/// unchanged to the code value. A black level lift for a panel with raised black can come later.
///
/// This is the CPU reference: `FrameChainToneMapParams` carries the same numbers to the shader.
struct BT2390ToneCurve: Equatable, Sendable {
    let sourcePeakNits: Double
    let targetPeakNits: Double
    /// PQ of the source peak: the top of the range the curve works on.
    let sourcePeakPQ: Double
    /// The target peak on the curve's 0...1 scale (PQ of the target over PQ of the source peak).
    let maxLum: Double
    /// Where the roll-off starts on the same scale (BT.2390's KS).
    let kneeStart: Double

    /// Nil when there is nothing to map (the target is at or above the source peak), when a value is not a
    /// usable luminance (0 to 10000 nit), or when the target is below a third of the source peak on the
    /// curve's scale (about 5 nit for a 1000 nit source): BT.2390's knee would then fall below 0, and a
    /// spline from 0 turns back down before it reaches the target.
    init?(sourcePeakNits: Double, targetPeakNits: Double) {
        guard sourcePeakNits.isFinite, targetPeakNits.isFinite, targetPeakNits > 0, sourcePeakNits <= 10_000,
              targetPeakNits < sourcePeakNits else { return nil }
        let peakPQ = Self.pq(nits: sourcePeakNits)
        let maxLum = Self.pq(nits: targetPeakNits) / peakPQ
        guard maxLum >= 1.0 / 3 else { return nil }
        self.sourcePeakNits = sourcePeakNits
        self.targetPeakNits = targetPeakNits
        sourcePeakPQ = peakPQ
        self.maxLum = maxLum
        kneeStart = 1.5 * maxLum - 0.5
    }

    /// One PQ value (0...1) through the curve. Values above the source peak land on the target peak.
    func map(pq e: Double) -> Double {
        let e1 = min(max(e / sourcePeakPQ, 0), 1)
        guard e1 >= kneeStart else { return e }
        let t = (e1 - kneeStart) / (1 - kneeStart)
        let t2 = t * t, t3 = t2 * t
        let p = (2 * t3 - 3 * t2 + 1) * kneeStart + (t3 - 2 * t2 + t) * (1 - kneeStart) + (-2 * t3 + 3 * t2) * maxLum
        return p * sourcePeakPQ
    }

    /// Where the roll-off starts, in nit (464 for a 1000 nit source and a 600 nit target).
    var kneeNits: Double { Self.nits(pq: kneeStart * sourcePeakPQ) }

    /// The light level in nit after the curve, for one light level in nit before it.
    func map(nits: Double) -> Double { Self.nits(pq: map(pq: Self.pq(nits: nits))) }

    /// The HDR10 metadata of the mapped picture: the target is the new mastering peak, and MaxCLL / MaxFALL
    /// are mapped by the same curve (0, which means unknown, stays 0).
    func outputMetadata(from source: HDR10StaticMetadata) -> HDR10StaticMetadata {
        func mapped(_ level: Int) -> Int {
            level > 0 ? max(1, Int(map(nits: Double(level)).rounded())) : 0
        }
        let maxCLL = mapped(source.maxCLL)
        let maxFALL = mapped(source.maxFALL)
        return HDR10StaticMetadata(maxCLL: maxCLL, maxFALL: maxCLL > 0 ? min(maxFALL, maxCLL) : maxFALL,
                                   masteringPeakNits: targetPeakNits, masteringMinNits: source.masteringMinNits)
    }

    // MARK: - PQ (SMPTE ST 2084)

    private static let m1 = 2610.0 / 16384
    private static let m2 = 2523.0 / 4096 * 128
    private static let c1 = 3424.0 / 4096
    private static let c2 = 2413.0 / 4096 * 32
    private static let c3 = 2392.0 / 4096 * 32

    /// The PQ value (0...1) of a luminance in nit.
    static func pq(nits: Double) -> Double {
        let y = pow(min(max(nits, 0), 10_000) / 10_000, m1)
        return pow((c1 + c2 * y) / (1 + c3 * y), m2)
    }

    /// The luminance in nit of a PQ value (0...1).
    static func nits(pq e: Double) -> Double {
        let p = pow(min(max(e, 0), 1), 1 / m2)
        return 10_000 * pow(max(p - c1, 0) / (c2 - c3 * p), 1 / m1)
    }

    /// The peak of one Dolby Vision scene in nit: its Level 1 `max_pq` (0...1) through the PQ EOTF, never
    /// above the title's peak. The title peak is the one the static plan already proved reachable, and a
    /// Level 1 above it is mastering noise. `titlePeakNits` when the RPU has no Level 1 or it says 0.
    static func scenePeakNits(l1MaxPQ: Double?, titlePeakNits: Double) -> Double {
        guard let l1MaxPQ, l1MaxPQ.isFinite, l1MaxPQ > 0 else { return titlePeakNits }
        return min(max(nits(pq: l1MaxPQ), 0), titlePeakNits)
    }
}

/// Which of the source's values set the peak the curve maps from.
public enum ToneMapSourcePeak: String, Equatable, Sendable {
    /// The mastering display's peak luminance.
    case mastering
    /// MaxCLL, the brightest pixel in the title, when it is below the mastering peak.
    case maxCLL
    /// Dolby Vision Level 1: each scene's own peak from the RPU, never above the title's peak
    /// (`BT2390ToneCurve.scenePeakNits`). `VideoProcessingStatus.sourcePeakNits` is then the title's peak.
    case dolbyVisionL1
    /// An HDR10 title whose scene peak the engine measures on the GPU (`VideoProcessingOptions.measuresHDR10ScenePeak`),
    /// never above the title's peak. `VideoProcessingStatus.sourcePeakNits` is then the title's peak, which
    /// is the static choice (MaxCLL when lower, else mastering).
    case measured

    /// MaxCLL when it is known (above 0) and below the mastering peak, else the mastering peak. Nil when
    /// the source gives neither.
    static func choose(masteringPeakNits: Double?, maxCLL: Int?) -> (nits: Double, from: ToneMapSourcePeak)? {
        let mastering = masteringPeakNits.flatMap { $0 > 0 ? $0 : nil }
        let brightest = maxCLL.flatMap { $0 > 0 ? Double($0) : nil }
        switch (mastering, brightest) {
        case let (m?, b?): return b < m ? (b, .maxCLL) : (m, .mastering)
        case let (m?, nil): return (m, .mastering)
        case let (nil, b?): return (b, .maxCLL)
        case (nil, nil): return nil
        }
    }
}

/// Layout matches `FrameChainToneMapParams` in `FrameChainShaderSource`. The roll-off is BT.2390's Hermite
/// spline expanded into one cubic in the spline's own coordinate and scaled to PQ, so the shader spends one
/// fused multiply-add on the coordinate and three on the cubic per component. On the A12 the chain is
/// limited by arithmetic: written out term by term, the curve took 4.5 ms of GPU time per 4K frame.
struct FrameChainToneMapParams: Equatable {
    /// The knee in PQ: values below it pass unchanged.
    var kneePQ: Float
    /// The spline's coordinate is `saturate(e * xScale - xOffset)`.
    var xScale: Float
    var xOffset: Float
    /// The roll-off in PQ: `((c3 * x + c2) * x + c1) * x + c0`.
    var c0: Float
    var c1: Float
    var c2: Float
    var c3: Float

    /// The params that leave every value as it is: the knee sits above any PQ value, and `frameChainToneMap`
    /// returns `e` for `e < kneePQ` (the roll-off it computes beside it is discarded). 16 is far above the
    /// 1.0 of PQ and above what the PQ OETF gives for any RGB the reconstruction can produce, and it is
    /// finite, so a fast-math compile cannot read the compare as against infinity. The scale and the cubic
    /// are 0 so the unused roll-off stays finite.
    static let identity = FrameChainToneMapParams(kneePQ: 16, xScale: 0, xOffset: 0, c0: 0, c1: 0, c2: 0, c3: 0)

    private init(kneePQ: Float, xScale: Float, xOffset: Float, c0: Float, c1: Float, c2: Float, c3: Float) {
        self.kneePQ = kneePQ
        self.xScale = xScale
        self.xOffset = xOffset
        self.c0 = c0
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
    }

    /// `frameChainToneMap` for one component, as the shader evaluates it in Float: the CPU mirror.
    func apply(_ e: Float) -> Float {
        let x = min(max(e * xScale - xOffset, 0), 1)
        let p = ((c3 * x + c2) * x + c1) * x + c0
        return e < kneePQ ? e : p
    }

    /// The largest value the curve gives (its roll-off at x = 1), `frameChainToneMapCeiling` in the shader.
    /// Params that leave every value as it is have none below PQ's 1.0.
    var ceiling: Float { kneePQ <= 1 ? c0 + c1 + c2 + c3 : 1 }

    /// The Profile 5 tone map on intensity, as `dovi_ipt_pq_rgb` evaluates it: the curve applied to the IPT
    /// intensity `i` and the factor the two chroma components are scaled by (`min(i' / i, i / i')`, never
    /// below 0, and 1 for `i <= 0`). Below the knee the intensity is unchanged and the factor exactly 1.
    func mapIntensity(_ i: Float) -> (intensity: Float, chromaScale: Float) {
        let mapped = apply(i)
        let scale: Float = i > 0 ? max(min(mapped / i, i / mapped), 0) : 1
        return (mapped, scale)
    }

    /// The tone map of a PQ-coded BT.2020 RGB triple on its ICtCp intensity, as `frameChainToneMap` evaluates it
    /// in the shader: below the knee in every channel the triple comes back as it is; otherwise I goes
    /// through the curve, Ct and Cp are scaled by `mapIntensity`'s factor, and the result is converted back,
    /// clamped to 0 in linear light, saturated and limited to `ceiling`.
    func mapRGB(_ e: SIMD3<Float>) -> SIMD3<Float> {
        if e.x < kneePQ && e.y < kneePQ && e.z < kneePQ { return e }
        let lin = SIMD3(Self.pqEOTF(e.x), Self.pqEOTF(e.y), Self.pqEOTF(e.z))
        let lms = ICtCpMatrices.rgbToLMS * lin
        let lp = SIMD3(Self.pqOETF(lms.x), Self.pqOETF(lms.y), Self.pqOETF(lms.z))
        let ictcp = ICtCpMatrices.lmsPQToICtCp * lp
        let (i2, s) = mapIntensity(ictcp.x)
        let back = ICtCpMatrices.ictcpToLMSPQ * SIMD3(i2, ictcp.y * s, ictcp.z * s)
        let lms2 = SIMD3(Self.pqEOTF(back.x), Self.pqEOTF(back.y), Self.pqEOTF(back.z))
        let rgb = ICtCpMatrices.lmsToRGB * lms2
        let pq = SIMD3(Self.pqOETF(max(rgb.x, 0)), Self.pqOETF(max(rgb.y, 0)), Self.pqOETF(max(rgb.z, 0)))
        let top = ceiling
        return SIMD3(min(min(max(pq.x, 0), 1), top), min(min(max(pq.y, 0), 1), top), min(min(max(pq.z, 0), 1), top))
    }

    /// SMPTE ST 2084 for one component in Float, `frameChainPQEOTF` / `frameChainPQOETF` in the shader.
    static func pqEOTF(_ e: Float) -> Float {
        let m1: Float = 0.1593017578125, m2: Float = 78.84375
        let c1: Float = 0.8359375, c2: Float = 18.8515625, c3: Float = 18.6875
        let ep = e > 0 ? powf(e, 1 / m2) : 0
        let num = max(ep - c1, 0)
        let den = max(c2 - c3 * ep, 1e-6)
        let x = num / den
        return x > 0 ? powf(x, 1 / m1) : 0
    }

    static func pqOETF(_ l: Float) -> Float {
        let m1: Float = 0.1593017578125, m2: Float = 78.84375
        let c1: Float = 0.8359375, c2: Float = 18.8515625, c3: Float = 18.6875
        let lm = l > 0 ? powf(l, m1) : 0
        let x = (c1 + c2 * lm) / (1 + c3 * lm)
        return x > 0 ? powf(x, m2) : 0
    }

    init(_ curve: BT2390ToneCurve) {
        let ks = curve.kneeStart, peak = curve.sourcePeakPQ, m = curve.maxLum
        let rollOff = 1 - ks
        kneePQ = Float(ks * peak)
        xScale = Float(1 / (peak * rollOff))
        xOffset = Float(ks / rollOff)
        // (2t^3 - 3t^2 + 1) ks + (t^3 - 2t^2 + t)(1 - ks) + (3t^2 - 2t^3) m, collected by power of t.
        c0 = Float(ks * peak)
        c1 = Float(rollOff * peak)
        c2 = Float((-3 * ks - 2 * rollOff + 3 * m) * peak)
        c3 = Float((2 * ks + rollOff - 2 * m) * peak)
    }
}

/// Which tone map params a Dolby Vision Profile 5 frame gets (follows Level 1), pure so it is testable without
/// a GPU. With `followsLevel1` the scene's peak (`BT2390ToneCurve.scenePeakNits`) picks the params: above the
/// target, the curve from that peak; at or below it, `FrameChainToneMapParams.identity`, so a dim scene passes
/// untouched. Without it, the title's curve every frame. The params are rebuilt only when the Level 1 peak
/// changes from the last frame (a shot lasts many frames), so a steady scene allocates and computes nothing.
struct SceneToneMapSelector {
    struct Selection: Equatable {
        var params: FrameChainToneMapParams
        /// The scene's peak in nit (the title's when Level 1 is off or missing).
        var scenePeakNits: Double
        /// False when the scene is at or below the target and passes unchanged.
        var toneMaps: Bool
    }

    let titlePeakNits: Double
    let targetPeakNits: Double
    let followsLevel1: Bool
    private let titleSelection: Selection
    private var cachedL1: Double?
    private var cachedCode: Int?
    private var cached: Selection?

    /// `curve` is the plan's static curve: its source peak is the title's.
    init(curve: BT2390ToneCurve, followsLevel1: Bool) {
        titlePeakNits = curve.sourcePeakNits
        targetPeakNits = curve.targetPeakNits
        self.followsLevel1 = followsLevel1
        titleSelection = Selection(params: FrameChainToneMapParams(curve), scenePeakNits: curve.sourcePeakNits,
                                   toneMaps: true)
    }

    /// The params for a frame whose RPU has this Level 1 `max_pq` (nil: none). `changed` is true when the
    /// selection differs from the one before it (the first frame included), for the log.
    mutating func select(l1MaxPQ: Double?) -> (selection: Selection, changed: Bool) {
        guard followsLevel1 else { return (titleSelection, false) }
        if let cached, cachedL1 == l1MaxPQ { return (cached, false) }
        let peak = BT2390ToneCurve.scenePeakNits(l1MaxPQ: l1MaxPQ, titlePeakNits: titlePeakNits)
        let selection = makeSelection(peakNits: peak)
        let changed = cached != selection
        cachedL1 = l1MaxPQ
        cachedCode = nil
        cached = selection
        return (selection, changed)
    }

    /// The params for a frame whose scene peak was measured (`ScenePeakFilter`), as a PQ value (0...1). The peak
    /// is clamped to the title's, and a scene at or below the target gets the identity params, as with Level 1.
    /// The params are rebuilt only when the peak moved by at least one 10-bit PQ code from the last one built;
    /// `changed` is then true (the first call included). Ignores `followsLevel1`.
    mutating func select(measuredPeakPQ: Double) -> (selection: Selection, changed: Bool) {
        let titlePQ = BT2390ToneCurve.pq(nits: titlePeakNits)
        let pq = measuredPeakPQ.isFinite ? min(max(measuredPeakPQ, 0), titlePQ) : titlePQ
        let code = Int((pq * 1023).rounded())
        if let cached, cachedCode == code { return (cached, false) }
        // The title's own peak, exactly, when the measurement reaches it: the PQ round trip is not exact.
        let peak = pq >= titlePQ ? titlePeakNits : min(BT2390ToneCurve.nits(pq: pq), titlePeakNits)
        let selection = makeSelection(peakNits: peak)
        cachedCode = code
        cachedL1 = nil
        cached = selection
        return (selection, true)
    }

    private func makeSelection(peakNits peak: Double) -> Selection {
        guard peak > targetPeakNits else { return Selection(params: .identity, scenePeakNits: peak, toneMaps: false) }
        // Never nil: the title's curve exists and a lower scene peak only raises the target's share of it.
        let params = BT2390ToneCurve(sourcePeakNits: peak, targetPeakNits: targetPeakNits)
            .map { FrameChainToneMapParams($0) } ?? titleSelection.params
        return Selection(params: params, scenePeakNits: peak, toneMaps: true)
    }
}

/// The matrices `FrameChainToneMapParams.mapRGB` and the shader's `frameChainToneMap` convert with (ITU-R BT.2100
/// table 7 and 9), as three rows each. The forward ones are the standard's integers over 4096, exact in Float.
/// The inverses are the exact inverses of those: the cofactor matrix over the determinant, worked in rational
/// arithmetic (det of RGB to LMS is 1562665/8388608, det of LMS' to ICtCp 129174029/16777216) and rounded to
/// twelve digits, which the shader carries. `FrameChainToneMapOnICtCpIntensityTests` checks forward times
/// inverse against the identity.
enum ICtCpMatrices {
    struct Matrix3 {
        var r0: SIMD3<Float>, r1: SIMD3<Float>, r2: SIMD3<Float>
        static func * (m: Matrix3, v: SIMD3<Float>) -> SIMD3<Float> {
            SIMD3((m.r0 * v).sum(), (m.r1 * v).sum(), (m.r2 * v).sum())
        }
    }

    static let rgbToLMS = Matrix3(r0: SIMD3(0.412109375, 0.52392578125, 0.06396484375),
                                  r1: SIMD3(0.166748046875, 0.720458984375, 0.11279296875),
                                  r2: SIMD3(0.024169921875, 0.075439453125, 0.900390625))
    static let lmsToRGB = Matrix3(r0: SIMD3(3.436606694333, -2.506452118656, 0.069845424323),
                                  r1: SIMD3(-0.791329555599, 1.983600451792, -0.192270896193),
                                  r2: SIMD3(-0.025949899691, -0.098913714712, 1.124863614402))
    static let lmsPQToICtCp = Matrix3(r0: SIMD3(0.5, 0.5, 0),
                                      r1: SIMD3(1.61376953125, -3.323486328125, 1.709716796875),
                                      r2: SIMD3(4.378173828125, -4.24560546875, -0.132568359375))
    static let ictcpToLMSPQ = Matrix3(r0: SIMD3(1, 0.008609037038, 0.111029625003),
                                      r1: SIMD3(1, -0.008609037038, -0.111029625003),
                                      r2: SIMD3(1, 0.560031335711, -0.320627174987))
}
