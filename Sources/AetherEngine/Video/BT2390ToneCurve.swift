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
    /// The frame's RPU L1 `max_pq`: the brightest pixel in this frame (FEL-to-HDR10 only).
    case l1Max
    /// The RPU's `source_max_pq`, when the frame carries no L1 block (FEL-to-HDR10 only).
    case sourceMaxPQ
    /// Dolby Vision Profile 5 Level 1: each scene's own peak from the RPU, never above the title's peak
    /// (`BT2390ToneCurve.scenePeakNits`). `VideoProcessingStatus.sourcePeakNits` is then the title's peak.
    case dolbyVisionL1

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
///
/// The optional trim (`DoviL2TrimShape`, CB1's signed CM2.9 L2 curve) composes after the roll-off, on the
/// target's PQ range: `m` (the roll-off's value) goes to `trimT · F(m / trimT)`. Neutral words leave every
/// value as it is, and the shader skips the whole evaluation for them, so paths without a trim pay nothing.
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
    /// The target peak in PQ (`F`'s domain: x = m / trimT).
    var trimT: Float
    /// The trim words, centred and normalized (`DoviL2TrimShape`); 0 is neutral.
    var trimS: Float
    var trimO: Float
    var trimG: Float

    /// The params that leave every value as it is: the knee sits above any PQ value, and `frameChainToneMap`
    /// returns `e` for `e < kneePQ`. 16 is far above the 1.0 of PQ and finite, so a fast-math compile cannot
    /// read the compare as against infinity. The scale and the cubic are 0 so the unused roll-off stays finite.
    /// The trim is neutral, and `trimT` 1 keeps the unused division finite.
    static let identity = FrameChainToneMapParams(kneePQ: 16, xScale: 0, xOffset: 0, c0: 0, c1: 0, c2: 0, c3: 0,
                                                  trimT: 1, trimS: 0, trimO: 0, trimG: 0)

    private init(kneePQ: Float, xScale: Float, xOffset: Float, c0: Float, c1: Float, c2: Float, c3: Float,
                 trimT: Float, trimS: Float, trimO: Float, trimG: Float) {
        self.kneePQ = kneePQ
        self.xScale = xScale
        self.xOffset = xOffset
        self.c0 = c0
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.trimT = trimT
        self.trimS = trimS
        self.trimO = trimO
        self.trimG = trimG
    }

    /// The params of `curve` alone, its trim neutral.
    init(_ curve: BT2390ToneCurve) {
        self.init(curve, trim: nil)
    }

    /// The params of `curve` with `trim` (nil: neutral) composed after its roll-off.
    init(_ curve: BT2390ToneCurve, trim: DoviL2TrimShape?) {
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
        trimT = Float(BT2390ToneCurve.pq(nits: curve.targetPeakNits))
        trimS = Float(trim?.slopeTrim ?? 0)
        trimO = Float(trim?.offsetTrim ?? 0)
        trimG = Float(trim?.powerTrim ?? 0)
    }

    /// `frameChainToneMap` for one component, as the shader evaluates it in Float: the CPU mirror. The
    /// roll-off first, then the trim on its result — the same order and the same expressions the Metal
    /// helper runs, so a test that compares them compares the shader itself.
    func apply(_ e: Float) -> Float {
        let x = min(max(e * xScale - xOffset, 0), 1)
        let p = ((c3 * x + c2) * x + c1) * x + c0
        var m = e < kneePQ ? e : p
        if trimS != 0 || trimO != 0 || trimG != 0 {
            let tx = min(max(m / trimT, 0), 1)
            let y = 1 - tx
            let u = tx * tx * y * y
            let v = trimO * y + trimS * tx - 4 * trimG * tx * y
            m = trimT * u * v + m
        }
        return m
    }

    /// The largest value the curve gives (its roll-off at x = 1), `frameChainToneMapCeiling` in the shader.
    var ceiling: Float { kneePQ <= 1 ? c0 + c1 + c2 + c3 : 1 }

    /// The Profile 5 tone map on intensity, as `dovi_ipt_pq_rgb` evaluates it: the curve applied to the IPT
    /// intensity `i` and the factor the two chroma components are scaled by (`min(i' / i, i / i')`, never
    /// below 0, and 1 for `i <= 0`). Below the knee the intensity is unchanged and the factor exactly 1.
    func mapIntensity(_ i: Float) -> (intensity: Float, chromaScale: Float) {
        let mapped = apply(i)
        let scale: Float = i > 0 ? max(min(mapped / i, i / mapped), 0) : 1
        return (mapped, scale)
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
        let selection: Selection
        if peak > targetPeakNits {
            // Never nil in practice: the title's curve exists and a lower scene peak only raises the target's share.
            let params = BT2390ToneCurve(sourcePeakNits: peak, targetPeakNits: targetPeakNits)
                .map { FrameChainToneMapParams($0) } ?? titleSelection.params
            selection = Selection(params: params, scenePeakNits: peak, toneMaps: true)
        } else {
            selection = Selection(params: .identity, scenePeakNits: peak, toneMaps: false)
        }
        let changed = cached != selection
        cachedL1 = l1MaxPQ
        cached = selection
        return (selection, changed)
    }
}
