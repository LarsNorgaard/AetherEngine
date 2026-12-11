import Foundation

/// Smooths the per-frame peak the GPU measures (`ScenePeakMeter`) into the peak of the current scene, for an
/// HDR10 title tone mapped with `VideoProcessingOptions.measuresHDR10ScenePeak`. Modelled on libplacebo's
/// peak detection: a peak that rises is followed quickly, one that falls slowly, and a jump in the frame's
/// mean brightness is a scene cut that restarts both. Pure CPU code, in the PQ domain (0...1), so it is
/// testable without a GPU.
///
/// The constants are a first guess, to be tuned on a device.
struct ScenePeakFilter: Equatable, Sendable {
    /// A frame peak above the smoothed one pulls it up with this period (alpha = 1 / 4).
    static let risePeriodFrames = 4.0
    /// A frame peak below the smoothed one pulls it down with this period (alpha = 1 / 20), and the mean
    /// always moves with it.
    static let fallPeriodFrames = 20.0
    /// A mean brightness change of at least this many dB between the frame and the smoothed mean is a scene cut:
    /// peak and mean restart from the frame's values.
    static let sceneCutHighDB = 3.0
    /// A change of at most this many dB is the same scene. Between the two, the restart is blended in
    /// linearly by where the change falls in the band.
    static let sceneCutLowDB = 1.0
    /// Nit floor for the mean in the dB comparison, so a black frame does not give an infinite change.
    static let minimumMeanNits = 0.1

    /// The smoothed peak, nil before the first measurement.
    private(set) var peakPQ: Double?
    /// The smoothed mean, nil before the first measurement.
    private(set) var meanPQ: Double?

    init() {}

    /// Forgets the scene: the next measurement is taken as it is. For a seek or any other discontinuity.
    mutating func reset() {
        peakPQ = nil
        meanPQ = nil
    }

    /// Takes one frame's measurement (PQ values 0...1) and returns the scene peak after it.
    @discardableResult
    mutating func update(framePeakPQ: Double, frameMeanPQ: Double) -> Double {
        let peak = Self.clamped(framePeakPQ)
        let mean = min(Self.clamped(frameMeanPQ), peak)
        guard let smoothedPeak = peakPQ, let smoothedMean = meanPQ else {
            peakPQ = peak
            meanPQ = mean
            return peak
        }
        let frameNits = max(BT2390ToneCurve.nits(pq: mean), Self.minimumMeanNits)
        let smoothedNits = max(BT2390ToneCurve.nits(pq: smoothedMean), Self.minimumMeanNits)
        let deltaDB = abs(20 * log10(frameNits / smoothedNits))
        // 0 is plain smoothing, 1 a full restart.
        let cut = min(max((deltaDB - Self.sceneCutLowDB) / (Self.sceneCutHighDB - Self.sceneCutLowDB), 0), 1)
        let alpha = peak > smoothedPeak ? 1 / Self.risePeriodFrames : 1 / Self.fallPeriodFrames
        let smoothedPeakNext = smoothedPeak + alpha * (peak - smoothedPeak)
        let smoothedMeanNext = smoothedMean + (1 / Self.fallPeriodFrames) * (mean - smoothedMean)
        let newPeak = smoothedPeakNext * (1 - cut) + peak * cut
        peakPQ = newPeak
        meanPQ = smoothedMeanNext * (1 - cut) + mean * cut
        return newPeak
    }

    private static func clamped(_ v: Double) -> Double {
        v.isFinite ? min(max(v, 0), 1) : 0
    }
}
