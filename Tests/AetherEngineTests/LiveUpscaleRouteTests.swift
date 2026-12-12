import Testing
import CoreGraphics
import Foundation
@testable import AetherEngine

/// Upscaling and debanding live TV: the ML-only plan above 30 fps, the 1080p super-resolution option, what a
/// live session is and is not refused, the live bitrate estimate for the deband stage, and the correction
/// rules for the new option.
@Suite("Live upscale route", .timeLimit(.minutes(3)))
struct LiveUpscaleRouteTests {

    private func geo(_ w: Int, _ h: Int, _ n: Int = 1, _ d: Int = 1) -> SourceGeometry {
        SourceGeometry(width: w, height: h, sarNum: n, sarDen: d)
    }

    /// Sizes up to 1280 wide offered 1.5x and 2x, 1080p offered 2x: what an A15 hands out.
    private static func factors(_ w: Int, _ h: Int) -> [Float] {
        if w <= 1280 { return [1.5, 2] }
        if w <= 1920 { return [2] }
        return []
    }

    private func decide(
        preference: Bool = true, fullHD: Bool = false, superResolution: Bool = false,
        source: SourceGeometry? = nil, frameRate: Double? = nil,
        factors: @escaping (Int, Int) -> [Float] = LiveUpscaleRouteTests.factors,
        display: CGSize = CGSize(width: 3840, height: 2160), demuxedLive: Bool = false, metalFX: Bool = true
    ) -> UpscaleRouteDecision {
        UpscaleRouteDecision.decide(
            preference: preference, osSupportsStage: true, metalFXSupported: metalFX,
            source: source ?? geo(960, 540), isSDR: true, isDolbyVision: false, isEightBit420: true,
            display: display, wirelessAirPlayRoute: false, demuxedAudioLive: demuxedLive,
            mlScaleFactors: factors, fullHD: fullHD, fullHDSuperResolution: superResolution, frameRate: frameRate)
    }

    // MARK: - ML only above 30 fps

    @Test func at50FpsAnMLPlanRunsTheMLPassAlone() throws {
        let decision = decide(frameRate: 50)
        let plan = try #require(decision.plan)
        #expect(plan.scaler == .automatic && plan.mlOnly)
        #expect(plan.mlScale == 2)
        #expect(plan.mlOutputWidth == 1920 && plan.mlOutputHeight == 1080)
        #expect(plan.targetWidth == 3840 && plan.targetHeight == 2160, "the display fit stays the plan's target")
        #expect(!plan.needsMetalFX)
        let line = try #require(decision.logLine(frameRate: 50))
        #expect(line.contains("ML 2x only, no MetalFX (50 fps)"))
        #expect(line.hasPrefix("[Upscale] taken: 960x540 -> 1920x1080"))
    }

    @Test func at24FpsOrAnUnknownRateTheExistingPlanStays() throws {
        for rate in [24.0, 23.976, 25.0, 30.0, nil] {
            let plan = try #require(decide(frameRate: rate).plan)
            #expect(!plan.mlOnly, "rate \(String(describing: rate))")
            #expect(plan.mlScale == 2 && plan.needsMetalFX)
            #expect(plan.mlOutputWidth == 1920 && plan.targetWidth == 3840)
        }
        #expect(decide(frameRate: 24).logLine == "[Upscale] taken: 960x540 -> 3840x2160 (ML 2x to 1920x1080, then MetalFX)")
    }

    @Test func theRateRuleIsStrictlyAbove30() {
        #expect(!UpscaleRouteDecision.runsMLOnly(frameRate: 30))
        #expect(UpscaleRouteDecision.runsMLOnly(frameRate: 30.01))
        #expect(UpscaleRouteDecision.runsMLOnly(frameRate: 59.94))
        #expect(!UpscaleRouteDecision.runsMLOnly(frameRate: nil))
        #expect(!UpscaleRouteDecision.runsMLOnly(frameRate: .nan))
    }

    @Test func withoutAnMLFactorTheOldPlanStaysAtAnyRate() throws {
        let plan = try #require(decide(frameRate: 50, factors: { _, _ in [] }).plan)
        #expect(!plan.mlOnly && plan.mlScale == nil)
        #expect(plan.needsMetalFX, "MetalFX alone, which the overrun logic then turns off")
    }

    @Test func theLargestFactorThatFitsTheDisplayIsTaken() throws {
        let plan = try #require(decide(frameRate: 50, display: CGSize(width: 1920, height: 1080)).plan)
        #expect(plan.mlScale == 2 && plan.mlOnly)
        #expect(plan.mlOutputWidth == 1920 && plan.mlOutputHeight == 1080)
    }

    @Test func anMLOnlyPlanIsADifferentPlanForTheFailureMemory() throws {
        let fast = try #require(decide(frameRate: 50).plan)
        let slow = try #require(decide(frameRate: 24).plan)
        #expect(fast != slow)
    }

    @Test func anMLOnlyPlanNeedsNoMetalFXOnTheDevice() throws {
        #expect(decide(frameRate: 50, metalFX: false).plan?.mlOnly == true)
    }

    @Test func interlacedSourcesComeOutAtTheFieldRate() {
        #expect(UpscaleRouteDecision.outputFrameRate(declared: 25, interlaced: true, deinterlacesPerField: true) == 50)
        #expect(UpscaleRouteDecision.outputFrameRate(declared: 25, interlaced: true, deinterlacesPerField: false) == 25)
        #expect(UpscaleRouteDecision.outputFrameRate(declared: 50, interlaced: false, deinterlacesPerField: true) == 50)
        #expect(UpscaleRouteDecision.outputFrameRate(declared: nil, interlaced: true, deinterlacesPerField: true) == nil)
        #expect(UpscaleRouteDecision.runsMLOnly(frameRate: UpscaleRouteDecision.outputFrameRate(
            declared: 25, interlaced: true, deinterlacesPerField: true)))
    }

    // MARK: - Super resolution on 1080p

    @Test func theOptionGivesA1080pSourceTheMLPass() throws {
        let plan = try #require(decide(preference: false, fullHD: true, superResolution: true,
                                       source: geo(1920, 1080), frameRate: 24).plan)
        #expect(plan.scaler == .automatic && plan.mlScale == 2)
        #expect(plan.mlOutputWidth == 3840 && plan.mlOutputHeight == 2160)
        #expect(!plan.needsMetalFX, "2x of 1080p is the display")
    }

    @Test func at50FpsA1080pSourceRunsTheMLPassAlone() throws {
        let decision = decide(preference: false, fullHD: true, superResolution: true,
                              source: geo(1920, 1080), frameRate: 50)
        let plan = try #require(decision.plan)
        #expect(plan.mlOnly && plan.mlScale == 2)
        #expect(decision.logLine(frameRate: 50)?.contains("ML 2x only, no MetalFX (50 fps)") == true)
    }

    @Test func withoutTheOptionOrAFactor1080pStaysOnLanczos() throws {
        let off = try #require(decide(preference: false, fullHD: true, superResolution: false,
                                      source: geo(1920, 1080), frameRate: 50).plan)
        #expect(off.scaler == .lanczos && !off.mlOnly)
        let none = try #require(decide(preference: false, fullHD: true, superResolution: true,
                                       source: geo(1920, 1080), frameRate: 50, factors: { _, _ in [] }).plan)
        #expect(none.scaler == .lanczos)
        let unusable = try #require(decide(preference: false, fullHD: true, superResolution: true,
                                           source: geo(1920, 1080), frameRate: 50, factors: { _, _ in [1] }).plan)
        #expect(unusable.scaler == .lanczos, "a factor of 1 is no upscale")
    }

    @Test func aFactorThatDoesNotFitTheDisplayFallsBackToLanczosNotMetalFX() throws {
        let plan = try #require(decide(preference: false, fullHD: true, superResolution: true,
                                       source: geo(1920, 1080), frameRate: 24,
                                       display: CGSize(width: 2560, height: 1440)).plan)
        #expect(plan.scaler == .lanczos && plan.mlScale == nil)
        #expect(plan.targetWidth == 2560 && plan.targetHeight == 1440)
    }

    @Test func theOptionDoesNothingWithoutTheFullHDOption() {
        #expect(decide(preference: false, fullHD: false, superResolution: true, source: geo(1920, 1080))
                == .notTaken(.preferenceOff))
        let low = decide(preference: true, fullHD: false, superResolution: true, source: geo(1920, 1080))
        #expect(low == .notTaken(.notBelow1080p), "the low-resolution option alone still refuses 1080p")
    }

    /// AE#1229: 720p is above SD, so the automatic route gives it Lanczos at every frame rate.
    @Test func a720pSourceOnTheAutomaticRouteRunsLanczos() throws {
        let plan = try #require(decide(source: geo(1280, 720), frameRate: 50).plan)
        #expect(plan.scaler == .lanczos && plan.mlScale == nil && !plan.mlOnly)
    }

    @Test func aLowResolutionSourceIsUnaffectedByTheOption() throws {
        let plan = try #require(decide(preference: true, fullHD: true, superResolution: true,
                                       source: geo(960, 540), frameRate: 24).plan)
        #expect(plan.scaler == .automatic && plan.mlScale == 2 && plan.needsMetalFX)
    }

    @Test func theSizePolicyCoversTheAutomaticPlanOnlyWithTheOption() throws {
        let plan = try #require(decide(preference: false, fullHD: true, superResolution: true,
                                       source: geo(1920, 1080), frameRate: 24).plan)
        let on = UpscaleSizePolicy(lowResolution: false, requested: .automatic, fullHD: true, fullHDSuperResolution: true)
        let off = UpscaleSizePolicy(lowResolution: false, requested: .automatic, fullHD: true)
        #expect(on.covers(plan))
        #expect(!off.covers(plan))
        #expect(on.scaler(width: 1920, height: 1080, mlScaleFactors: Self.factors) == .automatic)
        #expect(on.scaler(width: 1920, height: 1080, mlScaleFactors: { _, _ in [] }) == .lanczos)
        #expect(off.scaler(width: 1920, height: 1080, mlScaleFactors: Self.factors) == .lanczos)
    }

    @Test func autoSizeLimitIsLiftedOnlyForTheOption() {
        #expect(!UpscaleRouteDecision.sizeAllowed(width: 1920, height: 1080, scaler: .automatic))
        #expect(UpscaleRouteDecision.sizeAllowed(width: 1920, height: 1080, scaler: .automatic, fullHDSuperResolution: true))
        #expect(!UpscaleRouteDecision.sizeAllowed(width: 3840, height: 2160, scaler: .automatic, fullHDSuperResolution: true))
    }

    // MARK: - Live sessions

    @Test func aLiveTransportStreamIsTakenLikeAnyOtherSource() {
        // The only live-specific refusal is the demuxed-audio one, and a plain MPEG-TS has no companion reader.
        #expect(!SessionOptionCorrection.isDemuxedAudioLive(isLive: true, hasCompanionAudioReader: false))
        #expect(decide(frameRate: 50, demuxedLive: false).plan != nil)
    }

    @Test func aDemuxedAudioLiveStreamIsStillRefused() {
        #expect(SessionOptionCorrection.isDemuxedAudioLive(isLive: true, hasCompanionAudioReader: true))
        #expect(!SessionOptionCorrection.isDemuxedAudioLive(isLive: false, hasCompanionAudioReader: true))
        #expect(decide(frameRate: 50, demuxedLive: true) == .notTaken(.demuxedAudioLive))
    }

    @Test func aDisabledStageOnALiveSessionDoesNotLeaveTheSoftwarePath() {
        #expect(!AetherEngine.upscaleDisableReturnsToNative(softwareOnlyForUpscale: true, isCustomSource: false, isLive: true))
        #expect(AetherEngine.upscaleDisableReturnsToNative(softwareOnlyForUpscale: true, isCustomSource: false, isLive: false))
    }

    @Test func theNewOptionFollowsTheUpscaleCorrectionRules() {
        var current = LoadOptions()
        current.upscalesFullHDVideo = true
        var proposed = current
        proposed.upscalesFullHDWithSuperResolution = true
        #expect(SessionOptionCorrection.upscaleRouteRefusal(isCustomSource: true, current: current, proposed: proposed)
                == .upscaleRouteNeedsFreshLoad)
        #expect(SessionOptionCorrection.upscaleRouteRefusal(isCustomSource: false, current: current, proposed: proposed) == nil)
        #expect(SessionOptionCorrection.upscaleRouteRefusal(isCustomSource: true, current: proposed, proposed: current) == nil,
                "turning it off is honoured in place")
        #expect(SessionOptionCorrection.knownFields.contains("upscalesFullHDWithSuperResolution"))
        #expect(!SessionOptionCorrection.loadIdentityFields.contains("upscalesFullHDWithSuperResolution"))
        #expect(SessionOptionCorrection.changedFields(from: current, to: proposed) == ["upscalesFullHDWithSuperResolution"])
    }

    @Test func theNewOptionIsOffByDefault() {
        #expect(LoadOptions().upscalesFullHDWithSuperResolution == false)
    }

    // MARK: - Deband bitrate measurement

    private func debandDecide(bitrate: Int64?, frameRate: Double? = 50, width: Int = 1280, height: Int = 720,
                              measures: Bool = true) -> DebandRouteDecision {
        DebandRouteDecision.decide(
            mode: .lowBitrate, osSupportsStage: true, width: width, height: height, codec: .h264,
            isSDR: true, isDolbyVision: false, isEightBit420: true,
            videoBitsPerSecond: bitrate, frameRate: frameRate,
            wirelessAirPlayRoute: false, demuxedAudioLive: false, stageFailedEarlier: false,
            measuresUnknownBitrate: measures)
    }

    @Test func anUnknownBitrateWaitsForTheMeasurementWhenAsked() throws {
        let plan = try #require(debandDecide(bitrate: nil).plan)
        #expect(plan.pendingMeasurement && plan.bitsPerPixel == nil)
        #expect(debandDecide(bitrate: nil).logLine?.contains("measuring it over the first 4.0 s") == true)
        #expect(debandDecide(bitrate: nil, frameRate: nil).plan?.pendingMeasurement == true)
        #expect(debandDecide(bitrate: 0).plan?.pendingMeasurement == true)
        #expect(debandDecide(bitrate: nil, measures: false) == .notTaken(.bitrateUnknown))
        #expect(debandDecide(bitrate: 9_500_000).plan?.pendingMeasurement == false)
    }

    @Test func theMeasuredBitrateDecidesWithTheLoadsRule() throws {
        let pending = try #require(debandDecide(bitrate: nil).plan)
        // TV2: 1280x720 at 50 fps, about 9.5 Mbit/s: 0.21 bits per pixel, below the H.264 threshold.
        let tv2 = DebandRouteDecision.decideMeasured(pending, measuredBitsPerSecond: 9_500_000, frameRate: 50)
        let taken = try #require(tv2.plan)
        #expect(!taken.pendingMeasurement)
        #expect(abs((taken.bitsPerPixel ?? 0) - 0.206) < 0.001)
        let rich = DebandRouteDecision.decideMeasured(pending, measuredBitsPerSecond: 14_000_000, frameRate: 50)
        #expect(rich == .notTaken(.bitrateHighEnough))
        let noRate = DebandRouteDecision.decideMeasured(pending, measuredBitsPerSecond: 9_500_000, frameRate: nil)
        #expect(noRate == .notTaken(.frameRateUnknown))
    }

    // MARK: - Estimator

    private func stream(seconds: Double, fps: Double, size: Int, startPts: Double = 0) -> [VideoBitrateEstimator.Sample] {
        let count = Int((seconds * fps).rounded())
        return (0..<count).map { VideoBitrateEstimator.Sample(size: size, pts: startPts + Double($0) / fps) }
    }

    @Test func theEstimateSumsTheFirstFourSecondsOfStreamTime() throws {
        // 25 fps, 5000 bytes a packet: 100 packets in the first 4 s, 500 000 bytes, 1000 kbps.
        let m = try #require(VideoBitrateEstimator.measure(stream(seconds: 5.2, fps: 25, size: 5000)))
        #expect(m.packets == 100)
        #expect(m.seconds == 4)
        #expect(abs(m.kbps - 1000) < 0.001)
        #expect(abs(m.framesPerSecond - 25) < 0.001)
    }

    @Test func noEstimateBeforeTheSpanReachesTheWindow() {
        #expect(VideoBitrateEstimator.measure([]) == nil)
        #expect(VideoBitrateEstimator.measure(stream(seconds: 3.9, fps: 25, size: 5000)) == nil)
        #expect(VideoBitrateEstimator.measure(stream(seconds: 4.0, fps: 25, size: 5000)) == nil,
                "the last packet is at 3.96 s")
    }

    @Test func reorderedPresentationTimesStillMeasure() throws {
        // Decode order P B B B per group: the first packet is not the earliest in presentation order.
        var samples: [VideoBitrateEstimator.Sample] = []
        for gop in 0..<60 {
            let t = Double(gop) * 0.12
            samples += [(t + 0.12, 8000), (t + 0.04, 2000), (t, 2000), (t + 0.08, 2000)]
                .map { VideoBitrateEstimator.Sample(size: $0.1, pts: $0.0) }
        }
        let m = try #require(VideoBitrateEstimator.measure(samples))
        // Every 0.12 s carries 14 000 bytes (933 kbps); the 4 s window holds 464 000 bytes, 928 kbps.
        #expect(abs(m.kbps - 928) < 1)
    }

    @Test func aSeamRestartsTheMeasurement() throws {
        var samples = stream(seconds: 3, fps: 25, size: 9000)
        samples += stream(seconds: 5, fps: 25, size: 1000, startPts: 500)
        let m = try #require(VideoBitrateEstimator.measure(samples))
        #expect(abs(m.kbps - 200) < 0.001, "only the packets after the jump count: 100 x 1000 bytes in 4 s")
        let short = stream(seconds: 3, fps: 25, size: 9000) + stream(seconds: 2, fps: 25, size: 1000, startPts: 500)
        #expect(VideoBitrateEstimator.measure(short) == nil)
    }

    @Test func unusableSamplesAreIgnored() throws {
        var samples = stream(seconds: 5.2, fps: 25, size: 5000)
        samples.insert(.init(size: 5000, pts: .nan), at: 3)
        samples.insert(.init(size: 0, pts: 1.01), at: 10)
        samples.insert(.init(size: 5000, pts: .infinity), at: 20)
        let m = try #require(VideoBitrateEstimator.measure(samples))
        #expect(m.packets == 100)
        #expect(abs(m.kbps - 1000) < 0.001)
    }

    private final class Reports: @unchecked Sendable {
        private let lock = NSLock()
        private var all: [VideoBitrateEstimator.Measurement] = []
        func add(_ m: VideoBitrateEstimator.Measurement) { lock.lock(); all.append(m); lock.unlock() }
        var value: [VideoBitrateEstimator.Measurement] { lock.lock(); defer { lock.unlock() }; return all }
    }

    @Test func theMeterReportsOnceAndOnlyForItsStream() throws {
        let meter = VideoBitrateMeter()
        let reports = Reports()
        meter.arm(streamIndex: 0, timeBase: 1.0 / 90_000) { reports.add($0) }
        #expect(meter.isArmed)
        for i in 0..<130 {
            let ticks = Int64(Double(i) / 25 * 90_000)
            meter.observe(streamIndex: 1, size: 99_999, pts: ticks, dts: ticks)   // audio: not counted
            meter.observe(streamIndex: 0, size: 5000, pts: ticks, dts: ticks)
        }
        let all = reports.value
        #expect(all.count == 1)
        #expect(abs((all.first?.kbps ?? 0) - 1000) < 15, "a packet on the window edge may fall either side")
        #expect(!meter.isArmed)
        meter.observe(streamIndex: 0, size: 5000, pts: 90_000 * 60, dts: 90_000 * 60)
        #expect(reports.value.count == 1)
    }

    @Test func theMeterFallsBackToTheDecodeTimeAndIgnoresAnUnarmedStream() {
        let meter = VideoBitrateMeter()
        let reports = Reports()
        meter.observe(streamIndex: 0, size: 5000, pts: 0, dts: 0)
        meter.arm(streamIndex: 0, timeBase: 1.0 / 1000) { reports.add($0) }
        for i in 0..<130 {
            let ms = Int64(i * 40)
            meter.observe(streamIndex: 0, size: 5000, pts: Int64.min, dts: ms)
        }
        #expect(reports.value.count == 1)
        let off = VideoBitrateMeter()
        off.arm(streamIndex: 0, timeBase: 0) { reports.add($0) }
        #expect(!off.isArmed, "no time base, nothing to measure")
    }

    // MARK: - Switches

    @Test func theSwitchesGateTheStagesIndependently() {
        let switches = PictureEnhancementSwitches()
        #expect(switches.upscaleRuns && switches.debandRuns)
        switches.debandBitrateSettled = false
        #expect(switches.upscaleRuns && !switches.debandRuns, "a pending measurement holds only the deband stage")
        switches.debandBitrateSettled = true
        switches.enhancementsEnabled = false
        #expect(!switches.upscaleRuns && !switches.debandRuns)
        switches.enhancementsEnabled = true
        #expect(switches.upscaleRuns && switches.debandRuns)
    }
}
