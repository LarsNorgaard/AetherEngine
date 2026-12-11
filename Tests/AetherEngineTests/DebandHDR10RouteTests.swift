import Testing
@testable import AetherEngine

@Suite("HDR10 deband route")
struct DebandHDR10RouteTests {

    /// A 4K24 HEVC HDR10 source at 60 Mbps unless a test says otherwise.
    private func decide(
        mode: DebandMode = .off, debandsHDR: Bool = true, isHDR10: Bool = true, dv: Bool = false,
        sdr: Bool = false, eightBit: Bool = false, airPlay: Bool = false
    ) -> DebandRouteDecision {
        DebandRouteDecision.decide(
            mode: mode, osSupportsStage: true, width: 3840, height: 2160, codec: .hevc,
            isSDR: sdr, isDolbyVision: dv, isEightBit420: eightBit,
            videoBitsPerSecond: 60_000_000, frameRate: 24,
            wirelessAirPlayRoute: airPlay, demuxedAudioLive: false, stageFailedEarlier: false,
            debandsHDR: debandsHDR, isHDR10: isHDR10)
    }

    @Test func hdr10IsTakenWithAnHDRPlanEvenWhenDebandingIsOff() throws {
        let plan = try #require(decide(mode: .off).plan)
        #expect(plan.hdr)
        #expect(plan.mode == .always)
        #expect(!plan.pendingMeasurement)
        #expect(plan.width == 3840 && plan.height == 2160 && plan.codec == .hevc)
    }

    @Test func hdr10IgnoresTheBitrateRuleWhateverTheSDRMode() throws {
        #expect(try #require(decide(mode: .lowBitrate).plan).hdr)
        #expect(try #require(decide(mode: .always).plan).hdr)
    }

    @Test func hdr10WithTheOptionOffIsNotTakenAsBefore() {
        #expect(decide(mode: .always, debandsHDR: false) == .notTaken(.hdrOrDolbyVision))
        #expect(decide(mode: .lowBitrate, debandsHDR: false) == .notTaken(.hdrOrDolbyVision))
        #expect(decide(mode: .off, debandsHDR: false) == .notTaken(.preferenceOff))
    }

    @Test func dolbyVisionIsNeverTakenWhateverTheOption() {
        #expect(decide(mode: .always, dv: true) == .notTaken(.hdrOrDolbyVision))
        #expect(decide(mode: .off, dv: true) == .notTaken(.preferenceOff))
    }

    @Test func hlgIsNeverTaken() {
        #expect(decide(mode: .always, isHDR10: false) == .notTaken(.hdrOrDolbyVision))
        #expect(decide(mode: .off, isHDR10: false) == .notTaken(.preferenceOff))
    }

    @Test func hdr10StillHonoursTheRouteChecks() {
        #expect(decide(airPlay: true) == .notTaken(.wirelessAirPlayRoute))
    }

    @Test func anSDRSourceIsUnchangedByTheHDROption() throws {
        let plan = try #require(decide(mode: .always, isHDR10: false, sdr: true, eightBit: true).plan)
        #expect(!plan.hdr && plan.mode == .always)
        #expect(decide(mode: .off, isHDR10: false, sdr: true, eightBit: true) == .notTaken(.preferenceOff))
    }

    @Test func theLogLineSaysHDR10AndTheGrain() {
        #expect(decide().logLine
                == "[Deband] taken: 3840x2160, codec hevc, HDR10, libplacebo defaults, HDR grain 1.33")
    }

    @Test func aMeasuredDecisionKeepsAnHDRPlan() throws {
        let plan = try #require(decide().plan)
        #expect(DebandRouteDecision.decideMeasured(plan, measuredBitsPerSecond: 90_000_000, frameRate: 24)
                == .taken(plan))
    }

    @Test func theHDRGrainIsAThirdOfTheSDRGrain() {
        #expect(abs(DebandReference.hdrGrain * 3 - DebandReference.grain) < 1e-7)
    }

    // MARK: - Rebuild

    @Test func aRebuildKeepsAnHDRPlanWhileDebandingIsOffAndTheHDROptionIsOn() throws {
        let plan = try #require(decide().plan)
        var options = LoadOptions()
        options.debanding = .off
        options.debandsHDR = true
        #expect(DebandPlan.forRebuild(plan, options: options, stageDisabled: false) == plan)
    }

    @Test func aRebuildDropsAnHDRPlanOnceTheHDROptionIsOff() throws {
        let plan = try #require(decide().plan)
        var options = LoadOptions()
        options.debanding = .always
        options.debandsHDR = false
        #expect(DebandPlan.forRebuild(plan, options: options, stageDisabled: false) == nil)
    }

    @Test func aRebuildKeepsAnSDRPlanOnlyWhileDebandingIsOn() throws {
        let plan = try #require(decide(mode: .always, isHDR10: false, sdr: true, eightBit: true).plan)
        var options = LoadOptions()
        options.debanding = .always
        #expect(DebandPlan.forRebuild(plan, options: options, stageDisabled: false) == plan)
        options.debanding = .off
        options.debandsHDR = true
        #expect(DebandPlan.forRebuild(plan, options: options, stageDisabled: false) == nil)
    }

    @Test func aRebuildDropsAPlanWhoseStageSwitchedItselfOff() throws {
        let plan = try #require(decide().plan)
        var options = LoadOptions()
        options.debandsHDR = true
        #expect(DebandPlan.forRebuild(plan, options: options, stageDisabled: true) == nil)
        #expect(DebandPlan.forRebuild(nil, options: options, stageDisabled: false) == nil)
    }

    @Test func theOptionIsOffByDefaultAndCorrectable() {
        #expect(LoadOptions().debandsHDR == false)
        #expect(SessionOptionCorrection.knownFields.contains("debandsHDR"))
        #expect(!SessionOptionCorrection.loadIdentityFields.contains("debandsHDR"))
        var proposed = LoadOptions()
        proposed.debandsHDR = true
        #expect(SessionOptionCorrection.changedFields(from: LoadOptions(), to: proposed) == ["debandsHDR"])
    }

    @Test func turningTheHDROptionOnIsRefusedOnACustomSourceOnly() {
        var proposed = LoadOptions()
        proposed.debandsHDR = true
        #expect(SessionOptionCorrection.debandRouteRefusal(
            isCustomSource: true, current: LoadOptions(), proposed: proposed) == .debandRouteNeedsFreshLoad)
        #expect(SessionOptionCorrection.debandRouteRefusal(
            isCustomSource: false, current: LoadOptions(), proposed: proposed) == nil)
        #expect(SessionOptionCorrection.debandRouteRefusal(
            isCustomSource: true, current: proposed, proposed: LoadOptions()) == nil)
    }
}
