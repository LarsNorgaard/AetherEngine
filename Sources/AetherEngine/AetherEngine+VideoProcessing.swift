import Foundation
import AetherLibavcodec
import AetherLibavformat
import AetherLibavutil

/// #957: the load's side of the picture processing. The decision reads the probe and the display once per
/// load; the published status follows the stage's own events.
extension AetherEngine {

    /// Whether the load settles the panel before it decides the route. AE#348's pre-flight gate runs
    /// beside a VOD load, so the panel can still be switching where the route is chosen. Only an opted-in
    /// HDR10 load gives up that overlap, as a source that may take the dual-layer route does.
    nonisolated static func videoProcessingSettlesPanelFirst(processingOn: Bool, effectiveFormat: VideoFormat) -> Bool {
        processingOn && (effectiveFormat == .hdr10 || effectiveFormat == .hdr10Plus)
    }

    /// Whether the display takes the mapped picture: an HDR10 format on a panel the load has settled and
    /// routes as HDR. An unsettled panel is no answer, because one left in SDR would tone map the mapped
    /// picture a second time.
    nonisolated static func videoProcessingDisplayTakesHDR10(
        effectiveFormat: VideoFormat, panelRoutingSettled: Bool, routingPanelHDR: Bool
    ) -> Bool {
        (effectiveFormat == .hdr10 || effectiveFormat == .hdr10Plus) && panelRoutingSettled && routingPanelHDR
    }

    /// Whether the load settles the panel before it decides the FEL-to-HDR10 route: only an opted-in
    /// load whose dual-layer route was taken, for the same overlap reason as
    /// `videoProcessingSettlesPanelFirst` (which stays false for Dolby Vision, as pinned).
    nonisolated static func dualLayerHDR10SettlesPanelFirst(processingOn: Bool, dualLayerTaken: Bool) -> Bool {
        processingOn && dualLayerTaken
    }

    /// Whether the display takes the FEL-to-HDR10 picture: a panel the load has settled and routes as
    /// HDR. Unlike `videoProcessingDisplayTakesHDR10` there is no format gate — a Profile 7 source reads
    /// `.dolbyVision` — and the route decision itself refuses a display that takes Dolby Vision.
    nonisolated static func dualLayerHDR10DisplayTakesHDR10(
        panelRoutingSettled: Bool, routingPanelHDR: Bool
    ) -> Bool {
        panelRoutingSettled && routingPanelHDR
    }

    /// A Profile 5 plan compiles its Metal pipelines off the decode thread, so the first frame does not pay
    /// for them inside the overrun window (the FEL composer's `prewarmDualLayerDolbyVision` does the same).
    nonisolated static func prewarmDolbyVisionProfile5Pipelines() {
        #if DualLayerDolbyVision && !targetEnvironment(simulator)
        if #available(tvOS 26, iOS 26, macOS 26, visionOS 26, *) {
            BlockingWork.detached(priority: .utility) { DolbyVisionIPTInput.prewarmPipelines() }
        }
        #endif
    }

    /// Whether the load may take the Dolby Vision Profile 5 route for this source (the flag `decide` reads;
    /// the display and the first RPU are asked after it). Only a URL source (a rebuild of a custom-reader
    /// session builds its host without the plan, which would show raw IPT), only HEVC Profile 5, and only
    /// where the display's Dolby Vision support is observable: on macOS without that, a Dolby Vision panel
    /// cannot be told from one without, and the route would replace Apple's Dolby Vision.
    nonisolated static func videoProcessingMayTakeDolbyVisionProfile5(
        processingOn: Bool, probeOpened: Bool, isURLSource: Bool, isHEVC: Bool, profile: Int?,
        capabilitiesObservable: Bool, routedSoftware: Bool
    ) -> Bool {
        // A session routing already put on the software path has no native route to return to when the
        // conversion stops, so it keeps failing fast as it did before the route existed.
        !routedSoftware && processingOn && probeOpened && isURLSource && isHEVC && profile == 5
            && capabilitiesObservable
    }

    /// Whether the load may take the Dolby Vision Profile 8.x route for this source (the flag `decide` reads).
    /// Unlike Profile 5 there is no trait, URL-source or routed-software condition: the base layer is a real
    /// HDR10 picture, so the software host represents it with or without the `DualLayerDolbyVision` trait, a
    /// custom reader serves it, and a mid-session disable falls back to the native route like any HDR10 title.
    nonisolated static func videoProcessingMayTakeDolbyVisionProfile8(
        processingOn: Bool, probeOpened: Bool, isHEVC: Bool, profile: Int?
    ) -> Bool {
        processingOn && probeOpened && isHEVC && profile == 8
    }

    /// Whether the load completes the probe's hvcC from the stream head before the Profile 5 hardware check. A
    /// Profile 5 source with in-band parameter sets (`hev1`, an empty hvcC) is unclassifiable to the strict
    /// verdict and would stay native for that reason alone, the same hole Profile 7 FEL had. Only a source the
    /// route may take, and only one the scan can read and rewind.
    nonisolated static func videoProcessingCompletesInBandRecord(
        isDolbyVisionProfile5: Bool, displayTakesHDR10: Bool, effectiveFormatIsDolbyVision: Bool,
        probeOpened: Bool, hasVideoStream: Bool, isLive: Bool, sourceSeekable: Bool
    ) -> Bool {
        isDolbyVisionProfile5 && displayTakesHDR10 && !effectiveFormatIsDolbyVision
            && probeOpened && hasVideoStream && !isLive && sourceSeekable
    }

    /// The software host's own guard (every build of one, rebuilds included): a Profile 5 source whose host
    /// has no Profile 5 plan would show raw IPT, so the host is refused. `softwarePathCannotRepresent` with
    /// the session's state, which a reload judges the same way (`decodePathRefusal`).
    nonisolated static func softwareHostCannotRepresentDolbyVision(
        codecID: AVCodecID, sourceDVProfile: Int?, rpuProfile: Int?, blCompatID: Int?,
        baseLayerOnly: Bool, baseLayerPresentable: Bool, hostPlanIsProfile5: Bool
    ) -> Bool {
        VideoRoutingPolicy.softwarePathCannotRepresent(
            codecID: codecID,
            dvProfile: DolbyVisionRecordAudit.correctedProfile(record: sourceDVProfile, rpu: rpuProfile) ?? sourceDVProfile,
            dvBlCompatID: blCompatID,
            presentsDolbyVisionBaseLayer: baseLayerOnly && baseLayerPresentable,
            reconstructsDolbyVisionProfile5: hostPlanIsProfile5)
    }

    func videoProcessingRouteDecision(
        options: LoadOptions, videoStream: UnsafeMutablePointer<AVStream>?, dvProfile: Int?,
        displayTakesHDR10: Bool, displayTakesDolbyVision: Bool = false,
        isDolbyVisionProfile5: Bool = false, isDolbyVisionProfile8: Bool = false,
        dolbyVisionIPT: FrameIPTParams? = nil,
        hardwareDecodesHEVC: Bool = true,
        wirelessAirPlayRoute: Bool, demuxedAudioLive: Bool
    ) -> VideoProcessingRouteDecision {
        guard options.videoProcessing != nil else { return .notTaken(.preferenceOff) }

        var width = 0, height = 0
        var isPQ = false
        var isFourTwoZero = false
        var declared: HDR10StaticMetadata?
        var frameRate: Double?
        if let stream = videoStream, let cp = stream.pointee.codecpar {
            width = Int(cp.pointee.width)
            height = Int(cp.pointee.height)
            isPQ = cp.pointee.color_trc == AVCOL_TRC_SMPTE2084
            isFourTwoZero = UpscaleRouteDecision.isEightBit420(
                    pixelFormat: cp.pointee.format, bitsPerRawSample: cp.pointee.bits_per_raw_sample)
                || UpscaleRouteDecision.isTenBit420(
                    pixelFormat: cp.pointee.format, bitsPerRawSample: cp.pointee.bits_per_raw_sample)
            let values = HDR10StaticMetadataSEI.declared(by: cp).values
            declared = HDR10StaticMetadata(masteringDisplayColorVolume: values.masteringDisplay,
                                           contentLightLevel: values.contentLightLevel)
            frameRate = Self.detectFrameRate(stream: stream)
        }

        var osSupportsStage = false
        #if !targetEnvironment(simulator)
        if #available(tvOS 26, iOS 26, macOS 26, visionOS 26, *) { osSupportsStage = true }
        #endif

        sourceVideoProcessingFrameRate = frameRate
        return VideoProcessingRouteDecision.decide(
            options: options.videoProcessing, osSupportsStage: osSupportsStage, isPQ: isPQ,
            isDolbyVision: dvProfile != nil, carriesHDR10Plus: sourceCarriesHDR10PlusMetadata,
            displayTakesHDR10: displayTakesHDR10, declared: declared, width: width, height: height,
            isFourTwoZero: isFourTwoZero, wirelessAirPlayRoute: wirelessAirPlayRoute,
            demuxedAudioLive: demuxedAudioLive,
            isDolbyVisionProfile5: isDolbyVisionProfile5, isDolbyVisionProfile8: isDolbyVisionProfile8,
            dolbyVisionIPT: dolbyVisionIPT,
            hardwareDecodesHEVC: hardwareDecodesHEVC, displayTakesDolbyVision: displayTakesDolbyVision,
            stageFailedEarlier: { VideoProcessingFailureMemory.contains($0, frameRate: frameRate) })
    }

    /// The load's side of the FEL-to-HDR10 route. Reads the probe and the display once per load, like
    /// `videoProcessingRouteDecision`; the option is the same `videoProcessing`, and the two routes are
    /// mutually exclusive (one refuses Dolby Vision, the other requires the dual-layer route).
    func dualLayerHDR10RouteDecision(
        options: LoadOptions, videoStream: UnsafeMutablePointer<AVStream>?,
        dualLayerTaken: Bool, avPlayerOutputRoute: Bool,
        displayTakesDolbyVision: Bool, displayTakesHDR10: Bool,
        geometry: DualLayerRouteDecision.Geometry,
        wirelessAirPlayRoute: Bool, demuxedAudioLive: Bool
    ) -> DualLayerHDR10RouteDecision {
        guard options.videoProcessing != nil else { return .notTaken(.preferenceOff) }

        var isFourTwoZero = false
        if let stream = videoStream, let cp = stream.pointee.codecpar {
            isFourTwoZero = UpscaleRouteDecision.isEightBit420(
                    pixelFormat: cp.pointee.format, bitsPerRawSample: cp.pointee.bits_per_raw_sample)
                || UpscaleRouteDecision.isTenBit420(
                    pixelFormat: cp.pointee.format, bitsPerRawSample: cp.pointee.bits_per_raw_sample)
        }

        var osSupportsStage = false
        #if !targetEnvironment(simulator)
        if #available(tvOS 26, iOS 26, macOS 26, visionOS 26, *) { osSupportsStage = true }
        #endif

        return DualLayerHDR10RouteDecision.decide(
            options: options.videoProcessing, osSupportsStage: osSupportsStage, dualLayerTaken: dualLayerTaken,
            avPlayerOutputRoute: avPlayerOutputRoute, displayTakesDolbyVision: displayTakesDolbyVision,
            displayTakesHDR10: displayTakesHDR10, carriesHDR10Plus: sourceCarriesHDR10PlusMetadata,
            width: geometry.width, height: geometry.height, isFourTwoZero: isFourTwoZero,
            wirelessAirPlayRoute: wirelessAirPlayRoute, demuxedAudioLive: demuxedAudioLive)
    }

    /// Connects the stage `host`'s load built to `activeVideoProcessing`. The host's load can already have
    /// run it (the first frame decodes under pause), so what the stage did before the handler existed is
    /// caught up. A disable is latched for the session (`sourceVideoProcessingDisabled`), so no later host
    /// builds the stage again.
    func wireVideoProcessingStatus(from host: SoftwarePlaybackHost) {
        #if !targetEnvironment(simulator)
        guard #available(tvOS 26, iOS 26, macOS 26, visionOS 26, *),
              let stage = host.frameToneMapper as? FrameToneMapper, let plan = host.videoProcessingPlan else { return }
        // Weak both ways: the host owns the stage, which owns this handler.
        stage.onEvent = { [weak self, weak host] event in
            Task { @MainActor in
                guard let self, let host, self.softwareHost === host else { return }
                switch event {
                case let .processed(status):
                    self.activeVideoProcessing = VideoProcessingStatus.afterProcessedFrame(
                        status, current: self.activeVideoProcessing)
                case let .disabled(reason: reason, cause: cause, stats: _):
                    self.latchVideoProcessingDisabled(reason: reason, anyFrameRate: cause == .hdr10Plus, plan: plan)
                }
            }
        }
        if let delivered = stage.delivered {
            activeVideoProcessing = VideoProcessingStatus.afterProcessedFrame(delivered, current: activeVideoProcessing)
        }
        if let disabled = stage.disabled {
            latchVideoProcessingDisabled(reason: disabled.reason, anyFrameRate: disabled.cause == .hdr10Plus, plan: plan)
        }
        #endif
    }

    private func latchVideoProcessingDisabled(reason: String, anyFrameRate: Bool, plan: VideoProcessingPlan) {
        guard sourceVideoProcessingDisabled == nil else { return }
        let status = VideoProcessingStatus.afterDisable(reason: reason, current: activeVideoProcessing, plan: plan)
        activeVideoProcessing = status
        sourceVideoProcessingDisabled = status
        VideoProcessingFailureMemory.record(plan, frameRate: anyFrameRate ? nil : sourceVideoProcessingFrameRate)
        // A Profile 5 plan asks for its one native reload here, whichever event (a disable, or frames without
        // RPU parameters) got here first; a second one finds the flag set and stops.
        if plan.ipt {
            guard !profile5NativeFallbackRequested else { return }
            profile5NativeFallbackRequested = true
        }
        // The upscaler's rule, for the same reasons: a URL VOD session the processing alone moved.
        guard Self.upscaleDisableReturnsToNative(
            softwareOnlyForUpscale: sourceSoftwareOnlyForVideoProcessing, isCustomSource: isCustomSource,
            isLive: loadedOptions.isLive)
        else {
            // No native return exists and the dropped frames would freeze the picture silently: say so, as
            // the load's own Profile 5 fail-fast does.
            if plan.ipt {
                EngineLog.emit("[VideoProcessing] Dolby Vision Profile 5 conversion stopped and the session "
                               + "cannot return to the native route", category: .engine)
                publishError(.dolbyVisionRequiresHardware,
                             "Dolby Vision Profile 5 requires a hardware playback path on this device")
            }
            return
        }
        guard upscaleNativeReturnOwed != loadGeneration else { return }
        upscaleNativeReturnOwed = loadGeneration
        nativeReturnOwedBy = "[VideoProcessing] processing"
        settleOwedUpscaleNativeReturn()
    }

    /// The one load line that says which way a Dolby Vision Profile 5 source went, so a log answers it
    /// without reading the route decision: `[DV P5] own conversion taken` or `[DV P5] native dvh1 path`
    /// with the reason. Nil for any other source.
    nonisolated static func dolbyVisionProfile5VerdictLine(
        isHEVCProfile5: Bool, conversionAsked: Bool, conversionBuilt: Bool,
        decision: VideoProcessingRouteDecision
    ) -> String? {
        guard isHEVCProfile5 else { return nil }
        if case let .taken(plan) = decision, plan.ipt {
            return String(format: "[DV P5] own conversion taken: IPT reconstruction on the GPU, %@ to %g nit",
                          plan.curve == nil ? "no tone map" : (plan.followsLevel1 ? "per-scene L1 tone map"
                                                                                  : "title tone map"),
                          plan.targetPeakNits)
        }
        let why: String
        if !conversionAsked {
            why = "the host leaves Profile 5 to Apple's decoder"
        } else if !conversionBuilt {
            why = "built without the DualLayerDolbyVision trait"
        } else if case let .notTaken(reason) = decision {
            why = reason.text
        } else {
            why = "the route took no Profile 5 plan"
        }
        return "[DV P5] native dvh1 path (Apple's decoder): \(why)"
    }

    /// The one load line that says which way a Dolby Vision Profile 8.x source went, so a log answers it
    /// without reading the route decision: `[DV P8] own tone map taken` or `[DV P8] native dvh1 path` with
    /// the reason. Nil for any other source.
    nonisolated static func dolbyVisionProfile8VerdictLine(
        isHEVCProfile8: Bool, conversionAsked: Bool, decision: VideoProcessingRouteDecision
    ) -> String? {
        guard isHEVCProfile8 else { return nil }
        if case let .taken(plan) = decision, plan.profile8 {
            return String(format: "[DV P8] own tone map taken: base layer tone mapped %g nit to %g nit, present HDR10",
                          plan.sourcePeakNits, plan.targetPeakNits)
        }
        let why: String
        if !conversionAsked {
            why = "the host leaves Profile 8.x to Apple's decoder"
        } else if case let .notTaken(reason) = decision {
            why = reason.text
        } else {
            why = "the route took no Profile 8.x plan"
        }
        return "[DV P8] native dvh1 path (Apple's decoder): \(why)"
    }

    /// Frames without RPU parameters, since the last seek or flush, at which a Profile 5 conversion hands over.
    nonisolated static let profile5ParamlessFrameLimit = 48

    /// Whether a Dolby Vision Profile 5 conversion hands the session to the native route: the plan is an
    /// IPT one and its processing has switched itself off, or its frames have kept lacking RPU parameters.
    nonisolated static func profile5FallbackNeeded(
        plan: VideoProcessingPlan, disabled: Bool, framesWithoutParams: Int
    ) -> Bool {
        plan.ipt && (disabled || framesWithoutParams >= profile5ParamlessFrameLimit)
    }

    /// The tap reported frames without parameters. Records the plan in the failure memory, so the reload's
    /// route decision is `.stageFailedEarlier`, and owes the same URL VOD return to native a disable owes
    /// (`settleOwedUpscaleNativeReturn`, which calls `reloadAtCurrentPosition()` and so re-runs `load()`;
    /// never a software-host rebuild, which refuses a Profile 5 host without a plan). Once per session.
    func handleProfile5ParamsStarved(framesWithoutParams: Int) {
        guard let plan = sourceVideoProcessingPlan, sourceVideoProcessingDisabled == nil,
              !profile5NativeFallbackRequested,
              Self.profile5FallbackNeeded(plan: plan, disabled: false, framesWithoutParams: framesWithoutParams)
        else { return }
        EngineLog.emit("[VideoProcessing] Dolby Vision Profile 5 frames lack RPU parameters "
                       + "(\(framesWithoutParams) frames): handing over to the native route", category: .engine)
        // The disable publishes the status, records the plan (no frame rate: this is no overrun) and owes
        // the URL VOD return, and sets `sourceVideoProcessingDisabled`, which stops a later disable event.
        latchVideoProcessingDisabled(reason: "RPU parameters missing", anyFrameRate: true, plan: plan)
    }

    /// The FEL-to-HDR10 side of `wireVideoProcessingStatus`: the FEL stage `host`'s load built reports
    /// into `activeVideoProcessing` the same way, but a disable is only published, never latched into
    /// the failure memory and never owed a native return — the decoder's base-layer latch already owns
    /// the session, the plan stays, and a rebuilt host re-arms the stage on a fresh decoder.
    func wireDualLayerHDR10Status(from host: SoftwarePlaybackHost) {
        #if !targetEnvironment(simulator)
        guard #available(tvOS 26, iOS 26, macOS 26, visionOS 26, *),
              let stage = host.frameToneMapper as? FrameToneMapper, host.dualLayerHDR10Plan != nil else { return }
        // Weak both ways: the host owns the stage, which owns this handler.
        stage.onEvent = { [weak self, weak host] event in
            Task { @MainActor in
                guard let self, let host, self.softwareHost === host else { return }
                switch event {
                case let .processed(status):
                    self.activeVideoProcessing = VideoProcessingStatus.afterProcessedFrame(
                        status, current: self.activeVideoProcessing)
                case let .disabled(reason: reason, cause: _, stats: _):
                    self.latchDualLayerHDR10Disabled(reason: reason)
                }
            }
        }
        if let delivered = stage.delivered {
            activeVideoProcessing = VideoProcessingStatus.afterProcessedFrame(delivered, current: activeVideoProcessing)
        }
        if let disabled = stage.disabled {
            latchDualLayerHDR10Disabled(reason: disabled.reason)
        }
        #endif
    }

    private func latchDualLayerHDR10Disabled(reason: String) {
        // No failure memory and no native return, for the reason above. A disable before the first
        // delivery publishes nothing: the FEL peak is per-frame and none was measured yet, so there is
        // no honest status to publish.
        guard let status = VideoProcessingStatus.afterFELDisable(reason: reason, current: activeVideoProcessing)
        else { return }
        activeVideoProcessing = status
    }
}
