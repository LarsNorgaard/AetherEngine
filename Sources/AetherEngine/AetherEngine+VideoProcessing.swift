import Foundation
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

    func videoProcessingRouteDecision(
        options: LoadOptions, videoStream: UnsafeMutablePointer<AVStream>?, dvProfile: Int?,
        displayTakesHDR10: Bool, wirelessAirPlayRoute: Bool, demuxedAudioLive: Bool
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
        // The upscaler's rule, for the same reasons: a URL VOD session the processing alone moved.
        guard Self.upscaleDisableReturnsToNative(
            softwareOnlyForUpscale: sourceSoftwareOnlyForVideoProcessing, isCustomSource: isCustomSource,
            isLive: loadedOptions.isLive)
        else { return }
        guard upscaleNativeReturnOwed != loadGeneration else { return }
        upscaleNativeReturnOwed = loadGeneration
        nativeReturnOwedBy = "[VideoProcessing] processing"
        settleOwedUpscaleNativeReturn()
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
