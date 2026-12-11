import Foundation
import AetherLibavformat
import AetherLibavcodec
import AetherLibavutil

/// The load's side of the deband stage. The decision reads the probe once per load; the stage's own
/// events decide what happens when it fails.
extension AetherEngine {

    /// `outputFrameRate` overrides the stream's rate where the frames come out at another one (inverse
    /// telecine), as for the upscale decision. `audioBitsPerSecond` are the audio streams' declared rates,
    /// which the container-rate fallback subtracts.
    func debandRouteDecision(
        options: LoadOptions, probe: Demuxer?, videoStream: UnsafeMutablePointer<AVStream>?,
        audioBitsPerSecond: [Int64], dvProfile: Int?, wirelessAirPlayRoute: Bool, demuxedAudioLive: Bool,
        outputFrameRate: Double? = nil
    ) -> DebandRouteDecision {
        // Spares the off case everything below. `debandsHDR` alone keeps the HDR10 case going.
        guard options.debanding != .off || options.debandsHDR else { return .notTaken(.preferenceOff) }

        var width = 0, height = 0
        var frameRate: Double?
        var codec = DebandCodec.other
        var isSDR = true
        var isEightBit420 = true
        var isHDR10 = false
        var streamBitRate: Int64 = 0
        if let stream = videoStream, let cp = stream.pointee.codecpar {
            width = Int(cp.pointee.width)
            height = Int(cp.pointee.height)
            frameRate = outputFrameRate ?? Self.detectFrameRate(stream: stream)
            codec = DebandCodec(codecID: cp.pointee.codec_id)
            isSDR = UpscaleRouteDecision.isSDR(colorTransfer: cp.pointee.color_trc)
            isEightBit420 = UpscaleRouteDecision.isEightBit420(
                pixelFormat: cp.pointee.format, bitsPerRawSample: cp.pointee.bits_per_raw_sample)
            // HDR10: PQ, 10-bit 4:2:0, not Dolby Vision. HLG and every Dolby Vision profile stay out.
            isHDR10 = dvProfile == nil && cp.pointee.color_trc == AVCOL_TRC_SMPTE2084
                && UpscaleRouteDecision.isTenBit420(
                    pixelFormat: cp.pointee.format, bitsPerRawSample: cp.pointee.bits_per_raw_sample)
            streamBitRate = probe?.declaredBitrate(stream: stream) ?? 0
        }
        let bitsPerSecond = DebandBitrate.resolve(
            videoStreamBitsPerSecond: streamBitRate, containerBitsPerSecond: probe?.bitRate ?? 0,
            audioStreamBitsPerSecond: audioBitsPerSecond, hostHintKbps: options.sourceVideoBitrateKbps)

        var osSupportsStage = false
        if #available(tvOS 26, iOS 26, macOS 26, visionOS 26, *) {
            // The stage is not built for the simulator, which therefore counts as a device without it.
            #if !targetEnvironment(simulator)
            osSupportsStage = true
            #endif
        }
        return DebandRouteDecision.decide(
            mode: options.debanding, osSupportsStage: osSupportsStage, width: width, height: height, codec: codec,
            isSDR: isSDR, isDolbyVision: dvProfile != nil, isEightBit420: isEightBit420,
            videoBitsPerSecond: bitsPerSecond, frameRate: frameRate,
            wirelessAirPlayRoute: wirelessAirPlayRoute, demuxedAudioLive: demuxedAudioLive,
            stageFailedEarlier: sourceDebandDisabled
                || DebandFailureMemory.contains(width: width, height: height, frameRate: frameRate),
            measuresUnknownBitrate: true, debandsHDR: options.debandsHDR, isHDR10: isHDR10)
    }

    /// What an in-session rebuild hands the next software host: the plan the load decided, unless the
    /// option it came from (`debanding` for an SDR plan, `debandsHDR` for an HDR10 plan) was turned off
    /// since or the stage switched itself off.
    var debandPlanForRebuild: DebandPlan? {
        DebandPlan.forRebuild(sourceDebandPlan, options: loadedOptions, stageDisabled: sourceDebandDisabled)
    }

    /// Connects the stage `host`'s load built to the session. A failure latches the stage off for the
    /// session (`sourceDebandDisabled`) and for the process (`DebandFailureMemory`); playback goes on, on
    /// the software path it is already on, with the frames as decoded. What the stage did before the
    /// handler existed (the first frame decodes under pause) is caught up.
    func wireDebandStatus(from host: SoftwarePlaybackHost) {
        #if !targetEnvironment(simulator)
        guard #available(tvOS 26, iOS 26, macOS 26, visionOS 26, *),
              let stage = host.frameDebander as? FrameDebander else { return }
        // Weak both ways: the host owns the stage, which owns this handler (the plan is a copy).
        let plan = stage.plan
        stage.onEvent = { [weak self, weak host] event in
            Task { @MainActor in
                guard let self, let host, self.softwareHost === host else { return }
                switch event {
                case .disabled: self.latchDebandDisabled(plan: plan)
                }
            }
        }
        if stage.disabledReason != nil { latchDebandDisabled(plan: plan) }
        #endif
    }

    /// The software host measured the video bitrate of a session that had none (`DebandPlan.pendingMeasurement`):
    /// decide again on it. A source that needs debanding gets the stage turned on without a reload; one
    /// that does not drops the plan, so a rebuild of the session builds no stage.
    func handleMeasuredDebandBitrate(_ measurement: VideoBitrateEstimator.Measurement, from host: SoftwarePlaybackHost) {
        guard softwareHost === host, let pending = sourceDebandPlan, pending.pendingMeasurement else { return }
        EngineLog.emit(String(format: "[Deband] measured video bitrate %d kbps over %.1f s",
                              Int(measurement.kbps.rounded()), measurement.seconds), category: .engine)
        let decision = DebandRouteDecision.decideMeasured(
            pending, measuredBitsPerSecond: Int64((measurement.kbps * 1000).rounded()),
            frameRate: sourceDebandFrameRate ?? measurement.framesPerSecond)
        if let line = decision.logLine { EngineLog.emit(line, category: .engine) }
        if let plan = decision.plan {
            sourceDebandPlan = plan
            host.openPendingDebandStage()
        } else {
            sourceDebandPlan = nil
            host.dropPendingDebandStage()
        }
    }

    private func latchDebandDisabled(plan: DebandPlan) {
        sourceDebandDisabled = true
        DebandFailureMemory.record(width: plan.width, height: plan.height, frameRate: sourceDebandFrameRate)
    }
}
