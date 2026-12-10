#if !targetEnvironment(simulator)
import Foundation
import Testing
@testable import AetherEngine

/// Fork guard (rivulet dv-tonemap): after the engine tone maps a title to the display's peak, the HDR10
/// metadata it hands the display must say the picture now fits that peak. A mastering peak or MaxCLL above
/// the target makes a TV such as a Samsung S95C tone map the already mapped picture a second time, which
/// flattens and dims the highlights. Covers the sources the fork actually plays: HDR10 titles mastered at
/// 1100 and 4000 nit, and Dolby Vision Profile 5, whose stand-in metadata has MaxCLL at the RPU peak and no
/// MaxFALL (`VideoProcessingRouteDecision`).
@Suite("A tone mapped picture leaves the display nothing to map")
struct ToneMappedPictureLeavesTheDisplayNothingToMapTests {

    /// The fork's default target (Settings > HDR Tone Mapping: 1000 nit) and the other values offered.
    private static let targets: [Double] = [600, 800, 1000, 1500]

    private static let sources: [(name: String, metadata: HDR10StaticMetadata)] = [
        ("HDR10, 1100 nit master (The Martian)",
         HDR10StaticMetadata(maxCLL: 1100, maxFALL: 300, masteringPeakNits: 1100, masteringMinNits: 0.0050)),
        ("HDR10, 4000 nit master, MaxCLL 1200",
         HDR10StaticMetadata(maxCLL: 1200, maxFALL: 400, masteringPeakNits: 4000, masteringMinNits: 0.0050)),
        ("HDR10, 4000 nit master, MaxCLL unknown",
         HDR10StaticMetadata(maxCLL: 0, maxFALL: 0, masteringPeakNits: 4000, masteringMinNits: 0.0050)),
        ("HDR10, 10000 nit master, MaxCLL above the master",
         HDR10StaticMetadata(maxCLL: 10_000, maxFALL: 2000, masteringPeakNits: 10_000, masteringMinNits: 0.0001)),
        ("Dolby Vision Profile 5 stand-in, 4000 nit RPU peak",
         HDR10StaticMetadata(maxCLL: 4000, maxFALL: 0, masteringPeakNits: 4000, masteringMinNits: 0.0001)),
    ]

    /// The curve each source gets, built the way the routes build it: from the chosen source peak.
    private static func curve(for source: HDR10StaticMetadata, target: Double) -> BT2390ToneCurve? {
        guard let peak = ToneMapSourcePeak.choose(masteringPeakNits: source.masteringPeakNits, maxCLL: source.maxCLL),
              peak.nits > target else { return nil }
        return BT2390ToneCurve(sourcePeakNits: peak.nits, targetPeakNits: target)
    }

    @Test func theDeclaredPeakIsTheTargetAndNoLightLevelIsAboveIt() throws {
        var checked = 0
        for target in Self.targets {
            for source in Self.sources {
                guard let curve = Self.curve(for: source.metadata, target: target) else { continue }
                let out = curve.outputMetadata(from: source.metadata)
                let label = "\(source.name) to \(Int(target)) nit"
                #expect(out.masteringPeakNits == target, "mastering peak, \(label)")
                #expect(Double(out.maxCLL) <= target, "MaxCLL \(out.maxCLL), \(label)")
                #expect(Double(out.maxFALL) <= target, "MaxFALL \(out.maxFALL), \(label)")
                #expect(out.maxCLL == 0 || out.maxFALL <= out.maxCLL, "MaxFALL above MaxCLL, \(label)")
                #expect(out.masteringMinNits == source.metadata.masteringMinNits, "black level, \(label)")
                checked += 1
            }
        }
        #expect(checked >= 15, "the guard must exercise the real cases, not skip them")
    }

    /// The declaration is only true if the picture keeps to it: no light level the source can carry comes out
    /// above the target, up to PQ's 10000 nit.
    @Test func noPixelComesOutAboveTheDeclaredPeak() throws {
        for target in Self.targets {
            for source in Self.sources {
                guard let curve = Self.curve(for: source.metadata, target: target) else { continue }
                var nits = 0.01
                while nits <= 10_000 {
                    let mapped = curve.map(nits: nits)
                    #expect(mapped <= target * 1.0005, "\(nits) nit gives \(mapped), \(source.name) to \(Int(target)) nit")
                    nits *= 1.25
                }
                #expect(curve.map(nits: 10_000) <= target * 1.0005)
            }
        }
    }

    /// The stage the frame chain runs declares exactly that metadata, so it is what the output buffers carry
    /// (`FrameChainOutputAttachments.carry`).
    @Test
    @available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)
    func theToneMapStageDeclaresTheMappedMetadata() throws {
        for source in Self.sources {
            let curve = try #require(Self.curve(for: source.metadata, target: 1000), "\(source.name) must be mapped at 1000 nit")
            let stage = ToneMapStage(curve: curve, source: source.metadata)
            guard case .hdr10(let declared) = stage.outputColorVolume else {
                Issue.record("\(source.name): the tone map stage declares no HDR10 metadata, so the display keeps the source's")
                continue
            }
            #expect(declared.masteringPeakNits == 1000, "\(source.name)")
            #expect(declared.maxCLL <= 1000, "\(source.name)")
            #expect(declared == curve.outputMetadata(from: source.metadata), "\(source.name)")
        }
    }
}
#endif
