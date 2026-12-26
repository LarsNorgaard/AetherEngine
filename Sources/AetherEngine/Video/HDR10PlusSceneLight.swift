/// Steadies the two HDR10+ values that describe a scene rather than a frame.
///
/// ST 2094-40 lets a display shape its curve from `DistributionY99` and `DistributionY100nit`. Measured frame
/// by frame they move with every small highlight, and the picture can pump. Within one scene Y99 is therefore
/// the highest value so far, and Y100nit the mean so far. Every other value stays the frame's own.
///
/// Scenes start where the Dolby Vision RPU raises `scene_refresh_flag`. A frame before the first known start
/// keeps its own values, so a stream that never raises the flag is untouched. Frames arrive in decode order,
/// so a frame joins the last scene that starts at or before its own time, not the one seen last.
struct HDR10PlusSceneLight {
    private struct Scene {
        let start: Double
        var highest99 = 0.0
        var sumAtOrBelow100Nits = 0.0
        var frames = 0
    }

    /// Reordering reaches back over one cut, or two in a fast montage.
    private static let maxScenes = 3
    /// A larger step between two frames is a seek. Decode order alone moves a few frames.
    private static let maxStepSeconds = 1.0

    /// In order of their start.
    private var scenes: [Scene] = []
    private var lastSeconds: Double?

    /// Forgets every scene. Also for a frame that went out undescribed: it may have been the first of a new one.
    mutating func reset() {
        scenes.removeAll()
        lastSeconds = nil
    }

    /// The frame's statistics with its scene's two values. `seconds` is its presentation time.
    mutating func steadied(_ statistics: HDR10PlusFrameStatistics, at seconds: Double,
                           startsScene: Bool) -> HDR10PlusFrameStatistics {
        guard seconds.isFinite else { return statistics }
        if let lastSeconds, abs(seconds - lastSeconds) > Self.maxStepSeconds { reset() }
        lastSeconds = seconds
        if startsScene {
            scenes.removeAll { $0.start == seconds }
            let place = scenes.firstIndex { $0.start > seconds } ?? scenes.endIndex
            scenes.insert(Scene(start: seconds), at: place)
            if scenes.count > Self.maxScenes { scenes.removeFirst() }
        }
        guard let index = scenes.lastIndex(where: { $0.start <= seconds }) else { return statistics }
        scenes[index].highest99 = max(scenes[index].highest99, statistics.luminance99)
        scenes[index].sumAtOrBelow100Nits += statistics.percentAtOrBelow100Nits
        scenes[index].frames += 1
        var steadied = statistics
        steadied.luminance99 = scenes[index].highest99
        steadied.percentAtOrBelow100Nits = scenes[index].sumAtOrBelow100Nits / Double(scenes[index].frames)
        return steadied
    }
}
