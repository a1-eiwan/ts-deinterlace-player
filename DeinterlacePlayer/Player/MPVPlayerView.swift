import SwiftUI

/// 再生状態を SwiftUI 側へ橋渡しする ObservableObject。
@MainActor
final class PlayerState: ObservableObject, MPVPlayerDelegate {
    @Published var isPaused = true
    @Published var isBuffering = false
    @Published var timePos: Double = 0
    @Published var duration: Double = 0
    @Published var volume: Double = 100
    @Published var speed: Double = 1.0
    /// 終端到達（keep-open のまま止まった状態）。連続再生の遷移判定用。
    @Published var eofReached = false
    // デバッグ表示用
    @Published var estimatedVfFps: Double = 0
    @Published var frameDropCount: Int64 = 0
    @Published var decoderFrameDropCount: Int64 = 0

    weak var controller: MPVViewController?

    func play(url: URL, startAt: Double? = nil) {
        controller?.loadFile(url, startAt: startAt)
        controller?.play()
    }

    func togglePause() { controller?.togglePause() }
    func seek(to seconds: Double) { controller?.seek(to: seconds) }
    func seekRelative(_ delta: Double) { controller?.seekRelative(delta) }
    func setVF(_ vf: String) { controller?.setVF(vf) }
    func setSpeed(_ speed: Double) { controller?.setSpeed(speed) }
    func setVolume(_ volume: Double) { controller?.setVolume(volume) }

    func setAspect(_ mode: AspectMode) {
        switch mode {
        case .fit:
            controller?.setAspect(panscan: 0, override: "-1")
        case .fill:
            controller?.setAspect(panscan: 1, override: "-1")
        case .ratio16x9:
            controller?.setAspect(panscan: 0, override: "16:9")
        case .ratio4x3:
            controller?.setAspect(panscan: 0, override: "4:3")
        }
    }

    func propertyChange(name: String, data: Any?) {
        switch name {
        case "pause":
            isPaused = (data as? Bool) ?? isPaused
        case "paused-for-cache":
            isBuffering = (data as? Bool) ?? isBuffering
        case "time-pos":
            timePos = (data as? Double) ?? timePos
        case "duration":
            duration = (data as? Double) ?? duration
        case "volume":
            volume = (data as? Double) ?? volume
        case "speed":
            speed = (data as? Double) ?? speed
        case "eof-reached":
            eofReached = (data as? Bool) ?? eofReached
        case "estimated-vf-fps":
            estimatedVfFps = (data as? Double) ?? estimatedVfFps
        case "frame-drop-count":
            frameDropCount = (data as? Int64) ?? frameDropCount
        case "decoder-frame-drop-count":
            decoderFrameDropCount = (data as? Int64) ?? decoderFrameDropCount
        default:
            break
        }
    }
}

struct MPVPlayerView: UIViewControllerRepresentable {
    @ObservedObject var state: PlayerState
    var initialURL: URL?
    var initialVF: String?

    func makeUIViewController(context: Context) -> MPVViewController {
        let vc = MPVViewController()
        vc.playDelegate = state
        vc.playUrl = initialURL
        vc.initialVF = initialVF
        state.controller = vc
        return vc
    }

    func updateUIViewController(_ uiViewController: MPVViewController, context: Context) {}
}
