import SwiftUI

/// 再生状態を SwiftUI 側へ橋渡しする ObservableObject。
@MainActor
final class PlayerState: ObservableObject, MPVPlayerDelegate {
    @Published var isPaused = true
    @Published var isBuffering = false
    @Published var timePos: Double = 0
    @Published var duration: Double = 0
    // デバッグ表示用
    @Published var estimatedVfFps: Double = 0
    @Published var frameDropCount: Int64 = 0
    @Published var decoderFrameDropCount: Int64 = 0

    weak var controller: MPVViewController?

    func play(url: URL) {
        controller?.loadFile(url)
        controller?.play()
    }

    func togglePause() { controller?.togglePause() }
    func seek(to seconds: Double) { controller?.seek(to: seconds) }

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

    func makeUIViewController(context: Context) -> MPVViewController {
        let vc = MPVViewController()
        vc.playDelegate = state
        vc.playUrl = initialURL
        state.controller = vc
        return vc
    }

    func updateUIViewController(_ uiViewController: MPVViewController, context: Context) {}
}
