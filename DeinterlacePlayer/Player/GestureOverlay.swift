import SwiftUI
import UIKit

/// 映像部分のタップ／スワイプを受ける透明ビュー。
/// ジェスチャーは mpv コマンド発行のみで、映像処理には触れない。
///
/// - シングルタップ: コントロール表示トグル（即時発火でレスポンス優先）
/// - 左右1/3でのダブルタップ: ∓10秒シーク。1回目のタップで起きた
///   コントロール表示切替は、2回目検出時に元へ戻す
/// - 左右スワイプ: シーク（離した時点で確定、途中はHUD表示）
/// - 上下スワイプ: 音量（ライブ反映）
struct GestureOverlay: UIViewRepresentable {
    var isLocked: Bool
    /// ロック中のタップ（ロック解除ボタンを一時表示するため）
    var onLockedTap: () -> Void
    var onSingleTap: () -> Void
    var onDoubleTapSeek: (Double) -> Void
    /// スワイプ中: 目標位置（秒）と表示用文字列。nil でHUD消去
    var onSeekPreview: (Double?) -> Void
    var currentTime: () -> Double
    var duration: () -> Double
    var onSeekCommit: (Double) -> Void
    var onVolumeChange: (Double) -> Void
    var currentVolume: () -> Double

    func makeUIView(context: Context) -> GestureView {
        let view = GestureView()
        view.backgroundColor = .clear
        view.isMultipleTouchEnabled = false
        context.coordinator.attach(to: view)
        return view
    }

    func updateUIView(_ uiView: GestureView, context: Context) {
        context.coordinator.parent = self
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    final class GestureView: UIView {}

    @MainActor
    final class Coordinator: NSObject, UIGestureRecognizerDelegate {
        var parent: GestureOverlay
        private weak var view: UIView?

        private var lastTapTime: Date?
        private var lastTapX: CGFloat = 0
        private var controlsToggledByFirstTap = false

        private var panStartTime: Double = 0
        private var panStartVolume: Double = 100
        private var panAxis: Axis?
        private enum Axis { case horizontal, vertical }

        init(parent: GestureOverlay) {
            self.parent = parent
        }

        func attach(to view: UIView) {
            self.view = view
            let tap = UITapGestureRecognizer(target: self, action: #selector(handleTap(_:)))
            tap.delegate = self
            view.addGestureRecognizer(tap)
            let pan = UIPanGestureRecognizer(target: self, action: #selector(handlePan(_:)))
            pan.delegate = self
            view.addGestureRecognizer(pan)
        }

        @objc private func handleTap(_ recognizer: UITapGestureRecognizer) {
            if parent.isLocked {
                // ロック中は解除ボタンの一時表示だけ行う
                parent.onLockedTap()
                return
            }
            guard let view else { return }
            let location = recognizer.location(in: view)
            let now = Date()
            let width = view.bounds.width
            let isSideZone = location.x < width / 3 || location.x > width * 2 / 3

            if let last = lastTapTime,
               now.timeIntervalSince(last) < 0.35,
               isSideZone,
               abs(location.x - lastTapX) < width / 3 {
                // ダブルタップ確定: シークし、1回目の表示切替を打ち消す
                let delta: Double = location.x < width / 2 ? -10 : 10
                parent.onDoubleTapSeek(delta)
                if controlsToggledByFirstTap {
                    parent.onSingleTap()
                    controlsToggledByFirstTap = false
                }
                lastTapTime = nil
                return
            }

            lastTapTime = now
            lastTapX = location.x
            controlsToggledByFirstTap = true
            parent.onSingleTap()
        }

        @objc private func handlePan(_ recognizer: UIPanGestureRecognizer) {
            guard !parent.isLocked, let view else { return }
            let translation = recognizer.translation(in: view)

            switch recognizer.state {
            case .began:
                panAxis = nil
                panStartTime = parent.currentTime()
                panStartVolume = parent.currentVolume()
            case .changed:
                if panAxis == nil {
                    // 方向が定まるまで待つ（誤判定防止）
                    if abs(translation.x) > 12, abs(translation.x) > abs(translation.y) {
                        panAxis = .horizontal
                    } else if abs(translation.y) > 12 {
                        panAxis = .vertical
                    } else {
                        return
                    }
                }
                switch panAxis {
                case .horizontal:
                    // 画面幅いっぱいのスワイプで約120秒移動
                    let secondsPerPoint = 120.0 / max(view.bounds.width, 1)
                    let target = clampedTarget(panStartTime + Double(translation.x) * secondsPerPoint)
                    parent.onSeekPreview(target)
                case .vertical:
                    // 上スワイプで音量アップ。画面高さ半分で0→100
                    let delta = -Double(translation.y) / max(view.bounds.height, 1) * 200
                    parent.onVolumeChange(min(max(panStartVolume + delta, 0), 100))
                case nil:
                    break
                }
            case .ended, .cancelled, .failed:
                if panAxis == .horizontal, recognizer.state == .ended {
                    let secondsPerPoint = 120.0 / max(view.bounds.width, 1)
                    let target = clampedTarget(panStartTime + Double(translation.x) * secondsPerPoint)
                    parent.onSeekCommit(target)
                }
                parent.onSeekPreview(nil)
                panAxis = nil
            default:
                break
            }
        }

        private func clampedTarget(_ target: Double) -> Double {
            let dur = parent.duration()
            if dur > 0 {
                return min(max(target, 0), dur)
            }
            return max(target, 0)
        }
    }
}
