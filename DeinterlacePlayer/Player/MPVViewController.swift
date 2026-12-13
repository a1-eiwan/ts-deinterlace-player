import Foundation
import UIKit
import Libmpv

// MPVKit Demo (Demo/Demo-iOS/Demo-iOS/Player/Metal/MPVMetalViewController.swift) を
// 元に、録画TSのインターレース解除再生用に改変したもの。
// MPVKit 自体は libmpv/FFmpeg のバイナリ配布のみで Swift ラッパーは無いため、
// libmpv C API を直接使う。
//
// 注意: Metal API Validation が有効だと HDR 再生等でクラッシュする場合がある
// (Demo のコメントより)。Xcode でデバッグ実行する場合は
// Edit Scheme -> Run -> Diagnostics -> Metal API Validation を Off にすること。

@MainActor
protocol MPVPlayerDelegate: AnyObject {
    func propertyChange(name: String, data: Any?)
}

final class MPVViewController: UIViewController {
    var metalLayer = MetalLayer()
    private var mpv: OpaquePointer?
    weak var playDelegate: MPVPlayerDelegate?
    private let queue = DispatchQueue(label: "mpv.events", qos: .userInitiated)

    var playUrl: URL?
    /// 起動直後に適用する vf（設定のデフォルト解除方式）。nil なら bwdif 60fps。
    var initialVF: String?

    // 縦・横両対応（端末回転に追従）
    override var supportedInterfaceOrientations: UIInterfaceOrientationMask {
        [.portrait, .landscapeLeft, .landscapeRight]
    }

    override var shouldAutorotate: Bool { true }

    // 観測するプロパティ
    private let observedProperties: [(String, mpv_format)] = [
        ("time-pos", MPV_FORMAT_DOUBLE),
        ("duration", MPV_FORMAT_DOUBLE),
        ("pause", MPV_FORMAT_FLAG),
        ("paused-for-cache", MPV_FORMAT_FLAG),
        ("estimated-vf-fps", MPV_FORMAT_DOUBLE),
        ("frame-drop-count", MPV_FORMAT_INT64),
        ("decoder-frame-drop-count", MPV_FORMAT_INT64),
        ("volume", MPV_FORMAT_DOUBLE),
        ("speed", MPV_FORMAT_DOUBLE),
        // 終端到達（連続再生の次ファイル遷移判定用。観測のみで再生設定は不変）
        ("eof-reached", MPV_FORMAT_FLAG),
    ]

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black
        metalLayer.framebufferOnly = true
        metalLayer.backgroundColor = UIColor.black.cgColor
        view.layer.addSublayer(metalLayer)
        updateMetalLayerSize()

        setupMpv()
        if let url = playUrl {
            loadFile(url)
        }
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        updateMetalLayerSize()
    }

    /// Metalレイヤーを現在のビューサイズへ追随させる。
    /// frame だけ更新して drawableSize（ピクセルサイズ）が回転前のまま残ると、
    /// 縦向きで再生開始→横向きで映像が引き伸ばされて崩れる。
    /// bounds が確定するたびに contentsScale と drawableSize も合わせて更新する。
    private func updateMetalLayerSize() {
        let bounds = view.bounds
        guard bounds.width > 0, bounds.height > 0 else { return }
        metalLayer.frame = bounds
        let scale = view.window?.screen.nativeScale ?? UIScreen.main.nativeScale
        metalLayer.contentsScale = scale
        let drawableSize = CGSize(
            width: (bounds.width * scale).rounded(),
            height: (bounds.height * scale).rounded()
        )
        // 1px以下の差では触らない（レイアウトのたびの再生成を避ける）
        if abs(metalLayer.drawableSize.width - drawableSize.width) > 1
            || abs(metalLayer.drawableSize.height - drawableSize.height) > 1 {
            metalLayer.drawableSize = drawableSize
        }
    }

    deinit {
        if let mpv {
            mpv_set_wakeup_callback(mpv, nil, nil)
            mpv_terminate_destroy(mpv)
        }
    }

    // MARK: - Setup

    private func setupMpv() {
        mpv = mpv_create()
        guard let mpv else {
            print("failed creating mpv context")
            return
        }

#if DEBUG
        checkError(mpv_request_log_messages(mpv, "info"))
#else
        checkError(mpv_request_log_messages(mpv, "no"))
#endif

        // 描画: Demo と同じ MoltenVK 経由 gpu-next
        checkError(mpv_set_option(mpv, "wid", MPV_FORMAT_INT64, &metalLayer))
        checkError(mpv_set_option_string(mpv, "vo", "gpu-next"))
        checkError(mpv_set_option_string(mpv, "gpu-api", "vulkan"))
        checkError(mpv_set_option_string(mpv, "gpu-context", "moltenvk"))
        checkError(mpv_set_option_string(mpv, "video-rotate", "no"))

        // --- 本アプリの核: ソフトウェアデコード + bwdif 解除 ---
        // Apple チップの HW デコーダは MBAFF インターレース H.264 非対応のため hwdec=no 固定。
        checkError(mpv_set_option_string(mpv, "hwdec", "no"))
        checkError(mpv_set_option_string(mpv, "vd-lavc-threads", "0")) // 0 = 自動
        // フィールドごとに1フレーム出力して 59.94fps 化。parity は auto（放送TSはTFF）。
        // 設定でデフォルト方式が変えられていればそちらを使う。
        checkError(mpv_set_option_string(mpv, "vf", initialVF ?? "bwdif=mode=send_field"))

        // 先読みバッファ（数秒分）。ローカルファイルでもシーク直後の安定化に効く。
        checkError(mpv_set_option_string(mpv, "cache", "yes"))
        checkError(mpv_set_option_string(mpv, "cache-secs", "10"))
        checkError(mpv_set_option_string(mpv, "demuxer-readahead-secs", "10"))
        checkError(mpv_set_option_string(mpv, "demuxer-max-bytes", "512MiB"))
        checkError(mpv_set_option_string(mpv, "demuxer-max-back-bytes", "128MiB"))

        // 字幕なし（ARIB字幕は将来課題）
        checkError(mpv_set_option_string(mpv, "sid", "no"))

        // 終端で止める（プレイリスト遷移しない）
        checkError(mpv_set_option_string(mpv, "keep-open", "yes"))

        checkError(mpv_initialize(mpv))

        for (name, format) in observedProperties {
            mpv_observe_property(mpv, 0, name, format)
        }

        mpv_set_wakeup_callback(mpv, { ctx in
            guard let ctx else { return }
            let client = unsafeBitCast(ctx, to: MPVViewController.self)
            client.readEvents()
        }, UnsafeMutableRawPointer(Unmanaged.passUnretained(self).toOpaque()))

        NotificationCenter.default.addObserver(
            self, selector: #selector(enterBackground),
            name: UIApplication.didEnterBackgroundNotification, object: nil)
        NotificationCenter.default.addObserver(
            self, selector: #selector(enterForeground),
            name: UIApplication.willEnterForegroundNotification, object: nil)
    }

    @objc private func enterBackground() {
        // Demo 由来: 復帰時の黒画面対策
        pause()
        if let mpv { checkError(mpv_set_option_string(mpv, "vid", "no")) }
    }

    @objc private func enterForeground() {
        if let mpv { checkError(mpv_set_option_string(mpv, "vid", "auto")) }
        // 自動再開はしない（ユーザーが再生ボタンを押す）
    }

    // MARK: - Playback control

    func loadFile(_ url: URL, startAt: Double? = nil) {
        // レジューム開始位置。loadfile のたびに明示設定し、
        // 前回の start が残らないようにする。
        if let mpv {
            if let startAt, startAt > 0 {
                checkError(mpv_set_option_string(mpv, "start", String(startAt)))
            } else {
                checkError(mpv_set_option_string(mpv, "start", "none"))
            }
        }
        // ローカルファイルは path、URL（smb:// 等）は absoluteString を渡す
        let arg = url.isFileURL ? url.path : url.absoluteString
        command("loadfile", args: [arg, "replace"])
    }

    func play() { setFlag("pause", false) }
    func pause() { setFlag("pause", true) }

    func togglePause() {
        getFlag("pause") ? play() : pause()
    }

    func seek(to seconds: Double) {
        command("seek", args: [String(seconds), "absolute"])
    }

    func seekRelative(_ delta: Double) {
        command("seek", args: [String(delta), "relative"])
    }

    /// 解除方式の即時差し替え（再生中でも vf チェーンだけ入れ替わる）。
    /// 空文字列で解除なし。
    func setVF(_ vf: String) {
        guard let mpv else { return }
        checkError(mpv_set_property_string(mpv, "vf", vf))
    }

    func setSpeed(_ speed: Double) {
        setDouble("speed", speed)
    }

    func setVolume(_ volume: Double) {
        setDouble("volume", min(max(volume, 0), 100))
    }

    /// アスペクト比モード適用（panscan / video-aspect-override のみ操作）
    func setAspect(panscan: Double, override: String) {
        setDouble("panscan", panscan)
        guard let mpv else { return }
        checkError(mpv_set_property_string(mpv, "video-aspect-override", override))
    }

    // MARK: - Property access

    private func getFlag(_ name: String) -> Bool {
        guard let mpv else { return false }
        var data = Int64()
        mpv_get_property(mpv, name, MPV_FORMAT_FLAG, &data)
        return data > 0
    }

    private func setFlag(_ name: String, _ flag: Bool) {
        guard let mpv else { return }
        var data: Int64 = flag ? 1 : 0
        mpv_set_property(mpv, name, MPV_FORMAT_FLAG, &data)
    }

    private func setDouble(_ name: String, _ value: Double) {
        guard let mpv else { return }
        var data = value
        mpv_set_property(mpv, name, MPV_FORMAT_DOUBLE, &data)
    }

    // MARK: - Command

    func command(_ command: String, args: [String?] = []) {
        guard let mpv else { return }
        var cargs = ([command] + args + [nil]).map { $0.flatMap { UnsafePointer<CChar>(strdup($0)) } }
        defer {
            for ptr in cargs where ptr != nil {
                free(UnsafeMutablePointer(mutating: ptr!))
            }
        }
        checkError(mpv_command(mpv, &cargs))
    }

    // MARK: - Events

    private func readEvents() {
        queue.async { [weak self] in
            guard let self, let mpv = self.mpv else { return }
            while true {
                guard let event = mpv_wait_event(mpv, 0) else { break }
                if event.pointee.event_id == MPV_EVENT_NONE { break }

                switch event.pointee.event_id {
                case MPV_EVENT_PROPERTY_CHANGE:
                    guard let dataPtr = event.pointee.data else { continue }
                    let property = UnsafePointer<mpv_event_property>(OpaquePointer(dataPtr)).pointee
                    let name = String(cString: property.name)
                    var value: Any?
                    if let raw = property.data {
                        switch property.format {
                        case MPV_FORMAT_DOUBLE:
                            value = UnsafePointer<Double>(OpaquePointer(raw)).pointee
                        case MPV_FORMAT_FLAG:
                            value = UnsafePointer<Int64>(OpaquePointer(raw)).pointee > 0
                        case MPV_FORMAT_INT64:
                            value = UnsafePointer<Int64>(OpaquePointer(raw)).pointee
                        default:
                            break
                        }
                    }
                    let captured = value
                    DispatchQueue.main.async { [weak self] in
                        self?.playDelegate?.propertyChange(name: name, data: captured)
                    }

                case MPV_EVENT_LOG_MESSAGE:
                    guard let dataPtr = event.pointee.data else { continue }
                    let msg = UnsafePointer<mpv_event_log_message>(OpaquePointer(dataPtr)).pointee
                    if let prefix = msg.prefix, let level = msg.level, let text = msg.text {
                        print("[\(String(cString: prefix))] \(String(cString: level)): \(String(cString: text))",
                              terminator: "")
                    }

                case MPV_EVENT_SHUTDOWN:
                    print("mpv event: shutdown")
                    return

                default:
                    break
                }
            }
        }
    }

    private func checkError(_ status: CInt) {
        if status < 0 {
            print("MPV API error: \(String(cString: mpv_error_string(status)))")
        }
    }
}
