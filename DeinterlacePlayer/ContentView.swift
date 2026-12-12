import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var player = PlayerState()
    @State private var showingPicker = false
    @State private var currentFileName: String?
    /// セキュリティスコープ付きリソースへのアクセスを再生中保持する
    @State private var scopedURL: URL?
    /// シークバー操作中の一時値（nil = 操作していない）
    @State private var scrubValue: Double?
    /// コントロールオーバーレイの表示状態（映像部分タップでトグル）
    @State private var controlsVisible = true
    @Environment(\.verticalSizeClass) private var verticalSizeClass

    private static let bookmarkKey = "lastFileBookmark"

    /// iPhone 横向き（縦方向が compact）では映像を全画面にし、
    /// コントロールを下部にオーバーレイする。
    private var isLandscapePhone: Bool { verticalSizeClass == .compact }

    var body: some View {
        // 縦・横でビュー構造を変えると SwiftUI が MPVViewController を
        // 作り直し、回転のたびに再生がリセットされる恐れがある。
        // 構造は一本化し、コントロールは常時下部オーバーレイにする
        // （縦向きでは映像のレターボックス黒帯の上に乗る）。
        ZStack {
            videoView
                .ignoresSafeArea()
                // 映像部分（コントロール以外の領域）タップでUI表示をトグル。
                // コントロールは上のレイヤーでヒットテストを吸収するため、
                // ボタンやシークバー操作では発火しない。
                .contentShape(Rectangle())
                .onTapGesture {
                    withAnimation(.easeInOut(duration: 0.25)) {
                        controlsVisible.toggle()
                    }
                }
            VStack(spacing: 0) {
                Spacer()
                controls
                    .padding(.horizontal)
                    .padding(.vertical, isLandscapePhone ? 8 : 16)
                    .background(Color.black.opacity(0.55))
            }
            // 非表示時もビュー構造は維持し（MPVViewController再生成回避）、
            // 透明化＋ヒットテスト無効化で全画面タップを受け付ける。
            .opacity(controlsVisible ? 1 : 0)
            .allowsHitTesting(controlsVisible)
        }
        .statusBarHidden(!controlsVisible)
        .preferredColorScheme(.dark)
        .fileImporter(
            isPresented: $showingPicker,
            allowedContentTypes: Self.allowedTypes,
            allowsMultipleSelection: false
        ) { result in
            switch result {
            case .success(let urls):
                if let url = urls.first {
                    open(url: url, saveBookmark: true)
                }
            case .failure(let error):
                print("fileImporter error: \(error)")
            }
        }
    }

    // .ts / .m2ts は public.mpeg-2-transport-stream。
    // 拡張子由来の型も併記して、UTI 判定で弾かれるケースを減らす。
    private static var allowedTypes: [UTType] {
        var types: [UTType] = [.mpeg2TransportStream, .movie]
        for ext in ["ts", "m2ts", "mts"] {
            if let t = UTType(filenameExtension: ext) {
                types.append(t)
            }
        }
        return types
    }

    private var videoView: some View {
        ZStack {
            MPVPlayerView(state: player, initialURL: nil)
            if player.isBuffering {
                ProgressView()
                    .controlSize(.large)
            }
            if currentFileName == nil {
                Text("TSファイルを選択してください")
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color.black)
        .overlay(alignment: .topLeading) {
            debugOverlay
                .opacity(controlsVisible ? 1 : 0)
                .allowsHitTesting(false)
        }
    }

    private var controls: some View {
        VStack(spacing: 8) {
            HStack {
                Text(formatTime(scrubValue ?? player.timePos))
                    .monospacedDigit()
                Slider(
                    value: Binding(
                        get: { scrubValue ?? player.timePos },
                        set: { scrubValue = $0 }
                    ),
                    in: 0...max(player.duration, 1),
                    onEditingChanged: { editing in
                        if !editing, let value = scrubValue {
                            player.seek(to: value)
                            scrubValue = nil
                        }
                    }
                )
                Text(formatTime(player.duration))
                    .monospacedDigit()
            }

            HStack(spacing: 24) {
                Button {
                    showingPicker = true
                } label: {
                    Label("ファイル選択", systemImage: "folder")
                }

                if hasBookmark {
                    Button {
                        openBookmark()
                    } label: {
                        Label("前回のファイル", systemImage: "clock.arrow.circlepath")
                    }
                }

                Spacer()

                Button {
                    player.togglePause()
                } label: {
                    Image(systemName: player.isPaused ? "play.fill" : "pause.fill")
                        .font(.title)
                }
                .disabled(currentFileName == nil)
            }

            if let name = currentFileName {
                Text(name)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
    }

    private var debugOverlay: some View {
        Text(String(
            format: "vf-fps %.2f  drop %lld  dec-drop %lld",
            player.estimatedVfFps,
            player.frameDropCount,
            player.decoderFrameDropCount
        ))
        .font(.caption2.monospaced())
        .foregroundStyle(.green)
        .padding(4)
        .background(Color.black.opacity(0.5))
        .padding(8)
    }

    // MARK: - File opening

    private var hasBookmark: Bool {
        UserDefaults.standard.data(forKey: Self.bookmarkKey) != nil
    }

    private func open(url: URL, saveBookmark: Bool) {
        // 前のファイルへのアクセスを解放
        scopedURL?.stopAccessingSecurityScopedResource()

        let accessing = url.startAccessingSecurityScopedResource()
        scopedURL = accessing ? url : nil
        currentFileName = url.lastPathComponent

        if saveBookmark {
            // 次回起動時に「前回のファイル」から開けるようブックマーク保存
            if let data = try? url.bookmarkData(
                options: .minimalBookmark,
                includingResourceValuesForKeys: nil,
                relativeTo: nil
            ) {
                UserDefaults.standard.set(data, forKey: Self.bookmarkKey)
            }
        }

        player.play(url: url)
    }

    private func openBookmark() {
        guard let data = UserDefaults.standard.data(forKey: Self.bookmarkKey) else { return }
        var isStale = false
        // TODO: iOS では .withSecurityScope オプションは使えない（macOS専用）。
        // minimalBookmark で解決した URL に対して startAccessingSecurityScopedResource が
        // 効くかは実機未確認。効かない場合は毎回ピッカーで選ぶ運用になる。
        guard let url = try? URL(
            resolvingBookmarkData: data,
            options: [],
            relativeTo: nil,
            bookmarkDataIsStale: &isStale
        ) else {
            print("bookmark resolve failed")
            return
        }
        open(url: url, saveBookmark: isStale)
    }

    private func formatTime(_ seconds: Double) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "--:--" }
        let total = Int(seconds)
        let h = total / 3600
        let m = (total % 3600) / 60
        let s = total % 60
        return h > 0
            ? String(format: "%d:%02d:%02d", h, m, s)
            : String(format: "%d:%02d", m, s)
    }
}
