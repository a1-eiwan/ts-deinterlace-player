import Darwin
import SwiftUI
import UniformTypeIdentifiers

/// コントロールバーから開く自前パネルの種類
enum ControlPanel: Equatable {
    case deinterlace
    case speed
    case aspect

    var title: String {
        switch self {
        case .deinterlace: return "解除方式"
        case .speed: return "倍速"
        case .aspect: return "アスペクト比"
        }
    }
}

struct ContentView: View {
    @StateObject private var player = PlayerState()
    @StateObject private var settings = AppSettings()
    @State private var showingPicker = false
    @State private var showingSMB = false
    @State private var showingSettings = false
    @State private var showingHistory = false
    /// プレイリスト（同一フォルダ内のファイル列）と現在位置。
    /// 連続再生・次へ/前へはこの列の中で遷移する。
    @State private var playlist: [PlaylistItem] = []
    @State private var playlistIndex = 0
    @State private var currentFileName: String?
    /// レジューム保存用キー（認証情報を含まない識別子）
    @State private var currentIdentity: String?
    /// セキュリティスコープ付きリソースへのアクセスを再生中保持する
    @State private var scopedURL: URL?
    /// シークバー操作中の一時値（nil = 操作していない）
    @State private var scrubValue: Double?
    /// コントロールオーバーレイの表示状態（映像部分タップでトグル）
    @State private var controlsVisible = true
    /// 画面ロック（誤タップ防止。ロック中は解除ボタン以外無効）
    @State private var isLocked = false
    /// ロック解除ボタンの一時表示（ロック中も3秒で自動非表示し、
    /// タップで再表示する。縦横どちらでも同じ挙動）
    @State private var lockButtonVisible = false
    @State private var lockButtonHideTask: Task<Void, Never>?
    /// 現在の解除方式と 60/30（初期値は設定のデフォルト）
    @State private var method: DeinterlaceMethod = .bwdif
    @State private var fieldRate = true
    @State private var aspectMode: AspectMode = .fit
    /// 自前パネル（解除方式/倍速/アスペクト比）の表示状態。nil = 閉。
    /// SwiftUI Menu は実機（LiveContainer）で項目タップが無反応だったため
    /// 通常 Button のオーバーレイパネルに置き換えた（v0.2.1）。
    @State private var activePanel: ControlPanel?
    /// シークバー操作中かどうか（自動非表示タイマー停止判定用）
    @State private var isScrubbing = false
    /// UI自動非表示の期限（nil = タイマー停止中）。
    /// 操作のたびに期限だけ更新し、Task は1本を使い回す。
    @State private var autoHideDeadline: Date?
    @State private var autoHideTask: Task<Void, Never>?
    /// 画面中央のHUD表示（シーク/音量/倍速フィードバック）
    @State private var hudText: String?
    @State private var hudClearTask: Task<Void, Never>?
    @State private var lastResumeSave = Date.distantPast
    @State private var didApplyDefaults = false
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @Environment(\.scenePhase) private var scenePhase

    private static let bookmarkKey = "lastFileBookmark"

    /// iPhone 横向き（縦方向が compact）では映像を全画面にし、
    /// コントロールを下部にオーバーレイする。
    private var isLandscapePhone: Bool { verticalSizeClass == .compact }

    /// ファイルピッカー/SMB/設定のいずれかが表示中か（自動非表示判定用）
    private var anySheetShowing: Bool {
        showingPicker || showingSMB || showingSettings || showingHistory
    }

    private var hasPrevious: Bool { playlistIndex > 0 }
    private var hasNext: Bool { playlistIndex + 1 < playlist.count }

    var body: some View {
        // 縦・横でビュー構造を変えると SwiftUI が MPVViewController を
        // 作り直し、回転のたびに再生がリセットされる恐れがある。
        // 構造は一本化し、コントロールは常時下部オーバーレイにする
        // （縦向きでは映像のレターボックス黒帯の上に乗る）。
        ZStack {
            videoView
                .ignoresSafeArea()

            // 映像部分のタップ/スワイプ。コントロールは上のレイヤーで
            // ヒットテストを吸収するため、ボタン操作では発火しない。
            GestureOverlay(
                isLocked: isLocked,
                onLockedTap: {
                    showLockButtonTemporarily()
                },
                onSingleTap: {
                    withAnimation(.easeInOut(duration: 0.25)) {
                        controlsVisible.toggle()
                    }
                    if controlsVisible {
                        noteUserActivity()
                    } else {
                        suspendAutoHide()
                    }
                },
                onDoubleTapSeek: { delta in
                    player.seekRelative(delta)
                    showHUD(delta < 0 ? "−10秒" : "+10秒")
                    noteUserActivity()
                },
                onSeekPreview: { target in
                    // スワイプ中も操作中として扱い、途中で消えないようにする
                    noteUserActivity()
                    if let target {
                        showHUD(formatTime(target), sticky: true)
                    } else {
                        hideHUD()
                    }
                },
                currentTime: { player.timePos },
                duration: { player.duration },
                onSeekCommit: { target in
                    player.seek(to: target)
                    noteUserActivity()
                },
                onVolumeChange: { volume in
                    player.setVolume(volume)
                    showHUD("音量 \(Int(volume))")
                    noteUserActivity()
                },
                currentVolume: { player.volume }
            )
            .ignoresSafeArea()

            VStack(spacing: 0) {
                Spacer()
                controls
                    .padding(.horizontal)
                    .padding(.vertical, isLandscapePhone ? 8 : 16)
                    .background(Color.black.opacity(0.55))
            }
            // 非表示時もビュー構造は維持し（MPVViewController再生成回避）、
            // 透明化＋ヒットテスト無効化で全画面タップを受け付ける。
            .opacity(controlsVisible && !isLocked ? 1 : 0)
            .allowsHitTesting(controlsVisible && !isLocked)

            panelOverlay

            if let hudText {
                Text(hudText)
                    .font(.title3.monospacedDigit())
                    .padding(.horizontal, 16)
                    .padding(.vertical, 8)
                    .background(Color.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 10))
                    .allowsHitTesting(false)
            }

            if isLocked && lockButtonVisible {
                VStack {
                    Spacer()
                    HStack {
                        Spacer()
                        Button {
                            isLocked = false
                            controlsVisible = true
                            noteUserActivity()
                        } label: {
                            Image(systemName: "lock.fill")
                                .font(.title3)
                                .padding(12)
                                .background(Color.black.opacity(0.45), in: Circle())
                        }
                        .padding(.trailing, 16)
                        .padding(.bottom, isLandscapePhone ? 8 : 16)
                        .accessibilityLabel("ロック解除")
                    }
                }
                .transition(.opacity)
            }
        }
        .statusBarHidden(!controlsVisible || isLocked)
        .preferredColorScheme(.dark)
        .onAppear {
            SMBKeepAlive.shared.setEnabled(settings.smbKeepAliveEnabled)
            if !didApplyDefaults {
                didApplyDefaults = true
                method = settings.defaultMethod
                fieldRate = settings.defaultFieldRate
                migrateBookmarkToHistory()
            }
        }
        .onChange(of: settings.smbKeepAliveEnabled) { _, enabled in
            SMBKeepAlive.shared.setEnabled(enabled)
        }
        .onChange(of: player.timePos) { _, _ in
            saveResumeThrottled()
        }
        .onChange(of: player.isPaused) { _, paused in
            if paused {
                saveResume()
                // 一時停止中は自動非表示せず、コントロールを表示する
                suspendAutoHide()
                if !isLocked {
                    withAnimation(.easeInOut(duration: 0.25)) {
                        controlsVisible = true
                    }
                }
            } else {
                noteUserActivity()
            }
        }
        .onChange(of: activePanel) { _, panel in
            if panel == nil {
                noteUserActivity()
            } else {
                suspendAutoHide()
            }
        }
        .onChange(of: anySheetShowing) { _, showing in
            if showing { suspendAutoHide() } else { noteUserActivity() }
        }
        .onChange(of: isLocked) { _, locked in
            if locked {
                suspendAutoHide()
                // ロック直後は解除ボタンを出し、3秒で自動非表示にする
                showLockButtonTemporarily()
            } else {
                lockButtonHideTask?.cancel()
                lockButtonHideTask = nil
                lockButtonVisible = false
                noteUserActivity()
            }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { saveResume() }
        }
        .onChange(of: settings.defaultMethod) { _, newMethod in
            method = newMethod
            applyVF()
        }
        .onChange(of: settings.defaultFieldRate) { _, newValue in
            fieldRate = newValue
            applyVF()
        }
        .onChange(of: player.eofReached) { _, reached in
            if reached { handleEOF() }
        }
        .fileImporter(
            isPresented: $showingPicker,
            allowedContentTypes: Self.allowedTypes,
            allowsMultipleSelection: false
        ) { result in
            switch result {
            case .success(let urls):
                if let url = urls.first {
                    openLocal(url: url, saveBookmark: true)
                }
            case .failure(let error):
                print("fileImporter error: \(error)")
            }
        }
        .sheet(isPresented: $showingSMB) {
            SMBBrowserView { items, index in
                openPlaylist(items, index: index)
            }
        }
        .sheet(isPresented: $showingHistory) {
            HistoryView { entry in
                openHistory(entry)
            }
        }
        .sheet(isPresented: $showingSettings) {
            SettingsView(settings: settings)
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
            MPVPlayerView(
                state: player,
                initialURL: nil,
                initialVF: settings.defaultMethod.vfString(
                    fieldRate: settings.defaultFieldRate)
            )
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
                .opacity(controlsVisible && settings.debugOverlayEnabled ? 1 : 0)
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
                        isScrubbing = editing
                        if editing {
                            suspendAutoHide()
                        } else {
                            if let value = scrubValue {
                                player.seek(to: value)
                                scrubValue = nil
                            }
                            noteUserActivity()
                        }
                    }
                )
                Text(formatTime(player.duration))
                    .monospacedDigit()
            }

            HStack(spacing: 20) {
                Button {
                    showingPicker = true
                } label: {
                    Label("ファイル", systemImage: "folder")
                }

                Button {
                    showingSMB = true
                } label: {
                    Label("SMB", systemImage: "network")
                }

                Button {
                    showingHistory = true
                } label: {
                    Label("履歴", systemImage: "clock.arrow.circlepath")
                }

                Spacer()

                Button {
                    playPrevious()
                } label: {
                    Image(systemName: "backward.end.fill")
                        .font(.title3)
                }
                .disabled(!hasPrevious)
                .accessibilityLabel("前のファイル")

                Button {
                    player.togglePause()
                } label: {
                    Image(systemName: player.isPaused ? "play.fill" : "pause.fill")
                        .font(.title)
                }
                .disabled(currentFileName == nil)

                Button {
                    playNext()
                } label: {
                    Image(systemName: "forward.end.fill")
                        .font(.title3)
                }
                .disabled(!hasNext)
                .accessibilityLabel("次のファイル")
            }

            HStack(spacing: 14) {
                Button {
                    togglePanel(.deinterlace)
                } label: {
                    Label(
                        method == .none ? "解除なし" : "\(method.rawValue) \(fieldRate ? 60 : 30)",
                        systemImage: "waveform.path"
                    )
                }

                Button {
                    togglePanel(.speed)
                } label: {
                    Label(String(format: "%.2g×", player.speed), systemImage: "gauge.with.dots.needle.33percent")
                }

                Button {
                    togglePanel(.aspect)
                } label: {
                    Label(aspectMode.label, systemImage: "aspectratio")
                }

                Button {
                    settings.continuousPlayback.toggle()
                    showHUD(settings.continuousPlayback ? "連続再生オン" : "連続再生オフ")
                } label: {
                    Image(systemName: "repeat")
                        .foregroundColor(settings.continuousPlayback ? Color.accentColor : Color.gray)
                }
                .accessibilityLabel("連続再生切替")

                Button {
                    isLocked = true
                } label: {
                    Image(systemName: "lock.open")
                }
                .accessibilityLabel("画面ロック")

                Button {
                    showingSettings = true
                } label: {
                    Image(systemName: "gearshape")
                }
                .accessibilityLabel("設定")

                Spacer()

                // 終了ボタン（コントロールバー右端）。
                // LiveContainer 通常モードではアプリ内から一覧に戻れないため、
                // プロセスを終了して次回起動時に一覧から始める。
                Button(role: .destructive) {
                    saveResume()
                    exit(0)
                } label: {
                    Image(systemName: "power")
                }
                .accessibilityLabel("終了")
            }
            .font(.callout)

            if let name = currentFileName {
                Text(name)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
        // コントロール内のタップで自動非表示タイマーをリセット。
        // simultaneous なのでボタン動作は妨げない。
        .simultaneousGesture(
            TapGesture().onEnded { noteUserActivity() }
        )
    }

    // MARK: - 自前パネル（Menu 代替）

    /// パネルのオーバーレイ（バックドロップ＋カード）。
    /// バックドロップは GestureOverlay より上で外側タップを吸収し、
    /// パネルだけを閉じる（コントロール表示トグルは発火させない）。
    @ViewBuilder
    private var panelOverlay: some View {
        if let panel = activePanel {
            Color.black.opacity(0.35)
                .ignoresSafeArea()
                .onTapGesture { closePanel() }
                .transition(.opacity)

            VStack(spacing: 0) {
                Spacer()
                HStack(spacing: 0) {
                    panelCard(panel)
                    Spacer()
                }
            }
            .padding(.leading, 16)
            .padding(.trailing, 16)
            // コントロールバーの上に重ねる（横向きはバーが薄い分小さく）
            .padding(.bottom, isLandscapePhone ? 118 : 168)
            .transition(.opacity)
        }
    }

    private func togglePanel(_ panel: ControlPanel) {
        withAnimation(.easeInOut(duration: 0.2)) {
            activePanel = activePanel == panel ? nil : panel
        }
    }

    private func closePanel() {
        withAnimation(.easeInOut(duration: 0.2)) {
            activePanel = nil
        }
    }

    private func panelCard(_ panel: ControlPanel) -> some View {
        VStack(spacing: 0) {
            HStack {
                Text(panel.title)
                    .font(.headline)
                Spacer()
                Button {
                    closePanel()
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .foregroundStyle(.secondary)
                }
                .accessibilityLabel("閉じる")
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)

            Divider()

            ScrollView {
                VStack(spacing: 0) {
                    panelRows(panel)
                }
                .padding(.vertical, 4)
            }
            // 横向きで画面からはみ出さないよう高さを制限する
            .frame(maxHeight: isLandscapePhone ? 230 : 420)
        }
        .frame(width: 280)
        .background(
            Color(red: 0.12, green: 0.12, blue: 0.12).opacity(0.95),
            in: RoundedRectangle(cornerRadius: 14)
        )
        .shadow(color: .black.opacity(0.4), radius: 12, y: 4)
        // カード内の非ボタン部分のタップでバックドロップに抜けないように吸収
        .contentShape(RoundedRectangle(cornerRadius: 14))
        .onTapGesture {}
    }

    @ViewBuilder
    private func panelRows(_ panel: ControlPanel) -> some View {
        switch panel {
        case .deinterlace:
            deinterlaceRows
        case .speed:
            speedRows
        case .aspect:
            aspectRows
        }
    }

    @ViewBuilder
    private var deinterlaceRows: some View {
        ForEach(DeinterlaceMethod.allCases) { m in
            panelRow(
                label: m.label,
                selected: m == method,
                disabled: !m.isAvailable
            ) {
                // 方式と60/30を続けて触れるよう、選択しても閉じない
                method = m
                applyVF()
                showHUD("解除: \(m.label)")
            }
        }
        Divider()
            .padding(.vertical, 4)
        panelRow(
            label: "60fps（フィールド）",
            selected: fieldRate,
            disabled: method == .none
        ) {
            fieldRate = true
            applyVF()
            showHUD("60fps")
        }
        panelRow(
            label: "30fps（フレーム）",
            selected: !fieldRate,
            disabled: method == .none
        ) {
            fieldRate = false
            applyVF()
            showHUD("30fps")
        }
    }

    @ViewBuilder
    private var speedRows: some View {
        ForEach([0.5, 0.75, 1.0, 1.25, 1.5, 2.0], id: \.self) { speed in
            panelRow(
                label: String(format: "%.2g×", speed),
                selected: abs(player.speed - speed) < 0.01
            ) {
                player.setSpeed(speed)
                showHUD(String(format: "%.2g倍速", speed))
                closePanel()
            }
        }
    }

    @ViewBuilder
    private var aspectRows: some View {
        ForEach(AspectMode.allCases) { mode in
            panelRow(
                label: mode.label,
                selected: mode == aspectMode
            ) {
                aspectMode = mode
                player.setAspect(mode)
                showHUD("表示: \(mode.label)")
                closePanel()
            }
        }
    }

    private func panelRow(
        label: String,
        selected: Bool,
        disabled: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Text(label)
                Spacer()
                Image(systemName: "checkmark")
                    .opacity(selected ? 1 : 0)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 9)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundColor(disabled ? Color.gray : Color.white)
        .disabled(disabled)
    }

    // MARK: - UI自動非表示

    /// 自動非表示してよい状態か。
    /// 再生中・ファイル選択済み・表示中・未ロック・パネル/シート非表示・
    /// シークバー非操作のときだけ true。
    private var autoHideEligible: Bool {
        controlsVisible
            && !isLocked
            && !player.isPaused
            && currentFileName != nil
            && activePanel == nil
            && !anySheetShowing
            && !isScrubbing
    }

    /// 操作があったことを記録し、自動非表示の期限を3秒後に延ばす。
    /// 期限の更新だけなので、音量スワイプ等の連続イベントでも軽い。
    /// 非表示中は autoHideEligible が false になり、表示はしない。
    private func noteUserActivity() {
        guard autoHideEligible else { return }
        autoHideDeadline = Date().addingTimeInterval(3)
        ensureAutoHideTask()
    }

    /// タイマーを止める。Task は次に起きたときに期限なしを見て終了する
    /// （その前に再開すれば新しい期限でそのまま働く）。
    private func suspendAutoHide() {
        autoHideDeadline = nil
    }

    /// ロック解除ボタンを一時表示し、3秒後に自動非表示する
    /// （通常UIの自動非表示と同じ間隔。ロック中のタップで再表示）。
    private func showLockButtonTemporarily() {
        guard isLocked else { return }
        withAnimation(.easeInOut(duration: 0.25)) {
            lockButtonVisible = true
        }
        lockButtonHideTask?.cancel()
        lockButtonHideTask = Task {
            try? await Task.sleep(for: .seconds(3))
            if !Task.isCancelled, isLocked {
                withAnimation(.easeInOut(duration: 0.25)) {
                    lockButtonVisible = false
                }
            }
        }
    }

    private func ensureAutoHideTask() {
        guard autoHideTask == nil else { return }
        // hudClearTask と同じ素朴な Task 形（@MainActor 捕捉を避ける）
        autoHideTask = Task {
            while !Task.isCancelled {
                guard let deadline = autoHideDeadline else { break }
                let remaining = deadline.timeIntervalSinceNow
                if remaining > 0 {
                    try? await Task.sleep(for: .seconds(remaining))
                    continue
                }
                autoHideDeadline = nil
                if autoHideEligible {
                    withAnimation(.easeInOut(duration: 0.25)) {
                        controlsVisible = false
                    }
                }
                break
            }
            autoHideTask = nil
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

    // MARK: - HUD

    private func showHUD(_ text: String, sticky: Bool = false) {
        hudText = text
        hudClearTask?.cancel()
        if !sticky {
            hudClearTask = Task {
                try? await Task.sleep(for: .seconds(1.2))
                if !Task.isCancelled {
                    hudText = nil
                }
            }
        }
    }

    private func hideHUD() {
        hudClearTask?.cancel()
        hudText = nil
    }

    // MARK: - 解除方式

    private func applyVF() {
        player.setVF(method.vfString(fieldRate: fieldRate))
    }

    // MARK: - レジューム

    private func saveResumeThrottled() {
        let now = Date()
        guard now.timeIntervalSince(lastResumeSave) >= 5 else { return }
        lastResumeSave = now
        saveResume()
    }

    private func saveResume() {
        if let identity = currentIdentity {
            HistoryStore.updateDuration(player.duration, for: identity)
        }
        guard settings.resumeEnabled, let identity = currentIdentity else { return }
        // 終端付近まで見たら「見終わった」として消す
        if player.duration > 0, player.duration - player.timePos < 30 {
            ResumeStore.clear(for: identity)
        } else {
            ResumeStore.save(player.timePos, for: identity)
        }
    }

    private func resumePosition(for identity: String) -> Double? {
        guard settings.resumeEnabled,
              let pos = ResumeStore.position(for: identity),
              pos >= 10
        else { return nil }
        return pos
    }

    // MARK: - File opening / プレイリスト

    /// プレイリストの index 番目を再生する（SMB選択・次へ/前へ・連続再生の共通経路）。
    /// startFromBeginning が true のとき（次へ/前へ・連続再生の遷移）は、
    /// 保存済みの再生位置があっても 0 秒から開始する。
    /// 明示選択・履歴からの再開は従来通り保存位置から。
    private func openPlaylist(
        _ items: [PlaylistItem], index: Int, startFromBeginning: Bool = false
    ) {
        guard items.indices.contains(index) else { return }
        playlist = items
        playlistIndex = index
        openItem(items[index], startFromBeginning: startFromBeginning)
    }

    private func openItem(_ item: PlaylistItem, startFromBeginning: Bool = false) {
        saveResume()
        scopedURL?.stopAccessingSecurityScopedResource()
        scopedURL = nil
        if item.url.isFileURL {
            let accessing = item.url.startAccessingSecurityScopedResource()
            scopedURL = accessing ? item.url : nil
        }
        currentFileName = item.name
        currentIdentity = item.identity
        updateKeepAlivePlaybackTarget(item)
        HistoryStore.touch(
            identity: item.identity,
            name: item.name,
            isRemote: !item.url.isFileURL,
            bookmark: item.url.isFileURL ? makeBookmark(item.url) : nil
        )
        if startFromBeginning {
            // 遷移先の古い保存位置は破棄して 0 秒から開始する
            ResumeStore.clear(for: item.identity)
        }
        player.play(
            url: item.url,
            startAt: startFromBeginning ? nil : resumePosition(for: item.identity))
        applyVF()
        noteUserActivity()
    }

    /// SMB再生中（一時停止含む）のHDDスリープ抑制対象を設定する。
    /// ローカル再生では対象なし。identity から共有とフォルダを取り出す。
    private func updateKeepAlivePlaybackTarget(_ item: PlaylistItem) {
        guard !item.url.isFileURL,
              let components = URLComponents(string: item.identity),
              let host = components.host
        else {
            SMBKeepAlive.shared.setPlaybackTarget(nil)
            return
        }
        let parts = components.path.split(separator: "/").map { String($0) }
        guard parts.count >= 2 else {
            SMBKeepAlive.shared.setPlaybackTarget(nil)
            return
        }
        var config = SMBConfig.load()
        config.host = host
        let directoryPath = parts.dropFirst().dropLast().joined(separator: "/")
        SMBKeepAlive.shared.setPlaybackTarget(
            SMBKeepAlive.Target(
                config: config, share: parts[0], directoryPath: directoryPath))
    }

    private func playNext() {
        guard hasNext else { return }
        openPlaylist(playlist, index: playlistIndex + 1, startFromBeginning: true)
        showHUD("次のファイル")
    }

    private func playPrevious() {
        guard hasPrevious else { return }
        openPlaylist(playlist, index: playlistIndex - 1, startFromBeginning: true)
        showHUD("前のファイル")
    }

    /// 終端到達時: 見終わったものとしてレジュームを消し、
    /// 連続再生オンなら同一フォルダの次ファイルへ遷移する。
    private func handleEOF() {
        if let identity = currentIdentity {
            ResumeStore.clear(for: identity)
        }
        guard settings.continuousPlayback, hasNext else { return }
        playNext()
    }

    private func makeBookmark(_ url: URL) -> Data? {
        try? url.bookmarkData(
            options: .minimalBookmark,
            includingResourceValuesForKeys: nil,
            relativeTo: nil
        )
    }

    private func openLocal(url: URL, saveBookmark: Bool) {
        // 同一フォルダの動画列をプレイリストにする（列挙できなければ単体）。
        // セキュリティスコープの都合で兄弟ファイルにアクセスできない場合がある。
        let accessing = url.startAccessingSecurityScopedResource()
        let items = localSiblings(of: url)
        if accessing {
            url.stopAccessingSecurityScopedResource()
        }
        if saveBookmark, let data = makeBookmark(url) {
            UserDefaults.standard.set(data, forKey: Self.bookmarkKey)
        }
        if let index = items.firstIndex(where: { $0.identity == url.path }) {
            openPlaylist(items, index: index)
        } else {
            openPlaylist(
                [PlaylistItem(url: url, identity: url.path, name: url.lastPathComponent)],
                index: 0
            )
        }
    }

    private func localSiblings(of url: URL) -> [PlaylistItem] {
        let directory = url.deletingLastPathComponent()
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: directory.path)
        else { return [] }
        return names
            .filter { VideoFile.isVideoFile(name: $0) }
            .sorted { $0.localizedStandardCompare($1) == .orderedAscending }
            .prefix(500)
            .map { name in
                let fileURL = directory.appendingPathComponent(name)
                return PlaylistItem(url: fileURL, identity: fileURL.path, name: name)
            }
    }

    /// 履歴から再開する。プレイリストは単体（フォルダ文脈なし）になる。
    private func openHistory(_ entry: HistoryEntry) {
        if entry.isRemote {
            guard let item = remoteItem(for: entry) else {
                showHUD("再生URLを組み立てられませんでした")
                return
            }
            openPlaylist([item], index: 0)
        } else if let data = entry.bookmark,
                  let url = resolveBookmark(data) {
            openLocal(url: url, saveBookmark: false)
        } else {
            let url = URL(fileURLWithPath: entry.identity)
            openPlaylist(
                [PlaylistItem(url: url, identity: entry.identity, name: entry.name)],
                index: 0
            )
        }
    }

    /// identity（smb://host/share/path）から再生URLを再構成する。
    /// 認証情報は保存済みSMB設定から取る（履歴には保存しない）。
    private func remoteItem(for entry: HistoryEntry) -> PlaylistItem? {
        guard let components = URLComponents(string: entry.identity),
              let host = components.host
        else { return nil }
        let parts = components.path.split(separator: "/").map { String($0) }
        guard parts.count >= 2 else { return nil }
        var config = SMBConfig.load()
        config.host = host
        let share = parts[0]
        let path = parts.dropFirst().joined(separator: "/")
        guard let url = config.playbackURL(share: share, path: path) else { return nil }
        return PlaylistItem(url: url, identity: entry.identity, name: entry.name)
    }

    private func resolveBookmark(_ data: Data) -> URL? {
        var isStale = false
        // TODO: iOS では .withSecurityScope オプションは使えない（macOS専用）。
        // minimalBookmark で解決した URL に対して startAccessingSecurityScopedResource が
        // 効くかは実機未確認。効かない場合は毎回ピッカーで選ぶ運用になる。
        return try? URL(
            resolvingBookmarkData: data,
            options: [],
            relativeTo: nil,
            bookmarkDataIsStale: &isStale
        )
    }

    /// v0.2.2 までの「前回」ブックマークを履歴の先頭へ移行する（初回のみ）。
    private func migrateBookmarkToHistory() {
        guard HistoryStore.load().isEmpty,
              let data = UserDefaults.standard.data(forKey: Self.bookmarkKey),
              let url = resolveBookmark(data)
        else { return }
        HistoryStore.touch(
            identity: url.path,
            name: url.lastPathComponent,
            isRemote: false,
            bookmark: data
        )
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
