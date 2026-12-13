import AMSMB2
import Foundation
import SwiftUI

/// SMB接続設定（UserDefaults保存、個人用）。
struct SMBConfig {
    var host: String = ""
    var share: String = ""
    var user: String = ""
    var password: String = ""

    private enum Keys {
        static let host = "smb.host"
        static let share = "smb.share"
        static let user = "smb.user"
        static let password = "smb.password"
    }

    static func load() -> SMBConfig {
        let d = UserDefaults.standard
        return SMBConfig(
            host: d.string(forKey: Keys.host) ?? "",
            share: d.string(forKey: Keys.share) ?? "",
            user: d.string(forKey: Keys.user) ?? "",
            password: d.string(forKey: Keys.password) ?? ""
        )
    }

    func save() {
        let d = UserDefaults.standard
        d.set(host, forKey: Keys.host)
        d.set(share, forKey: Keys.share)
        d.set(user, forKey: Keys.user)
        d.set(password, forKey: Keys.password)
    }

    /// mpv に渡す smb:// URL（認証情報入り）。
    /// path は共有内パス（先頭スラッシュなし）。
    func playbackURL(share: String, path: String) -> URL? {
        var components = URLComponents()
        components.scheme = "smb"
        components.host = host
        if !user.isEmpty {
            components.user = user
            components.password = password
        }
        let fullPath = "/" + share + (path.isEmpty ? "" : "/" + path)
        components.path = fullPath
        return components.url
    }

    /// レジューム保存用キー（認証情報を含まない）
    func identity(share: String, path: String) -> String {
        "smb://\(host)/\(share)/\(path)"
    }

    /// AMSMB2 クライアント（ブラウズとキープアライブで共用）。
    func makeManager() -> SMB2Manager? {
        guard let url = URL(string: "smb://\(host)") else { return nil }
        let credential: URLCredential
        if user.isEmpty {
            credential = URLCredential(
                user: "guest", password: "", persistence: .forSession)
        } else {
            credential = URLCredential(
                user: user, password: password, persistence: .forSession)
        }
        return SMB2Manager(url: url, credential: credential)
    }
}

struct SMBEntry: Identifiable {
    let name: String
    let isDirectory: Bool
    let size: Int64
    let modified: Date?
    var id: String { name }
}

/// ファイル一覧のソートキー
enum SMBSortKey: String, CaseIterable {
    case name
    case date
    case size

    var label: String {
        switch self {
        case .name: return "名前"
        case .date: return "日付"
        case .size: return "サイズ"
        }
    }
}

/// SMBブラウズ画面。
/// 一覧取得は AMSMB2（libsmb2）、再生は mpv の smb://（libsmbclient）。
/// どちらも再生コアの外側で、ブラウズ中は映像処理に触れない。
struct SMBBrowserView: View {
    /// ファイル選択時: (表示中フォルダのファイル列＝プレイリスト, 選択位置)
    var onSelect: ([PlaylistItem], Int) -> Void
    @Environment(\.dismiss) private var dismiss

    @State private var config = SMBConfig.load()
    @State private var client: SMB2Manager?
    @State private var connectedShare: String?
    @State private var shares: [String] = []
    @State private var entries: [SMBEntry] = []
    @State private var pathStack: [String] = []
    @State private var isLoading = false
    /// 表示中フォルダ内の名前検索（部分一致、再帰検索はしない）
    @State private var searchText = ""
    @State private var sortKey: SMBSortKey = .name
    @State private var sortAscending = true
    @State private var errorMessage: String?
    @State private var showingConfig = false

    private var currentPath: String { pathStack.joined(separator: "/") }

    var body: some View {
        NavigationStack {
            Group {
                if connectedShare == nil && shares.isEmpty {
                    configForm
                } else if connectedShare == nil {
                    shareList
                } else {
                    fileList
                }
            }
            .navigationTitle(title)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("閉じる") { dismiss() }
                }
                if connectedShare != nil || !shares.isEmpty {
                    ToolbarItem(placement: .primaryAction) {
                        Button("接続設定") {
                            disconnect()
                            showingConfig = true
                        }
                    }
                }
            }
            .overlay {
                if isLoading {
                    ProgressView("接続中…")
                        .padding()
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                }
            }
            .alert("エラー", isPresented: Binding(
                get: { errorMessage != nil },
                set: { if !$0 { errorMessage = nil } }
            )) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(errorMessage ?? "")
            }
        }
        .preferredColorScheme(.dark)
        .onAppear {
            // 保存済み設定があれば自動接続を試みる
            if !config.host.isEmpty, client == nil {
                Task { await connect() }
            }
        }
        .onDisappear {
            // ブラウズ終了後は再生側の対象に任せる
            SMBKeepAlive.shared.setBrowsingTarget(nil)
        }
    }

    private var title: String {
        if let share = connectedShare {
            return currentPath.isEmpty ? share : (pathStack.last ?? share)
        }
        return "SMB"
    }

    // MARK: - 接続設定フォーム

    private var configForm: some View {
        Form {
            Section("サーバー") {
                TextField("ホスト名 / IPアドレス", text: $config.host)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
                    .keyboardType(.URL)
                TextField("共有名（空欄なら一覧から選択）", text: $config.share)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
            }
            Section("認証") {
                TextField("ユーザー名（空欄ならゲスト）", text: $config.user)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
                SecureField("パスワード", text: $config.password)
            }
            Section {
                Button("接続") {
                    config.save()
                    Task { await connect() }
                }
                .disabled(config.host.isEmpty || isLoading)
            }
        }
    }

    private var shareList: some View {
        List(shares, id: \.self) { share in
            Button {
                Task { await openShare(share) }
            } label: {
                Label(share, systemImage: "externaldrive.connected.to.line.below")
            }
        }
    }

    /// 検索・ソート適用後の表示列。フォルダは常に先頭に置く。
    private var displayedEntries: [SMBEntry] {
        let filtered: [SMBEntry]
        if searchText.isEmpty {
            filtered = entries
        } else {
            filtered = entries.filter {
                $0.name.localizedCaseInsensitiveContains(searchText)
            }
        }
        return filtered.sorted { a, b in
            if a.isDirectory != b.isDirectory { return a.isDirectory }
            let order: ComparisonResult
            switch sortKey {
            case .name:
                order = a.name.localizedStandardCompare(b.name)
            case .date:
                let da = a.modified ?? Date.distantPast
                let db = b.modified ?? Date.distantPast
                order = da == db ? .orderedSame : (da < db ? .orderedAscending : .orderedDescending)
            case .size:
                order = a.size == b.size ? .orderedSame : (a.size < b.size ? .orderedAscending : .orderedDescending)
            }
            if order == .orderedSame {
                return a.name.localizedStandardCompare(b.name) == .orderedAscending
            }
            return sortAscending ? order == .orderedAscending : order == .orderedDescending
        }
    }

    private var fileList: some View {
        VStack(spacing: 0) {
            searchSortBar
            entryList
        }
    }

    /// 検索欄＋ソートボタン（SwiftUI Menu は使わず通常 Button）。
    /// 同じキーを再タップで昇順/降順を切り替える。
    private var searchSortBar: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass")
                    .foregroundStyle(.secondary)
                TextField("このフォルダ内を検索", text: $searchText)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
                if !searchText.isEmpty {
                    Button {
                        searchText = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .accessibilityLabel("検索をクリア")
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(
                Color(red: 0.16, green: 0.16, blue: 0.16),
                in: RoundedRectangle(cornerRadius: 9)
            )

            HStack(spacing: 8) {
                ForEach(SMBSortKey.allCases, id: \.rawValue) { key in
                    Button {
                        if sortKey == key {
                            sortAscending.toggle()
                        } else {
                            sortKey = key
                            // 名前は昇順、日付/サイズは降順（新しい/大きい順）を初期値に
                            sortAscending = key == .name
                        }
                    } label: {
                        HStack(spacing: 3) {
                            Text(key.label)
                            if sortKey == key {
                                Image(systemName: sortAscending ? "arrow.up" : "arrow.down")
                                    .font(.caption2)
                            }
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(
                            sortKey == key
                                ? Color.accentColor.opacity(0.35)
                                : Color(red: 0.16, green: 0.16, blue: 0.16),
                            in: Capsule()
                        )
                    }
                    .buttonStyle(.plain)
                }
                Spacer()
                Text("\(displayedEntries.count)件")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal)
        .padding(.vertical, 8)
    }

    private var entryList: some View {
        List {
            if !pathStack.isEmpty {
                Button {
                    pathStack.removeLast()
                    searchText = ""
                    Task { await loadDirectory() }
                } label: {
                    Label("上のフォルダへ", systemImage: "arrow.up.left")
                }
            }
            ForEach(displayedEntries) { entry in
                Button {
                    if entry.isDirectory {
                        pathStack.append(entry.name)
                        searchText = ""
                        Task { await loadDirectory() }
                    } else {
                        selectFile(entry)
                    }
                } label: {
                    HStack {
                        Image(systemName: entry.isDirectory
                            ? "folder.fill"
                            : (VideoFile.isVideoFile(name: entry.name) ? "film" : "doc"))
                            .foregroundStyle(entry.isDirectory ? .yellow : .secondary)
                        Text(entry.name)
                            .lineLimit(2)
                        Spacer()
                        if !entry.isDirectory {
                            Text(formatSize(entry.size))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
    }

    // MARK: - 接続・一覧取得

    private func makeClient() -> SMB2Manager? {
        config.makeManager()
    }

    private func connect() async {
        guard let newClient = makeClient() else {
            errorMessage = "ホスト名が不正です"
            return
        }
        client = newClient
        if config.share.isEmpty {
            isLoading = true
            defer { isLoading = false }
            do {
                let list = try await newClient.listShares()
                shares = list.map { $0.name }.sorted()
                if shares.isEmpty {
                    errorMessage = "共有が見つかりませんでした"
                }
            } catch {
                errorMessage = "接続に失敗しました: \(error.localizedDescription)"
                client = nil
            }
        } else {
            await openShare(config.share)
        }
    }

    private func openShare(_ share: String) async {
        guard let client else { return }
        isLoading = true
        defer { isLoading = false }
        do {
            try await client.connectShare(name: share)
            connectedShare = share
            pathStack = []
            await loadDirectory()
        } catch {
            errorMessage = "共有「\(share)」に接続できませんでした: \(error.localizedDescription)"
        }
    }

    private func loadDirectory() async {
        guard let client, let share = connectedShare else { return }
        // ブラウズ中のHDDスリープ抑制対象を表示中フォルダに合わせる
        SMBKeepAlive.shared.setBrowsingTarget(
            SMBKeepAlive.Target(
                config: config, share: share, directoryPath: currentPath))
        isLoading = true
        defer { isLoading = false }
        do {
            // ルートは "/" を渡す（AMSMB2 のテストでもこの形式）
            let items = try await client.contentsOfDirectory(
                atPath: currentPath.isEmpty ? "/" : currentPath)
            entries = items.compactMap { item -> SMBEntry? in
                guard let name = item[.nameKey] as? String,
                      name != ".", name != ".."
                else { return nil }
                let type = item[.fileResourceTypeKey] as? URLFileResourceType
                let size = (item[.fileSizeKey] as? Int64) ?? 0
                let modified = item[.contentModificationDateKey] as? Date
                return SMBEntry(
                    name: name,
                    isDirectory: type == .directory,
                    size: size,
                    modified: modified
                )
            }
        } catch {
            errorMessage = "フォルダを開けませんでした: \(error.localizedDescription)"
        }
    }

    private func selectFile(_ entry: SMBEntry) {
        guard let share = connectedShare else { return }
        // プレイリストは表示中フォルダの動画ファイル列のみ
        // （検索・ソート適用後の表示順。字幕・画像等へ遷移しない）。
        // 動画以外を明示的にタップした場合はそのファイル単体で再生を試みる。
        let files: [SMBEntry]
        if VideoFile.isVideoFile(name: entry.name) {
            files = displayedEntries.filter {
                !$0.isDirectory && VideoFile.isVideoFile(name: $0.name)
            }
        } else {
            files = [entry]
        }
        var items: [PlaylistItem] = []
        var selectedIndex = 0
        for file in files {
            let path = currentPath.isEmpty ? file.name : currentPath + "/" + file.name
            guard let url = config.playbackURL(share: share, path: path) else { continue }
            if file.name == entry.name { selectedIndex = items.count }
            items.append(PlaylistItem(
                url: url,
                identity: config.identity(share: share, path: path),
                name: file.name
            ))
        }
        guard !items.isEmpty else {
            errorMessage = "再生URLを組み立てられませんでした"
            return
        }
        onSelect(items, selectedIndex)
        dismiss()
    }

    private func disconnect() {
        SMBKeepAlive.shared.setBrowsingTarget(nil)
        client = nil
        connectedShare = nil
        shares = []
        entries = []
        pathStack = []
        searchText = ""
    }

    private func formatSize(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }
}
