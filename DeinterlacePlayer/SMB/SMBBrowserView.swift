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
}

struct SMBEntry: Identifiable {
    let name: String
    let isDirectory: Bool
    let size: Int64
    var id: String { name }
}

/// SMBブラウズ画面。
/// 一覧取得は AMSMB2（libsmb2）、再生は mpv の smb://（libsmbclient）。
/// どちらも再生コアの外側で、ブラウズ中は映像処理に触れない。
struct SMBBrowserView: View {
    /// ファイル選択時: (再生URL, レジュームキー, 表示名)
    var onSelect: (URL, String, String) -> Void
    @Environment(\.dismiss) private var dismiss

    @State private var config = SMBConfig.load()
    @State private var client: SMB2Manager?
    @State private var connectedShare: String?
    @State private var shares: [String] = []
    @State private var entries: [SMBEntry] = []
    @State private var pathStack: [String] = []
    @State private var isLoading = false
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

    private var fileList: some View {
        List {
            if !pathStack.isEmpty {
                Button {
                    pathStack.removeLast()
                    Task { await loadDirectory() }
                } label: {
                    Label("上のフォルダへ", systemImage: "arrow.up.left")
                }
            }
            ForEach(entries) { entry in
                Button {
                    if entry.isDirectory {
                        pathStack.append(entry.name)
                        Task { await loadDirectory() }
                    } else {
                        selectFile(entry)
                    }
                } label: {
                    HStack {
                        Image(systemName: entry.isDirectory ? "folder.fill" : "film")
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
        guard let url = URL(string: "smb://\(config.host)") else { return nil }
        let credential: URLCredential?
        if config.user.isEmpty {
            credential = URLCredential(
                user: "guest", password: "", persistence: .forSession)
        } else {
            credential = URLCredential(
                user: config.user, password: config.password, persistence: .forSession)
        }
        return SMB2Manager(url: url, credential: credential)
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
        guard let client, connectedShare != nil else { return }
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
                return SMBEntry(
                    name: name,
                    isDirectory: type == .directory,
                    size: size
                )
            }
            .sorted {
                if $0.isDirectory != $1.isDirectory { return $0.isDirectory }
                return $0.name.localizedStandardCompare($1.name) == .orderedAscending
            }
        } catch {
            errorMessage = "フォルダを開けませんでした: \(error.localizedDescription)"
        }
    }

    private func selectFile(_ entry: SMBEntry) {
        guard let share = connectedShare else { return }
        let path = currentPath.isEmpty ? entry.name : currentPath + "/" + entry.name
        guard let url = config.playbackURL(share: share, path: path) else {
            errorMessage = "再生URLを組み立てられませんでした"
            return
        }
        onSelect(url, config.identity(share: share, path: path), entry.name)
        dismiss()
    }

    private func disconnect() {
        client = nil
        connectedShare = nil
        shares = []
        entries = []
        pathStack = []
    }

    private func formatSize(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }
}
