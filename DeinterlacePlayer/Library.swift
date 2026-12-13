import Foundation
import SwiftUI

/// 動画ファイル判定。プレイリスト（連続再生・次へ/前へ）の対象を
/// 動画ファイルだけに絞るために使う。SMB・ローカル共通。
enum VideoFile {
    static let extensions: Set<String> = [
        "ts", "m2ts", "mts", "tp", "trp",
        "mp4", "m4v", "mkv", "avi", "mov", "wmv", "asf",
        "flv", "f4v", "webm", "mpg", "mpeg", "m2v", "vob",
        "3gp", "ogv", "rm", "rmvb", "divx",
    ]

    static func isVideoFile(name: String) -> Bool {
        extensions.contains((name as NSString).pathExtension.lowercased())
    }
}

/// プレイリストの1項目（同一フォルダ内のファイル列）。
/// url は再生用（SMBは認証情報入り）、identity はレジューム/履歴キー
/// （認証情報を含まない）。
struct PlaylistItem {
    let url: URL
    let identity: String
    let name: String
}

/// 最近見たもの（再生履歴）の1件。
/// SMBの再生URL（パスワード入り）は保存せず、identity から再構成する。
/// ローカルはブックマークを保存して再オープンに使う。
struct HistoryEntry: Codable, Identifiable {
    let identity: String
    var name: String
    var isRemote: Bool
    var bookmark: Data?
    var lastPlayed: Date
    var duration: Double

    var id: String { identity }
}

/// 再生履歴の永続化。ResumeStore と同じく UserDefaults に JSON で保持する。
/// 再生コアには一切触れない。書き込みは再生開始時と長さ判明時のみ。
enum HistoryStore {
    private static let key = "history.entries"
    private static let maxEntries = 50

    static func load() -> [HistoryEntry] {
        guard let data = UserDefaults.standard.data(forKey: key),
              let entries = try? JSONDecoder().decode([HistoryEntry].self, from: data)
        else { return [] }
        return entries.sorted { $0.lastPlayed > $1.lastPlayed }
    }

    private static func store(_ entries: [HistoryEntry]) {
        if let data = try? JSONEncoder().encode(entries) {
            UserDefaults.standard.set(data, forKey: key)
        }
    }

    /// 再生開始を記録する（既存なら先頭へ移動して日時更新）。
    static func touch(identity: String, name: String, isRemote: Bool, bookmark: Data?) {
        var entries = load()
        if let index = entries.firstIndex(where: { $0.identity == identity }) {
            var entry = entries.remove(at: index)
            entry.name = name
            entry.isRemote = isRemote
            if let bookmark { entry.bookmark = bookmark }
            entry.lastPlayed = Date()
            entries.insert(entry, at: 0)
        } else {
            entries.insert(
                HistoryEntry(
                    identity: identity,
                    name: name,
                    isRemote: isRemote,
                    bookmark: bookmark,
                    lastPlayed: Date(),
                    duration: 0
                ),
                at: 0
            )
        }
        if entries.count > maxEntries {
            entries = Array(entries.prefix(maxEntries))
        }
        store(entries)
    }

    /// 進捗表示用に長さを記録する（変わったときだけ書く）。
    static func updateDuration(_ duration: Double, for identity: String) {
        guard duration.isFinite, duration > 0 else { return }
        var entries = load()
        guard let index = entries.firstIndex(where: { $0.identity == identity }),
              abs(entries[index].duration - duration) > 1
        else { return }
        entries[index].duration = duration
        store(entries)
    }

    static func remove(identity: String) {
        store(load().filter { $0.identity != identity })
    }

    static func removeAll() {
        UserDefaults.standard.removeObject(forKey: key)
    }
}

/// 最近見たもの一覧。タップで再生再開、スワイプで個別削除、全削除ボタン付き。
struct HistoryView: View {
    var onSelect: (HistoryEntry) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var entries: [HistoryEntry] = []

    var body: some View {
        NavigationStack {
            Group {
                if entries.isEmpty {
                    Text("履歴はまだありません")
                        .foregroundStyle(.secondary)
                } else {
                    List {
                        ForEach(entries) { entry in
                            Button {
                                onSelect(entry)
                                dismiss()
                            } label: {
                                row(entry)
                            }
                            .buttonStyle(.plain)
                        }
                        .onDelete { offsets in
                            for index in offsets {
                                HistoryStore.remove(identity: entries[index].identity)
                            }
                            entries = HistoryStore.load()
                        }
                    }
                }
            }
            .navigationTitle("最近見たもの")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("閉じる") { dismiss() }
                }
                if !entries.isEmpty {
                    ToolbarItem(placement: .primaryAction) {
                        Button("全削除", role: .destructive) {
                            HistoryStore.removeAll()
                            entries = []
                        }
                    }
                }
            }
        }
        .preferredColorScheme(.dark)
        .onAppear { entries = HistoryStore.load() }
    }

    private func row(_ entry: HistoryEntry) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Image(systemName: entry.isRemote ? "network" : "folder")
                    .foregroundStyle(.secondary)
                Text(entry.name)
                    .lineLimit(2)
            }
            HStack(spacing: 8) {
                Text(entry.lastPlayed.formatted(date: .abbreviated, time: .shortened))
                if let progress = progressText(entry) {
                    Text(progress)
                }
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            if let fraction = progressFraction(entry) {
                ProgressView(value: fraction)
                    .progressViewStyle(.linear)
            }
        }
        .padding(.vertical, 2)
        .contentShape(Rectangle())
    }

    private func progressFraction(_ entry: HistoryEntry) -> Double? {
        guard entry.duration > 0,
              let pos = ResumeStore.position(for: entry.identity),
              pos > 0
        else { return nil }
        return min(max(pos / entry.duration, 0), 1)
    }

    private func progressText(_ entry: HistoryEntry) -> String? {
        guard let pos = ResumeStore.position(for: entry.identity), pos >= 10
        else { return nil }
        if entry.duration > 0 {
            return "\(formatTime(pos)) / \(formatTime(entry.duration))"
        }
        return formatTime(pos)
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
