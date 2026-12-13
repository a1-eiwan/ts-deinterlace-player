import AMSMB2
import Foundation

/// SMB接続先HDDのスリープ抑制（キープアライブ）。
///
/// ブラウズ中・SMB再生中（一時停止含む）に、45秒ごとに接続先共有の
/// フォルダ一覧取得を1回だけ行い、HDDへのアクセスを発生させて
/// スリープタイマーをリセットさせる。非同期・低頻度で、再生コア
/// （mpv）には触れない。再生中は mpv 自体が読み続けるため、
/// 主な対象はブラウズ中と一時停止中。
///
/// 限界: HDD側のスリープタイマーが間隔（45秒）より短い場合や、
/// サーバー側キャッシュで参照がディスクに届かない場合は効かない
/// ことがある。失敗しても無言で次周期に再接続を試みる。
@MainActor
final class SMBKeepAlive {
    static let shared = SMBKeepAlive()

    /// キープアライブ間隔（秒）。一般的なHDDスリープタイマー
    /// （数分〜）より十分短く、通信量は無視できる水準。
    private let intervalSeconds: Double = 45

    struct Target: Equatable {
        var config: SMBConfig
        var share: String
        /// 参照する共有内フォルダパス（空 = ルート）
        var directoryPath: String
    }

    private var enabled = true
    private var browsingTarget: Target?
    private var playbackTarget: Target?
    private var loopTask: Task<Void, Never>?
    private var client: SMB2Manager?
    /// 接続済みクライアントの宛先キー（ホスト/共有/ユーザー）。
    /// フォルダが変わっても接続は再利用する。
    private var clientKey: String?

    private init() {}

    func setEnabled(_ value: Bool) {
        enabled = value
        updateLoop()
    }

    /// ブラウズ中の対象（共有接続中のみ。画面を閉じたら nil）。
    func setBrowsingTarget(_ target: Target?) {
        browsingTarget = target
        updateLoop()
    }

    /// 再生中の対象（SMBファイル再生中のみ。ローカル再生では nil）。
    func setPlaybackTarget(_ target: Target?) {
        playbackTarget = target
        updateLoop()
    }

    /// 再生対象を優先し、なければブラウズ対象を使う。
    private var currentTarget: Target? {
        playbackTarget ?? browsingTarget
    }

    private func updateLoop() {
        if enabled, currentTarget != nil {
            guard loopTask == nil else { return }
            loopTask = Task { [weak self] in
                while !Task.isCancelled {
                    guard let self else { break }
                    // 直近の操作自体がHDDに触れているので、まず間隔分待つ
                    try? await Task.sleep(for: .seconds(self.intervalSeconds))
                    if Task.isCancelled { break }
                    await self.touchOnce()
                }
            }
        } else {
            loopTask?.cancel()
            loopTask = nil
            client = nil
            clientKey = nil
        }
    }

    /// 対象フォルダの一覧を1回取得する。結果は使わない。
    private func touchOnce() async {
        guard enabled, let target = currentTarget else { return }
        let key = "\(target.config.host)|\(target.share)|\(target.config.user)"
        do {
            let manager: SMB2Manager
            if let client, clientKey == key {
                manager = client
            } else {
                guard let newClient = target.config.makeManager() else { return }
                try await newClient.connectShare(name: target.share)
                client = newClient
                clientKey = key
                manager = newClient
            }
            let path = target.directoryPath.isEmpty ? "/" : target.directoryPath
            _ = try await manager.contentsOfDirectory(atPath: path)
        } catch {
            // 失敗時は接続を捨て、次周期に再接続する（無言）
            client = nil
            clientKey = nil
        }
    }
}

extension SMBConfig: Equatable {
    static func == (lhs: SMBConfig, rhs: SMBConfig) -> Bool {
        lhs.host == rhs.host
            && lhs.share == rhs.share
            && lhs.user == rhs.user
            && lhs.password == rhs.password
    }
}
