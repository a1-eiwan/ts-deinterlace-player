import Foundation
import SwiftUI

/// インターレース解除方式。
/// mcdeint / nnedi は MPVKit の FFmpeg ビルドに含まれていないため
/// （2026-12-13 に Libavfilter-GPL バイナリの文字列で確認）、
/// UI 上は理由付きで無効表示する。代替として estdif を用意した。
enum DeinterlaceMethod: String, CaseIterable, Identifiable {
    case bwdif
    case w3fdif
    case yadif
    case estdif
    case mcdeint
    case nnedi
    case none

    var id: String { rawValue }

    var label: String {
        switch self {
        case .bwdif: return "bwdif"
        case .w3fdif: return "w3fdif"
        case .yadif: return "yadif"
        case .estdif: return "estdif（代替）"
        case .mcdeint: return "mcdeint（ビルド未収録）"
        case .nnedi: return "nnedi（ビルド未収録）"
        case .none: return "解除なし"
        }
    }

    var isAvailable: Bool {
        switch self {
        case .mcdeint, .nnedi: return false
        default: return true
        }
    }

    /// mpv の vf 文字列。fieldRate = true で 60fps 化（send_field 相当）、
    /// false で 30fps（send_frame 相当）。
    func vfString(fieldRate: Bool) -> String {
        switch self {
        case .bwdif:
            return "bwdif=mode=\(fieldRate ? "send_field" : "send_frame")"
        case .yadif:
            return "yadif=mode=\(fieldRate ? "send_field" : "send_frame")"
        case .w3fdif:
            // w3fdif の mode は field/frame 表記（send_ ではない）
            return "w3fdif=mode=\(fieldRate ? "field" : "frame"):filter=complex"
        case .estdif:
            return "estdif=mode=\(fieldRate ? "field" : "frame")"
        case .mcdeint, .nnedi, .none:
            return ""
        }
    }
}

/// アスペクト比モード
enum AspectMode: String, CaseIterable, Identifiable {
    case fit
    case fill
    case ratio16x9
    case ratio4x3

    var id: String { rawValue }

    var label: String {
        switch self {
        case .fit: return "フィット"
        case .fill: return "フィル"
        case .ratio16x9: return "16:9"
        case .ratio4x3: return "4:3"
        }
    }
}

/// アプリ設定（UserDefaults 永続化）。
/// 再生コアには触れず、デフォルト値の保持だけを行う。
@MainActor
final class AppSettings: ObservableObject {
    @Published var defaultMethod: DeinterlaceMethod {
        didSet { defaults.set(defaultMethod.rawValue, forKey: Keys.method) }
    }
    @Published var defaultFieldRate: Bool {
        didSet { defaults.set(defaultFieldRate, forKey: Keys.fieldRate) }
    }
    @Published var resumeEnabled: Bool {
        didSet { defaults.set(resumeEnabled, forKey: Keys.resume) }
    }
    @Published var debugOverlayEnabled: Bool {
        didSet { defaults.set(debugOverlayEnabled, forKey: Keys.debug) }
    }
    /// 同一フォルダ内の次ファイルへ自動遷移するか（連続再生）
    @Published var continuousPlayback: Bool {
        didSet { defaults.set(continuousPlayback, forKey: Keys.continuous) }
    }
    /// SMB接続先HDDのスリープ抑制（定期的な軽いフォルダ参照）
    @Published var smbKeepAliveEnabled: Bool {
        didSet { defaults.set(smbKeepAliveEnabled, forKey: Keys.smbKeepAlive) }
    }

    private let defaults = UserDefaults.standard

    private enum Keys {
        static let method = "settings.defaultMethod"
        static let fieldRate = "settings.defaultFieldRate"
        static let resume = "settings.resumeEnabled"
        static let debug = "settings.debugOverlay"
        static let continuous = "settings.continuousPlayback"
        static let smbKeepAlive = "settings.smbKeepAliveEnabled"
    }

    init() {
        let methodRaw = defaults.string(forKey: Keys.method) ?? DeinterlaceMethod.bwdif.rawValue
        let method = DeinterlaceMethod(rawValue: methodRaw) ?? .bwdif
        // 無効方式が保存されていたら bwdif に戻す
        defaultMethod = method.isAvailable ? method : .bwdif
        defaultFieldRate = defaults.object(forKey: Keys.fieldRate) as? Bool ?? true
        resumeEnabled = defaults.object(forKey: Keys.resume) as? Bool ?? true
        debugOverlayEnabled = defaults.object(forKey: Keys.debug) as? Bool ?? true
        continuousPlayback = defaults.object(forKey: Keys.continuous) as? Bool ?? true
        smbKeepAliveEnabled = defaults.object(forKey: Keys.smbKeepAlive) as? Bool ?? true
    }
}

/// 設定画面
struct SettingsView: View {
    @ObservedObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("インターレース解除（デフォルト）") {
                    Picker("方式", selection: $settings.defaultMethod) {
                        ForEach(DeinterlaceMethod.allCases) { method in
                            Text(method.label)
                                .tag(method)
                                .disabled(!method.isAvailable)
                        }
                    }
                    Toggle("60fps化（フィールドレート）", isOn: $settings.defaultFieldRate)
                    Text("mcdeint / nnedi は MPVKit の FFmpeg ビルドに含まれていないため選択できません。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Section("再生") {
                    Toggle("レジューム再生（続きから再生）", isOn: $settings.resumeEnabled)
                    Toggle("デバッグ表示（vf-fps等）", isOn: $settings.debugOverlayEnabled)
                    Toggle("連続再生（次の動画ファイルへ自動遷移）", isOn: $settings.continuousPlayback)
                }
                Section("SMB") {
                    Toggle("接続先HDDのスリープ抑制", isOn: $settings.smbKeepAliveEnabled)
                    Text("SMBブラウズ中とSMB再生中（一時停止含む）に45秒ごとに軽いフォルダ参照を行い、接続先HDDがスリープに入るのを防ぎます。再生中はmpv自体が読み続けるため、主にブラウズ中・一時停止中が対象です。HDD側のスリープタイマーが45秒より短い場合や、サーバー側キャッシュで参照がディスクに届かない場合は効かないことがあります。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Section {
                    Text("バージョン 0.3.1")
                        .foregroundStyle(.secondary)
                }
            }
            .navigationTitle("設定")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("閉じる") { dismiss() }
                }
            }
        }
        .preferredColorScheme(.dark)
    }
}
