import Foundation

/// ファイルごとの再生位置（レジューム）保存。
/// キーは認証情報を含まない識別子（ローカルはパス、SMBは host/share/path）。
/// UserDefaults に JSON で保持する。再生コアには一切触れない。
enum ResumeStore {
    private static let key = "resume.positions"
    private static let maxEntries = 200

    private static func load() -> [String: Double] {
        guard let data = UserDefaults.standard.data(forKey: key),
              let dict = try? JSONDecoder().decode([String: Double].self, from: data)
        else { return [:] }
        return dict
    }

    private static func store(_ dict: [String: Double]) {
        if let data = try? JSONEncoder().encode(dict) {
            UserDefaults.standard.set(data, forKey: key)
        }
    }

    static func position(for identity: String) -> Double? {
        load()[identity]
    }

    static func save(_ seconds: Double, for identity: String) {
        guard seconds.isFinite, seconds >= 0 else { return }
        var dict = load()
        // 終端付近や冒頭は「見終わった/最初から」として消す
        if seconds < 10 {
            dict.removeValue(forKey: identity)
        } else {
            dict[identity] = seconds
        }
        if dict.count > maxEntries {
            // 古いものから間引く簡易策（順序は保証しないが上限は守る）
            for k in dict.keys.prefix(dict.count - maxEntries) {
                dict.removeValue(forKey: k)
            }
        }
        store(dict)
    }

    static func clear(for identity: String) {
        var dict = load()
        dict.removeValue(forKey: identity)
        store(dict)
    }
}
