import Foundation
import Combine
import CryptoKit
import UIKit

/// State and actions for the QTGMC verification app.
///
/// The nnedi3 weights file is NOT bundled (license unclear). It is
/// downloaded from the official location or picked from local files,
/// verified by size + SHA-256, then stored in the app sandbox.
final class AppModel: ObservableObject {
@Published var weightsStatus: String = "重み: 未取得"
@Published var weightsReady: Bool = false
@Published var busy: Bool = false
@Published var logText: String = "まだ実行していません"
@Published var preview: UIImage? = nil

private var engine: NNEDIMetalEngine? = nil

static let weightsURLString =
"https://github.com/dubhater/vapoursynth-nnedi3/raw/master/src/nnedi3_weights.bin"
static let expectedBytes = 13_574_928
static let expectedSHA256 =
"27f382430435bb7613deb1c52f3c79c300c9869812cfe29079432a9c82251d42"

init() {
loadStoredWeightsIfPresent()
}

private func storedWeightsURL() -> URL {
let docs = FileManager.default.urls(for: .documentDirectory,
in: .userDomainMask)[0]
return docs.appendingPathComponent("nnedi3_weights.bin")
}

static func sha256Hex(_ data: Data) -> String {
let digest = SHA256.hash(data: data)
var hex = ""
for byte in digest {
hex += String(format: "%02x", byte)
}
return hex
}

/// Returns nil when valid, otherwise an error message.
static func verifyWeights(_ data: Data) -> String? {
if data.count != expectedBytes {
return "サイズ不一致: \(data.count) バイト（期待 \(expectedBytes)）"
}
let hash = sha256Hex(data)
if hash != expectedSHA256 {
return "SHA-256 不一致: \(hash)"
}
return nil
}

private func loadStoredWeightsIfPresent() {
let url = storedWeightsURL()
guard FileManager.default.fileExists(atPath: url.path) else { return }
do {
let data = try Data(contentsOf: url)
if let problem = Self.verifyWeights(data) {
weightsStatus = "重み: 保存済みファイルが検証NG（\(problem)）"
return
}
try installEngine(data: data)
weightsStatus = "重み: 取得済み・検証OK（保存済みを再利用）"
weightsReady = true
} catch {
weightsStatus = "重み: 読み込み失敗 \(error)"
}
}

private func installEngine(data: Data) throws {
let weights = try NNEDIWeights(data: data, config: NNEDIConfig())
engine = try NNEDIMetalEngine(weights: weights)
}

private func acceptWeights(data: Data, source: String) {
if let problem = Self.verifyWeights(data) {
weightsStatus = "重み: 検証NG（\(problem)）"
busy = false
return
}
do {
try data.write(to: storedWeightsURL(), options: .atomic)
try installEngine(data: data)
weightsStatus = "重み: 取得済み・検証OK（\(source)）"
weightsReady = true
} catch {
weightsStatus = "重み: 保存/初期化失敗 \(error)"
}
busy = false
}

func downloadWeights() {
guard !busy else { return }
busy = true
weightsStatus = "重み: ダウンロード中…"
guard let url = URL(string: Self.weightsURLString) else {
weightsStatus = "重み: URL不正"
busy = false
return
}
let task = URLSession.shared.dataTask(with: url) { data, response, error in
DispatchQueue.main.async {
if let error = error {
self.weightsStatus = "重み: ダウンロード失敗 \(error.localizedDescription)"
self.busy = false
return
}
guard let data = data else {
self.weightsStatus = "重み: ダウンロード失敗（データなし）"
self.busy = false
return
}
self.acceptWeights(data: data, source: "ダウンロード")
}
}
task.resume()
}

func importWeights(from url: URL) {
guard !busy else { return }
busy = true
weightsStatus = "重み: ファイル読み込み中…"
DispatchQueue.global(qos: .userInitiated).async {
let scoped = url.startAccessingSecurityScopedResource()
var data: Data? = nil
var failure: String? = nil
do {
data = try Data(contentsOf: url)
} catch {
failure = "\(error)"
}
if scoped { url.stopAccessingSecurityScopedResource() }
DispatchQueue.main.async {
if let data = data {
self.acceptWeights(data: data, source: "ファイル選択")
} else {
self.weightsStatus = "重み: 読み込み失敗 \(failure ?? "不明")"
self.busy = false
}
}
}
}

// MARK: - Verification run (golden vectors + synthetic chart, both modes)

private struct GoldenResult {
    var ok: Bool
    var maxErr: Float
    var checksum: Double
    var predictorCount: Int
}

private func checkGolden(engine: NNEDIMetalEngine,
                         mode: NNEDIMetalEngine.Mode) throws -> GoldenResult {
    let golden = TestPatterns.goldenField()
    let g = try engine.deinterlace(field: golden, width: 64,
                                   fieldHeight: 32, mode: mode)
    var maxErr: Float = 0
    for i in 0..<8 {
        let x = i * 8
        let e1 = abs(g.output[1 * 64 + x] - TestPatterns.goldenLine1[i])
        let e31 = abs(g.output[31 * 64 + x] - TestPatterns.goldenLine31[i])
        maxErr = max(maxErr, max(e1, e31))
    }
    var checksum = 0.0
    for r in 0..<31 {
        let y = 2 * r + 1
        for x in 0..<64 {
            checksum += Double(g.output[y * 64 + x])
        }
    }
    let ok = maxErr < 0.05
        && abs(checksum - TestPatterns.goldenChecksum) < 1.0
    return GoldenResult(ok: ok, maxErr: maxErr, checksum: checksum,
                        predictorCount: g.predictorCount)
}

func runVerification() {
    guard !busy, let engine = engine else { return }
    busy = true
    logText = "照合・合成画像テスト実行中…（素朴版とcompaction版）"
    DispatchQueue.global(qos: .userInitiated).async {
        var lines: [String] = []
        var previewImage: UIImage? = nil
        do {
            // 1) Golden vectors (64x32 field), both modes.
            let golden = TestPatterns.goldenField()
            let counts = TestPatterns.prescreenerCounts(
                field: golden, width: 64, fieldHeight: 32,
                packed: engine.prescreenerPacked)
            let naiveGolden = try self.checkGolden(engine: engine, mode: .naive)
            let compactGolden = try self.checkGolden(engine: engine, mode: .compact)
            lines.append("GoldenVectors照合 素朴版: "
                + (naiveGolden.ok ? "合格" : "不合格"))
            lines.append("GoldenVectors照合 compaction版: "
                + (compactGolden.ok ? "合格" : "不合格"))
            lines.append(String(format: "サンプル最大誤差 素朴 %.4f / compaction %.4f（許容 0.05）",
                                Double(naiveGolden.maxErr),
                                Double(compactGolden.maxErr)))
            lines.append(String(format: "チェックサム 素朴 %.3f / compaction %.3f（期待 %.3f）",
                                naiveGolden.checksum, compactGolden.checksum,
                                TestPatterns.goldenChecksum))
            lines.append("判定数 cubic \(counts.0) / predictor \(counts.1)"
                + "（期待 \(TestPatterns.goldenCubicCount)/\(TestPatterns.goldenPredictorCount)）")
            lines.append("compactionリスト件数: \(compactGolden.predictorCount)"
                + "（全欠落画素 2048 中、最終ライン含む）")

            // 2) Synthetic chart 960x540, top field -> deinterlace, both modes.
            let width = 960
            let height = 540
            let gt = TestPatterns.chart(width: width, height: height)
            let field = TestPatterns.topField(of: gt, width: width, height: height)
            let fieldHeight = height / 2
            let naiveResult = try engine.deinterlace(
                field: field, width: width, fieldHeight: fieldHeight, mode: .naive)
            let compactResult = try engine.deinterlace(
                field: field, width: width, fieldHeight: fieldHeight, mode: .compact)
            func rmseOf(_ output: [Float]) -> Double {
                var se = 0.0
                var n = 0
                for r in 0..<(fieldHeight - 1) {
                    let y = 2 * r + 1
                    for x in 20..<(width - 20) {
                        let e = Double(output[y * width + x] - gt[y * width + x])
                        se += e * e
                        n += 1
                    }
                }
                return (se / Double(n)).squareRoot()
            }
            var maxDiff: Float = 0
            for i in 0..<naiveResult.output.count {
                let d = abs(naiveResult.output[i] - compactResult.output[i])
                if d > maxDiff { maxDiff = d }
            }
            let chartCounts = TestPatterns.prescreenerCounts(
                field: field, width: width, fieldHeight: fieldHeight,
                packed: engine.prescreenerPacked)
            let total = chartCounts.0 + chartCounts.1
            let passRate = total > 0
                ? 100.0 * Double(chartCounts.1) / Double(total) : 0
            lines.append("")
            lines.append("合成チャート 960x540:")
            lines.append(String(format: "RMSE（欠落ライン）素朴 %.3f / compaction %.3f",
                                rmseOf(naiveResult.output),
                                rmseOf(compactResult.output)))
            lines.append(String(format: "両モード出力の最大差: %.4f（0なら完全一致）",
                                Double(maxDiff)))
            lines.append(String(format: "prescreener通過率: %.1f%%（predictor %d / 全 %d）",
                                passRate, chartCounts.1, total))
            lines.append(String(format: "GPU時間 素朴 %.2f ms / compaction %.2f ms（960x270フィールド）",
                                naiveResult.gpuSeconds * 1000.0,
                                compactResult.gpuSeconds * 1000.0))
            previewImage = AppModel.makeImage(compactResult.output,
                                              width: width, height: height)
        } catch {
            lines.append("エラー: \(error)")
        }
        let text = lines.joined(separator: "\n")
        DispatchQueue.main.async {
            self.logText = text
            if let previewImage = previewImage {
                self.preview = previewImage
            }
            self.busy = false
        }
    }
}

// MARK: - Benchmark (1920x540 field -> 1920x1080, both modes, two loads)

private func benchmarkLines(engine: NNEDIMetalEngine, label: String,
                            gt: [Float], width: Int, height: Int) throws -> [String] {
    let field = TestPatterns.topField(of: gt, width: width, height: height)
    let fieldHeight = height / 2
    let counts = TestPatterns.prescreenerCounts(
        field: field, width: width, fieldHeight: fieldHeight,
        packed: engine.prescreenerPacked)
    let total = counts.0 + counts.1
    let passRate = total > 0
        ? 100.0 * Double(counts.1) / Double(total) : 0
    let frameBudget = 1000.0 / 59.94
    var lines: [String] = []
    lines.append(label)
    lines.append(String(format: "prescreener通過率: %.1f%%", passRate))
    var avgByMode: [Double] = []
    let modes: [(String, NNEDIMetalEngine.Mode)] = [
        ("素朴版      ", .naive),
        ("compaction版", .compact)
    ]
    for entry in modes {
        let times = try engine.benchmark(
            field: field, width: width, fieldHeight: fieldHeight,
            mode: entry.1, warmup: 3, iterations: 20)
        let ms = times.map { $0 * 1000.0 }
        let avg = ms.reduce(0, +) / Double(ms.count)
        let minMs = ms.min() ?? 0
        avgByMode.append(avg)
        lines.append(entry.0 + String(format: " 平均 %.2f ms / 最小 %.2f ms（予算の %.1f%% / %.1f%%）",
                            avg, minMs,
                            100.0 * avg / frameBudget,
                            100.0 * minMs / frameBudget))
    }
    if avgByMode.count == 2 && avgByMode[1] > 0 {
        lines.append(String(format: "compactionによる高速化: %.2f倍",
                            avgByMode[0] / avgByMode[1]))
    }
    return lines
}

func runBenchmark() {
    guard !busy, let engine = engine else { return }
    busy = true
    logText = "1080i相当ベンチマーク実行中…（1920x540フィールド、輝度のみ、両モード×2負荷）"
    DispatchQueue.global(qos: .userInitiated).async {
        var lines: [String] = []
        do {
            let width = 1920
            let height = 1080
            lines.append("1080i相当ベンチ 1920x540→1920x1080、輝度のみ、20回平均")
            lines.append("59.94fps予算: 16.68 ms（色差プレーン分は別途必要）")
            lines.append("")
            let chart = TestPatterns.chart(width: width, height: height)
            lines += try self.benchmarkLines(
                engine: engine, label: "高周波チャート（通過率 高）:",
                gt: chart, width: width, height: height)
            lines.append("")
            let smooth = TestPatterns.smoothChart(width: width, height: height)
            lines += try self.benchmarkLines(
                engine: engine, label: "平坦多めチャート（通過率 低、実写寄り）:",
                gt: smooth, width: width, height: height)
        } catch {
            lines.append("エラー: \(error)")
        }
        let text = lines.joined(separator: "\n")
        DispatchQueue.main.async {
            self.logText = text
            self.busy = false
        }
    }
}

static func makeImage(_ pixels: [Float], width: Int, height: Int) -> UIImage? {
var bytes = [UInt8](repeating: 0, count: width * height * 4)
for i in 0..<(width * height) {
let v = UInt8(min(255, max(0, pixels[i])))
bytes[i * 4] = v
bytes[i * 4 + 1] = v
bytes[i * 4 + 2] = v
bytes[i * 4 + 3] = 255
}
guard let provider = CGDataProvider(data: Data(bytes) as CFData),
let cg = CGImage(width: width, height: height, bitsPerComponent: 8,
bitsPerPixel: 32, bytesPerRow: width * 4,
space: CGColorSpaceCreateDeviceRGB(),
bitmapInfo: CGBitmapInfo(rawValue:
CGImageAlphaInfo.premultipliedLast.rawValue),
provider: provider, decode: nil,
shouldInterpolate: false, intent: .defaultIntent)
else { return nil }
return UIImage(cgImage: cg)
}
}
