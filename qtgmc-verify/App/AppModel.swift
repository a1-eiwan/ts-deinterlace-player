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
@Published var previewCaption: String = "合成チャート解除結果（960x540）"

private var engine: NNEDIMetalEngine? = nil
    var nnediEngine: NNEDIMetalEngine? { engine }
private var motionEngine: MotionEngine? = nil
private var motionFrames: MotionScene.Frames? = nil

// Session-measured GPU times (ms) so the nnedi benchmark and the
// motion test can show combined totals with each other's latest
// values. Nil until measured; v0.3.0 baselines are shown meanwhile.
private var sessionNNEDIFlatMs: Double? = nil
private var sessionNNEDI20Ms: Double? = nil
private var sessionMotionFullMs: Double? = nil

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
                         mode: NNEDIMetalEngine.Mode,
                         sampleTolerance: Float,
                         checksumTolerance: Double) throws -> GoldenResult {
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
    let ok = maxErr < sampleTolerance
        && abs(checksum - TestPatterns.goldenChecksum) < checksumTolerance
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
            // Naive stays strict (float predictor). Compaction uses
            // half weights + float accumulation (v0.4.0): simulated
            // max error about 0.15 gray levels, mean about 0.01, so
            // its tolerance is 0.25 (half of an 8-bit quantization
            // step) and checksum tolerance 4.0 over 1984 pixels.
            let naiveGolden = try self.checkGolden(
                engine: engine, mode: .naive,
                sampleTolerance: 0.05, checksumTolerance: 1.0)
            let compactGolden = try self.checkGolden(
                engine: engine, mode: .compact,
                sampleTolerance: 0.25, checksumTolerance: 4.0)
            lines.append("GoldenVectors照合 素朴版: "
                + (naiveGolden.ok ? "合格" : "不合格"))
            lines.append("GoldenVectors照合 compaction版: "
                + (compactGolden.ok ? "合格" : "不合格"))
            lines.append(String(format: "サンプル最大誤差 素朴 %.4f（許容 0.05）/ compaction %.4f（許容 0.25、half重み化のため）",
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
            lines.append(String(format: "両モード出力の最大差: %.4f（half重み化の微小差、目安0.2以下）",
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
                self.previewCaption = "合成チャート解除結果（960x540）"
            }
            self.busy = false
        }
    }
}

// MARK: - Benchmark (1920x540 field -> 1920x1080, both modes, two loads)

private func benchmarkLines(engine: NNEDIMetalEngine, label: String,
                            gt: [Float], width: Int, height: Int,
                            baselineCompactMs: Double)
    throws -> (lines: [String], compactAvgMs: Double, passRate: Double) {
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
        lines.append(String(
            format: "最適化前 v0.3.0 compaction %.2f ms → 今回 %.2f ms（%.2f倍）",
            baselineCompactMs, avgByMode[1],
            baselineCompactMs / avgByMode[1]))
    }
    let compactAvg = avgByMode.count == 2 ? avgByMode[1] : 0
    return (lines, compactAvg, passRate)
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
            lines.append("v0.4.0最適化: prescreener共有（4画素グループ）＋"
                + "half重み転置ストリーム＋float累積")
            lines.append("")
            let chart = TestPatterns.chart(width: width, height: height)
            let high = try self.benchmarkLines(
                engine: engine, label: "高周波チャート（通過率 高）:",
                gt: chart, width: width, height: height,
                baselineCompactMs: 20.26)
            lines += high.lines
            lines.append("")
            let smooth = TestPatterns.smoothChart(width: width, height: height)
            let flat = try self.benchmarkLines(
                engine: engine, label: "平坦多めチャート（通過率 低、実写寄り）:",
                gt: smooth, width: width, height: height,
                baselineCompactMs: 4.70)
            lines += flat.lines

            // Combined total with motion compensation. The 20% point
            // is interpolated from the two measured loads; the motion
            // time is this session's measurement when available,
            // otherwise the v0.3.0 baseline (labeled as such).
            let frameBudget = 1000.0 / 59.94
            var est20 = flat.compactAvgMs
            let rateDiff = (high.passRate - flat.passRate) / 100.0
            if rateDiff > 0.01 {
                let slope = (high.compactAvgMs - flat.compactAvgMs) / rateDiff
                let intercept = flat.compactAvgMs
                    - slope * flat.passRate / 100.0
                est20 = intercept + slope * 0.20
            }
            self.sessionNNEDIFlatMs = flat.compactAvgMs
            self.sessionNNEDI20Ms = est20
            let motionMs = self.sessionMotionFullMs ?? 8.97
            let motionSource = self.sessionMotionFullMs != nil
                ? "今回実測" : "v0.3.0実測"
            lines.append("")
            lines.append("動き補償との合計（輝度のみ）:")
            lines.append(String(
                format: "通過率%.1f%%実測 %.2f ms ＋ 動き推定＋補償 %.2f ms（%@）＝ %.2f ms（予算の %.1f%%）",
                flat.passRate, flat.compactAvgMs, motionMs, motionSource,
                flat.compactAvgMs + motionMs,
                100.0 * (flat.compactAvgMs + motionMs) / frameBudget))
            lines.append(String(
                format: "通過率20%%推定 %.2f ms ＋ 動き推定＋補償 %.2f ms（%@）＝ %.2f ms（予算の %.1f%%）",
                est20, motionMs, motionSource,
                est20 + motionMs,
                100.0 * (est20 + motionMs) / frameBudget))
            lines.append("参考 v0.3.0合計: 通過率8.5%で13.67 ms（81.9%）、"
                + "20%推定で18.44 ms（110.5%）")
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


// MARK: - Motion estimation prototype (v0.3.0)

private func motionAccuracy(vectors: [(Int, Int)], sign: Int,
                            frames: MotionScene.Frames,
                            refLabel: [UInt8])
    -> (eligible: Int, exact: Int, meanError: Double) {
    let width = MotionScene.width
    let blocksX = MotionScene.blocksX
    let blocksY = MotionScene.blocksY
    var eligible = 0
    var exact = 0
    var errorSum = 0.0
    for by in 0..<blocksY {
        for bx in 0..<blocksX {
            if bx < 3 || by < 3 || bx >= blocksX - 3 || by >= blocksY - 3 {
                continue
            }
            // Block must be a single layer in the current frame.
            let lab = frames.labelCur[by * 16 * width + bx * 16]
            var uniform = true
            var mean = 0.0
            for py in 0..<16 {
                for px in 0..<16 {
                    let index = (by * 16 + py) * width + bx * 16 + px
                    if frames.labelCur[index] != lab { uniform = false }
                    mean += Double(frames.cur[index])
                }
            }
            if !uniform { continue }
            mean /= 256.0
            var variance = 0.0
            for py in 0..<16 {
                for px in 0..<16 {
                    let index = (by * 16 + py) * width + bx * 16 + px
                    let d = Double(frames.cur[index]) - mean
                    variance += d * d
                }
            }
            // Flat blocks are estimation-ambiguous: excluded.
            if (variance / 256.0).squareRoot() < 12.0 { continue }
            let velocity = MotionScene.velocities[Int(lab)]
            let truthX = velocity.0 * sign
            let truthY = velocity.1 * sign
            // Destination block in the reference frame must be the
            // same layer (not occluded / disoccluded).
            let destX = bx * 16 + truthX
            let destY = by * 16 + truthY
            var destUniform = true
            for py in 0..<16 {
                for px in 0..<16 {
                    let index = (destY + py) * width + destX + px
                    if refLabel[index] != lab { destUniform = false }
                }
            }
            if !destUniform { continue }
            eligible += 1
            let estimated = vectors[by * blocksX + bx]
            let error = abs(estimated.0 - truthX)
                + abs(estimated.1 - truthY)
            errorSum += Double(error)
            if error == 0 { exact += 1 }
        }
    }
    let meanError = eligible > 0 ? errorSum / Double(eligible) : 0
    return (eligible, exact, meanError)
}

private func motionRMSE(_ image: [Float], clean: [Float]) -> Double {
    let width = MotionScene.width
    var se = 0.0
    var n = 0
    for y in 48..<MotionScene.displayHeight - 48 {
        for x in 48..<width - 48 {
            let e = Double(image[y * width + x] - clean[y * width + x])
            se += e * e
            n += 1
        }
    }
    return (se / Double(n)).squareRoot()
}

func runMotionTest() {
    guard !busy else { return }
    busy = true
    logText = "動き推定テスト実行中…（合成素材生成＋推定＋ベンチ）"
    DispatchQueue.global(qos: .userInitiated).async {
        var lines: [String] = []
        var previewImage: UIImage? = nil
        do {
            if self.motionEngine == nil {
                self.motionEngine = try MotionEngine()
            }
            guard let engine = self.motionEngine else {
                throw NNEDIWeightsError.unsupported("motion engine")
            }
            if self.motionFrames == nil {
                self.motionFrames = MotionScene.makeFrames()
            }
            guard let frames = self.motionFrames else {
                throw NNEDIWeightsError.unsupported("motion frames")
            }
            let result = try engine.run(frames: frames)
            let frameBudget = 1000.0 / 59.94

            lines.append("動き推定試作: ブロック16x16、階層探索"
                + "（1/4解像度で±8＝実寸±32px、1/2・等倍で±2精密化）、")
            lines.append("SAD＋予測ベクトルからの距離ペナルティ、"
                + "整数ピクセル精度、輝度のみ")
            lines.append("v0.4.0最適化: halfフレーム＋中心優先探索＋"
                + "SAD早期終了（正確）＋half4行ロード")
            lines.append("合成素材: 背景パン(+6,+2)、円(-10,+4)、"
                + "矩形(+14,-6) px/フレーム、ノイズσ≈8")
            lines.append("真値比較の対象: 単一レイヤー・標準偏差12以上・"
                + "参照側でも同レイヤー（遮蔽なし）・端3ブロックを除く")
            let accPrev = self.motionAccuracy(
                vectors: result.vecPrev, sign: -1, frames: frames,
                refLabel: frames.labelPrev)
            let accNext = self.motionAccuracy(
                vectors: result.vecNext, sign: 1, frames: frames,
                refLabel: frames.labelNext)
            for entry in [("前フレーム方向", accPrev),
                          ("後フレーム方向", accNext)] {
                let acc = entry.1
                let rate = acc.eligible > 0
                    ? 100.0 * Double(acc.exact) / Double(acc.eligible) : 0
                lines.append(String(
                    format: "%@: 対象%dブロック中 完全一致 %.1f%%、平均誤差 %.2f px（マンハッタン）",
                    entry.0, acc.eligible, rate, acc.meanError))
            }
            lines.append("")
            lines.append("時間方向平均（重み[1,2,1]/4、正解=ノイズなし現フレーム）:")
            lines.append(String(format: "RMSE 現フレーム単体 %.2f",
                                self.motionRMSE(frames.cur,
                                                clean: frames.cleanCur)))
            lines.append(String(format: "RMSE 補償なし平均 %.2f",
                                self.motionRMSE(result.simpleAverage,
                                                clean: frames.cleanCur)))
            lines.append(String(
                format: "RMSE 動き補償平均 %.2f（SAD信頼度重み付き）",
                self.motionRMSE(result.mcAverage, clean: frames.cleanCur)))

            // Benchmarks: estimation only, then estimation + warp.
            let estTimes = try engine.benchmark(
                frames: frames, includeWarp: false,
                warmup: 3, iterations: 20)
            let fullTimes = try engine.benchmark(
                frames: frames, includeWarp: true,
                warmup: 3, iterations: 20)
            func stats(_ times: [Double]) -> (Double, Double) {
                let ms = times.map { $0 * 1000.0 }
                return (ms.reduce(0, +) / Double(ms.count), ms.min() ?? 0)
            }
            let est = stats(estTimes)
            let full = stats(fullTimes)
            lines.append("")
            lines.append("GPU時間 1920x1080相当・輝度のみ、20回平均"
                + "（予算16.68ms）:")
            lines.append(String(
                format: "動き推定のみ（両方向）平均 %.2f ms / 最小 %.2f ms（予算の %.1f%%）",
                est.0, est.1, 100.0 * est.0 / frameBudget))
            lines.append(String(
                format: "推定＋補償平均まで 平均 %.2f ms / 最小 %.2f ms（予算の %.1f%%）",
                full.0, full.1, 100.0 * full.0 / frameBudget))
            lines.append(String(
                format: "最適化前 v0.3.0 推定のみ9.18 ms / 推定＋補償8.97 ms → 今回 %.2f ms（%.2f倍）",
                full.0, 8.97 / full.0))
            self.sessionMotionFullMs = full.0
            let nnediFlat = self.sessionNNEDIFlatMs ?? 4.70
            let nnedi20 = self.sessionNNEDI20Ms ?? 9.47
            let nnediSource = self.sessionNNEDIFlatMs != nil
                ? "今回実測" : "v0.3.0実測/推定"
            lines.append("nnedi compaction版との合計（輝度のみ、nnediは"
                + nnediSource + "）:")
            lines.append(String(
                format: "通過率8.5%%相当 %.2f msと合計 %.2f ms（予算の %.1f%%）",
                nnediFlat, full.0 + nnediFlat,
                100.0 * (full.0 + nnediFlat) / frameBudget))
            lines.append(String(
                format: "通過率20%%推定 %.2f msと合計 %.2f ms（予算の %.1f%%）",
                nnedi20, full.0 + nnedi20,
                100.0 * (full.0 + nnedi20) / frameBudget))
            lines.append("参考 v0.3.0合計: 通過率8.5%で13.67 ms（81.9%）、"
                + "20%推定で18.44 ms（110.5%）")
            lines.append("注: 実写素材での推定品質・色差・遮蔽処理は未検証。"
                + "推定は前後両方向分を含む")

            // Preview: MC average downsampled by 2.
            let previewWidth = MotionScene.width / 2
            let previewHeight = MotionScene.displayHeight / 2
            var small = [Float](repeating: 0,
                                count: previewWidth * previewHeight)
            for y in 0..<previewHeight {
                for x in 0..<previewWidth {
                    small[y * previewWidth + x] =
                        result.mcAverage[(2 * y) * MotionScene.width + 2 * x]
                }
            }
            previewImage = AppModel.makeImage(small, width: previewWidth,
                                              height: previewHeight)
        } catch {
            lines.append("エラー: \(error)")
        }
        let text = lines.joined(separator: "\n")
        DispatchQueue.main.async {
            self.logText = text
            if let previewImage = previewImage {
                self.preview = previewImage
                self.previewCaption = "動き補償平均の結果（960x540）"
            }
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
