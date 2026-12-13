import SwiftUI
import UIKit
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var model = AppModel()
    @State private var showingPicker = false
    @State private var showingPipeline = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("QTGMC検証 v0.6.0")
                    .font(.title2)
                    .fontWeight(.bold)
                Text("nnedi3（n32/s32x4/qual1/pscrn2、輝度のみ）のMetal実装の"
                    + "正しさ確認とGPU時間実測用。素朴な1カーネル版と"
                    + "2パスcompaction版の比較、動き推定"
                    + "（階層ブロックマッチング）、連続再生パイプライン"
                    + "（合成素材／実TSデコード）も測れます。")
                    .font(.footnote)
                    .foregroundColor(.secondary)

                Text(model.weightsStatus)
                    .font(.system(.body, design: .monospaced))

                HStack(spacing: 12) {
                    Button("重みをダウンロード") {
                        model.downloadWeights()
                    }
                    .disabled(model.busy)
                    Button("ファイルから選ぶ") {
                        showingPicker = true
                    }
                    .disabled(model.busy)
                }

                HStack(spacing: 12) {
                    Button("照合＋合成画像テスト") {
                        model.runVerification()
                    }
                    .disabled(model.busy || !model.weightsReady)
                    Button("1080i相当ベンチ") {
                        model.runBenchmark()
                    }
                    .disabled(model.busy || !model.weightsReady)
                }

                HStack(spacing: 12) {
                    Button("動き推定テスト") {
                        model.runMotionTest()
                    }
                    .disabled(model.busy)
                    Text("（重み不要）")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }

                HStack(spacing: 12) {
                    Button("連続再生パイプライン") {
                        showingPipeline = true
                    }
                    .disabled(model.busy || !model.weightsReady)
                    Text("（要・重み）")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }

                if model.busy {
                    ProgressView()
                }

                Text(model.logText)
                    .font(.system(.footnote, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)

                if let preview = model.preview {
                    Text(model.previewCaption)
                        .font(.footnote)
                        .foregroundColor(.secondary)
                    Image(uiImage: preview)
                        .resizable()
                        .interpolation(.none)
                        .aspectRatio(contentMode: .fit)
                        .frame(maxWidth: .infinity)
                }
            }
            .padding()
        }
        .sheet(isPresented: $showingPipeline) {
            if let engine = model.nnediEngine {
                PipelineView(engine: engine)
            }
        }
        .fileImporter(isPresented: $showingPicker,
                      allowedContentTypes: [UTType.data],
                      allowsMultipleSelection: false) { result in
            switch result {
            case .success(let urls):
                if let url = urls.first {
                    model.importWeights(from: url)
                }
            case .failure(let error):
                model.logText = "ファイル選択エラー: \(error)"
            }
        }
    }
}
