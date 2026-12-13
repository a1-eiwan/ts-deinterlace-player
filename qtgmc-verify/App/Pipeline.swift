import Foundation
import Metal
import MetalKit
import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Continuous playback pipeline prototype (v0.5.0).
///
/// Synthetic interlaced source generated on the GPU (one 1920x540
/// field per frame, top-field first), then per mode:
///  - none:    field rows doubled (no deinterlacing)
///  - nnedi:   nnedi compaction bob to 1920x1080
///  - nnediMC: nnedi bob + motion estimation both directions +
///             motion-compensated temporal average [1,2,1]/4
///             (1 frame of latency: output is the previous bobbed
///             frame smoothed with its neighbours)
/// Display via MTKView at 60 fps pacing (59.94 approximated by the
/// display link; the GPU budget reference stays 16.68 ms).
///
/// Purpose: measure what single-shot benchmarks cannot show --
/// frame supply / pacing, dropped frames, sustained GPU time and
/// thermal state over minutes of continuous playback.
/// Generation runs in its own command buffer and is reported
/// separately, so the nnedi / motion numbers stay comparable with
/// the v0.4.0 benchmarks (nnedi includes the float->half convert
/// for the motion stage, which is small).
enum PipelineMode: String, CaseIterable, Identifiable {
    case none = "解除なし"
    case nnedi = "nnediのみ"
    case nnediMC = "nnedi＋動き補償"
    var id: String { rawValue }
}

/// Field source for the pipeline (v0.6.0). The synthetic GPU scene
/// stays for comparison; the TS sources decode real MPEG-TS with
/// libavcodec (see TSDecoder.swift) and feed decoded luma fields
/// into the same nnedi -> motion-compensation pipeline. Bundled
/// synthetic TS files (MPEG-2 and H.264 MBAFF, both 1920x1080i
/// top-field-first) let the decode path be checked with no file;
/// the document picker accepts a real recording so the prescreener
/// pass rate and decode cost can be measured on real material.
enum PipelineSource: String, CaseIterable, Identifiable {
    case synthetic = "合成生成"
    case bundledMPEG2 = "内蔵MPEG2"
    case bundledH264 = "内蔵H264"
    case file = "ファイル"
    var id: String { rawValue }
}

final class PipelineRenderer: NSObject, MTKViewDelegate, ObservableObject {
    static let width = 1920
    static let fieldHeight = 540
    static let frameHeight = 1080
    static let paddedHeight = 1088

    @Published var statsText = "停止中"
    @Published var running = false
    @Published var mode: PipelineMode = .nnediMC {
        didSet { ringCount = 0 }
    }
    @Published var source: PipelineSource = .synthetic
    @Published var fileName: String = "（未選択）"

    private let engine: NNEDIMetalEngine
    // Internal (not private) so PipelineMetalView can hand the SAME
    // device to MTKView; a separately created device could mismatch
    // the queue / buffers used for rendering.
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let genPipeline: MTLComputePipelineState
    private let extractPipeline: MTLComputePipelineState
    private let expandPipeline: MTLComputePipelineState
    private let convertPipeline: MTLComputePipelineState
    private let downsamplePipeline: MTLComputePipelineState
    private let estimatePipeline: MTLComputePipelineState
    private let warpPipeline: MTLComputePipelineState
    private let renderPipeline: MTLRenderPipelineState

    private let fieldBuffer: MTLBuffer
    private let bobbedBuffer: MTLBuffer
    private let expandedBuffer: MTLBuffer
    // Rotating compaction scratch sets (v0.6.0): the pass-rate
    // counter is snapshotted per frame and read back in the
    // completion handler, so sets must not be reused immediately.
    private var compactSets: [NNEDIMetalEngine.CompactBuffers] = []
    private var passSnapshots: [MTLBuffer] = []
    // Rotating uint8 staging for decoded luma frames (CPU-written,
    // GPU-read; rotation matches the in-flight limit).
    private var stagingBuffers: [MTLBuffer] = []
    // Ring of bobbed frames as half 1920x1088 plus pyramid levels.
    // ringLevels[slot][level], level 0 is the frame itself.
    private var ringLevels: [[MTLBuffer]] = []
    private var vecLevels: [[MTLBuffer]] = [] // [direction][level]
    private var sadLevels: [[MTLBuffer]] = []
    private let dummyParent: MTLBuffer
    private let outMC: MTLBuffer
    private let outSimple: MTLBuffer

    private var displayBuffer: MTLBuffer
    private var displayHeight = PipelineRenderer.frameHeight
    private var fieldIndex = 0
    private var ringCount = 0
    private let inFlight = DispatchSemaphore(value: 3)

    // Statistics (guarded by statsLock; completion handlers append).
    private let statsLock = NSLock()
    private var genTimes: [Double] = []
    private var nnediTimes: [Double] = []
    private var motionTimes: [Double] = []
    private var startTime: TimeInterval = 0
    private var lastDrawTime: TimeInterval = 0
    private var frameCount = 0
    private var droppedCount = 0
    private var recentDrawTimes: [TimeInterval] = []
    // Diagnostics (v0.5.1 black-screen fix): draw() call count and
    // in-flight semaphore wait failures, shown in the stats text so a
    // stalled pipeline is visible immediately.
    private var drawCount = 0
    private var waitFailCount = 0
    // v0.6.0 TS decode statistics (guarded by statsLock).
    private var decodeTimes: [Double] = []
    private var passRates: [Double] = []
    private var underrunCount = 0
    private var loopCount = 0
    private var sourceInfoText = ""

    // TS producer state. A background queue decodes ahead into a
    // bounded frame queue; draw() consumes one field per vsync
    // (two fields per decoded frame, field order from metadata).
    private let producerQueue = DispatchQueue(
        label: "qtgmc.tsdecode", qos: .userInitiated)
    private let frameCondition = NSCondition()
    private var frameQueue: [TSDecodedFrame] = []
    private var producerGeneration = 0
    private var fileURL: URL?
    private var fileAccessHeld = false
    private var currentFrame: TSDecodedFrame?
    private var nextParity: Int? // parity of the pending second field
    private var topFieldFirst = true

    struct PipelineParams {
        var width: UInt32
        var fieldHeight: UInt32
        var frameIndex: UInt32
        var parity: UInt32
    }

    struct RenderParams {
        var width: UInt32
        var height: UInt32
        var uvScale: SIMD2<Float>
        var uvOffset: SIMD2<Float>
    }

    struct ExtractParams {
        var srcWidth: UInt32
        var srcHeight: UInt32
        var parity: UInt32
        var dstWidth: UInt32
        var dstFieldHeight: UInt32
    }

    init(engine: NNEDIMetalEngine) throws {
        self.engine = engine
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw NNEDIWeightsError.unsupported("Metal device unavailable")
        }
        self.device = device
        self.queue = queue
        let library = try device.makeDefaultLibrary(bundle: .main)
        func compute(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw NNEDIWeightsError.unsupported("function \(name)")
            }
            return try device.makeComputePipelineState(function: fn)
        }
        genPipeline = try compute("pipelineGenField")
        extractPipeline = try compute("pipelineExtractField")
        expandPipeline = try compute("pipelineExpandField")
        convertPipeline = try compute("pipelineFloatToHalfPad")
        downsamplePipeline = try compute("motionDownsample2x")
        estimatePipeline = try compute("motionEstimate")
        warpPipeline = try compute("motionWarpAverage")
        guard let vertexFn = library.makeFunction(name: "pipelineVertex"),
              let fragmentFn = library.makeFunction(name: "pipelineFragment")
        else {
            throw NNEDIWeightsError.unsupported("render functions")
        }
        let renderDesc = MTLRenderPipelineDescriptor()
        renderDesc.vertexFunction = vertexFn
        renderDesc.fragmentFunction = fragmentFn
        renderDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        renderPipeline = try device.makeRenderPipelineState(
            descriptor: renderDesc)

        func makeBuffer(_ bytes: Int) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(
                length: bytes, options: .storageModeShared) else {
                throw NNEDIWeightsError.unsupported("pipeline buffer")
            }
            return buffer
        }
        let w = PipelineRenderer.width
        let floatSize = MemoryLayout<Float>.stride
        let halfSize = MemoryLayout<Float16>.stride
        fieldBuffer = try makeBuffer(w * PipelineRenderer.fieldHeight
                                     * floatSize)
        bobbedBuffer = try makeBuffer(w * PipelineRenderer.frameHeight
                                      * floatSize)
        expandedBuffer = try makeBuffer(w * PipelineRenderer.frameHeight
                                        * floatSize)
        displayBuffer = expandedBuffer
        for _ in 0..<4 {
            compactSets.append(try engine.makeCompactBuffers(
                width: w, fieldHeight: PipelineRenderer.fieldHeight))
            passSnapshots.append(try makeBuffer(
                MemoryLayout<UInt32>.stride))
        }
        for _ in 0..<3 {
            stagingBuffers.append(try makeBuffer(
                w * PipelineRenderer.frameHeight))
        }
        for _ in 0..<3 {
            var levels: [MTLBuffer] = []
            for level in 0..<3 {
                let lw = w >> level
                let lh = PipelineRenderer.paddedHeight >> level
                levels.append(try makeBuffer(lw * lh * halfSize))
            }
            ringLevels.append(levels)
        }
        for _ in 0..<2 {
            var vecs: [MTLBuffer] = []
            var sads: [MTLBuffer] = []
            for level in 0..<3 {
                let blocks = (w >> level) / 16
                    * (PipelineRenderer.paddedHeight >> level) / 16
                vecs.append(try makeBuffer(
                    blocks * MemoryLayout<UInt32>.stride))
                sads.append(try makeBuffer(blocks * floatSize))
            }
            vecLevels.append(vecs)
            sadLevels.append(sads)
        }
        dummyParent = try makeBuffer(MemoryLayout<UInt32>.stride)
        outMC = try makeBuffer(w * PipelineRenderer.paddedHeight * floatSize)
        outSimple = try makeBuffer(w * PipelineRenderer.paddedHeight
                                   * floatSize)
        super.init()
    }

    func resetStats() {
        statsLock.lock()
        genTimes = []
        nnediTimes = []
        motionTimes = []
        decodeTimes = []
        passRates = []
        frameCount = 0
        droppedCount = 0
        underrunCount = 0
        loopCount = 0
        recentDrawTimes = []
        drawCount = 0
        waitFailCount = 0
        startTime = CACurrentMediaTime()
        lastDrawTime = 0
        statsLock.unlock()
    }

    /// Start/stop entry point used by the view. Updates the stats
    /// text immediately so the screen never sits on the initial
    /// "停止中" after pressing 再生開始 (v0.5.1).
    func setRunning(_ newValue: Bool) {
        if newValue && !running {
            resetStats()
            statsText = "再生開始…（draw待ち）"
            if source != .synthetic {
                startProducer()
            }
        }
        running = newValue
        if !newValue {
            stopProducer()
            updateStatsText()
        }
    }

    /// Source picker entry point. Restarts the TS producer when
    /// already running so the switch takes effect immediately.
    func setSource(_ newSource: PipelineSource) {
        source = newSource
        ringCount = 0
        currentFrame = nil
        nextParity = nil
        frameCondition.lock()
        frameQueue = []
        frameCondition.broadcast()
        frameCondition.unlock()
        if running {
            if newSource == .synthetic {
                stopProducer()
            } else {
                startProducer()
            }
        }
    }

    /// Document-picker entry point for a real TS recording. The
    /// security-scoped access is held while the file is selected.
    func setFileURL(_ url: URL) {
        if fileAccessHeld, let old = fileURL {
            old.stopAccessingSecurityScopedResource()
            fileAccessHeld = false
        }
        fileURL = url
        fileAccessHeld = url.startAccessingSecurityScopedResource()
        fileName = url.lastPathComponent
        setSource(.file)
    }

    private func tsPathForSource() -> String? {
        switch source {
        case .synthetic:
            return nil
        case .bundledMPEG2:
            return Bundle.main.url(forResource: "synth_mpeg2",
                                   withExtension: "ts")?.path
        case .bundledH264:
            return Bundle.main.url(forResource: "synth_h264",
                                   withExtension: "ts")?.path
        case .file:
            return fileURL?.path
        }
    }

    private func setSourceInfo(_ text: String) {
        statsLock.lock()
        sourceInfoText = text
        statsLock.unlock()
        DispatchQueue.main.async { [weak self] in
            self?.updateStatsText()
        }
    }

    private func startProducer() {
        stopProducer()
        guard let path = tsPathForSource() else {
            setSourceInfo("素材: ファイル未選択")
            return
        }
        frameCondition.lock()
        producerGeneration += 1
        let generation = producerGeneration
        frameQueue = []
        frameCondition.unlock()
        currentFrame = nil
        nextParity = nil
        setSourceInfo("素材: デコード開始…")
        producerQueue.async { [weak self] in
            self?.producerLoop(path: path, generation: generation)
        }
    }

    private func stopProducer() {
        frameCondition.lock()
        producerGeneration += 1
        frameQueue = []
        frameCondition.broadcast()
        frameCondition.unlock()
    }

    private func producerIsCurrent(_ generation: Int) -> Bool {
        frameCondition.lock()
        let current = generation == producerGeneration
        frameCondition.unlock()
        return current
    }

    /// Decode-ahead loop. Loops the file at EOF (reopen) so a short
    /// bundled clip or a short recording can run for minutes.
    private func producerLoop(path: String, generation: Int) {
        while producerIsCurrent(generation) {
            let decoder = TSDecoder(path: path)
            do {
                try decoder.open()
            } catch {
                setSourceInfo("素材: デコード開始失敗 \(error)")
                return
            }
            if let info = decoder.info {
                DispatchQueue.main.async { [weak self] in
                    self?.topFieldFirst = info.topFieldFirst
                }
                setSourceInfo("素材: \(info.summary)（SWデコード）")
            }
            var reachedEOF = false
            while producerIsCurrent(generation) {
                // Wait while the queue is full.
                frameCondition.lock()
                while frameQueue.count >= 12
                        && generation == producerGeneration {
                    frameCondition.wait()
                }
                let stillCurrent = generation == producerGeneration
                frameCondition.unlock()
                if !stillCurrent {
                    break
                }
                guard let decoded = decoder.nextFrame() else {
                    if let fatal = decoder.fatalError {
                        setSourceInfo("素材: デコード失敗 \(fatal)")
                        decoder.close()
                        return
                    }
                    reachedEOF = true
                    break
                }
                statsLock.lock()
                record(&decodeTimes, decoded.decodeMs / 1000.0)
                statsLock.unlock()
                frameCondition.lock()
                frameQueue.append(decoded.frame)
                frameCondition.unlock()
            }
            decoder.close()
            if reachedEOF && producerIsCurrent(generation) {
                statsLock.lock()
                loopCount += 1
                statsLock.unlock()
            }
        }
    }

    /// Next field to display: second field of the current frame if
    /// pending, otherwise the first field of the next queued frame.
    /// Returns nil (and counts an underrun) when decode cannot
    /// keep up; the caller keeps showing the previous frame.
    private func nextTSField() -> (frame: TSDecodedFrame, parity: Int)? {
        if let frame = currentFrame, let parity = nextParity {
            nextParity = nil
            return (frame, parity)
        }
        frameCondition.lock()
        let queued = frameQueue.isEmpty ? nil : frameQueue.removeFirst()
        frameCondition.broadcast()
        frameCondition.unlock()
        guard let frame = queued else {
            statsLock.lock()
            underrunCount += 1
            droppedCount += 1
            statsLock.unlock()
            return nil
        }
        currentFrame = frame
        let firstParity = topFieldFirst ? 0 : 1
        nextParity = 1 - firstParity
        return (frame, firstParity)
    }

    private func record(_ times: inout [Double], _ seconds: Double) {
        times.append(seconds * 1000.0)
        if times.count > 600 {
            times.removeFirst(times.count - 600)
        }
    }

    private func thermalString() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private func updateStatsText() {
        statsLock.lock()
        let gen = genTimes
        let nnedi = nnediTimes
        let motion = motionTimes
        let decode = decodeTimes
        let pass = passRates
        let frames = frameCount
        let dropped = droppedCount
        let underruns = underrunCount
        let loops = loopCount
        let info = sourceInfoText
        let draws = recentDrawTimes
        let start = startTime
        let drawCalls = drawCount
        let waitFails = waitFailCount
        statsLock.unlock()
        func avgMax(_ values: [Double]) -> (Double, Double) {
            guard !values.isEmpty else { return (0, 0) }
            let recent = Array(values.suffix(120))
            return (recent.reduce(0, +) / Double(recent.count),
                    recent.max() ?? 0)
        }
        let (genAvg, genMax) = avgMax(gen)
        let (nnediAvg, nnediMax) = avgMax(nnedi)
        let (motionAvg, motionMax) = avgMax(motion)
        let (decodeAvg, decodeMax) = avgMax(decode)
        let (passAvg, passMax) = avgMax(pass)
        let totalAvg = nnediAvg + motionAvg
        var fps = 0.0
        if draws.count > 10, let first = draws.first,
           let last = draws.last, last > first {
            fps = Double(draws.count - 1) / (last - first)
        }
        let elapsed = start > 0 ? CACurrentMediaTime() - start : 0
        let budget = 16.68
        var text = ""
        if source != .synthetic && !info.isEmpty {
            text += info + "\n"
        }
        text += String(
            format: "モード: %@ / 素材: %@\n経過 %.0f 秒 / 表示 %d フレーム"
                + " / ドロップ %d\n表示fps（直近）: %.2f\n"
                + "GPU 生成/抽出 平均 %.2f ms / 最大 %.2f ms（別計上）\n"
                + "GPU nnedi+変換 平均 %.2f ms / 最大 %.2f ms\n"
                + "GPU 動き補償 平均 %.2f ms / 最大 %.2f ms\n"
                + "GPU 合計（nnedi+動き）平均 %.2f ms（予算の %.1f%%）\n"
                + "prescreener通過率（直近平均）: %.1f%% / 最大 %.1f%%\n",
            mode.rawValue, source.rawValue, elapsed, frames, dropped, fps,
            genAvg, genMax, nnediAvg, nnediMax,
            motionAvg, motionMax, totalAvg,
            totalAvg / budget * 100.0, passAvg, passMax)
        if source != .synthetic {
            text += String(
                format: "デコードCPU 平均 %.2f ms/フレーム / 最大 %.2f ms"
                    + "（29.97fps素材は2フィールド分）\n"
                    + "供給不足 %d 回 / ループ %d 回\n",
                decodeAvg, decodeMax, underruns, loops)
        }
        text += String(
            format: "thermalState: %@\n"
                + "診断: draw %d 回 / inFlight待ち失敗 %d 回",
            thermalString(), drawCalls, waitFails)
        statsText = text
    }

    private func encodeGen(_ commandBuffer: MTLCommandBuffer,
                           index: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder()
        else { return }
        var params = PipelineParams(
            width: UInt32(PipelineRenderer.width),
            fieldHeight: UInt32(PipelineRenderer.fieldHeight),
            frameIndex: UInt32(index),
            parity: UInt32(index % 2))
        encoder.setComputePipelineState(genPipeline)
        encoder.setBuffer(fieldBuffer, offset: 0, index: 0)
        encoder.setBytes(&params, length: MemoryLayout<PipelineParams>.stride,
                         index: 1)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(
            width: (PipelineRenderer.width + 15) / 16,
            height: (PipelineRenderer.fieldHeight + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
        if mode == .none {
            encodeExpand(commandBuffer)
        }
    }

    /// No-deinterlace mode: field rows doubled into expandedBuffer.
    private func encodeExpand(_ commandBuffer: MTLCommandBuffer) {
        guard let expand = commandBuffer.makeComputeCommandEncoder()
        else { return }
        var params = PipelineParams(
            width: UInt32(PipelineRenderer.width),
            fieldHeight: UInt32(PipelineRenderer.fieldHeight),
            frameIndex: 0, parity: 0)
        expand.setComputePipelineState(expandPipeline)
        expand.setBuffer(fieldBuffer, offset: 0, index: 0)
        expand.setBuffer(expandedBuffer, offset: 0, index: 1)
        expand.setBytes(&params,
                        length: MemoryLayout<PipelineParams>.stride,
                        index: 2)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let expandGrid = MTLSize(
            width: (PipelineRenderer.width + 15) / 16,
            height: (PipelineRenderer.frameHeight + 15) / 16, depth: 1)
        expand.dispatchThreadgroups(expandGrid,
                                    threadsPerThreadgroup: group)
        expand.endEncoding()
    }

    /// TS source: extract one field from the staged decoded luma
    /// frame, scaling to 1920x540 in field space (1440x1080 and SD
    /// sources included; fields are never mixed vertically).
    private func encodeExtract(_ commandBuffer: MTLCommandBuffer,
                               staging: MTLBuffer,
                               frame: TSDecodedFrame, parity: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder()
        else { return }
        var params = ExtractParams(
            srcWidth: UInt32(frame.width),
            srcHeight: UInt32(frame.height),
            parity: UInt32(parity),
            dstWidth: UInt32(PipelineRenderer.width),
            dstFieldHeight: UInt32(PipelineRenderer.fieldHeight))
        encoder.setComputePipelineState(extractPipeline)
        encoder.setBuffer(staging, offset: 0, index: 0)
        encoder.setBuffer(fieldBuffer, offset: 0, index: 1)
        encoder.setBytes(&params,
                         length: MemoryLayout<ExtractParams>.stride,
                         index: 2)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(
            width: (PipelineRenderer.width + 15) / 16,
            height: (PipelineRenderer.fieldHeight + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
        if mode == .none {
            encodeExpand(commandBuffer)
        }
    }

    private func encodeConvert(_ commandBuffer: MTLCommandBuffer,
                               slot: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder()
        else { return }
        var params = PipelineParams(
            width: UInt32(PipelineRenderer.width),
            fieldHeight: UInt32(PipelineRenderer.fieldHeight),
            frameIndex: 0, parity: 0)
        encoder.setComputePipelineState(convertPipeline)
        encoder.setBuffer(bobbedBuffer, offset: 0, index: 0)
        encoder.setBuffer(ringLevels[slot][0], offset: 0, index: 1)
        encoder.setBytes(&params, length: MemoryLayout<PipelineParams>.stride,
                         index: 2)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(
            width: (PipelineRenderer.width + 15) / 16,
            height: (PipelineRenderer.paddedHeight + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
    }

    private func encodeMotion(_ commandBuffer: MTLCommandBuffer,
                              prevSlot: Int, curSlot: Int, nextSlot: Int) {
        let slots = [prevSlot, curSlot, nextSlot]
        // Pyramids for the three frames.
        for slot in slots {
            for level in 0..<2 {
                guard let encoder = commandBuffer
                    .makeComputeCommandEncoder() else { return }
                var params = MotionEngine.Params(
                    width: UInt32(PipelineRenderer.width >> level),
                    height: UInt32(PipelineRenderer.paddedHeight >> level),
                    blocksX: 0, blocksY: 0, radius: 0, step: 1,
                    useParent: 0, lambda: 0)
                encoder.setComputePipelineState(downsamplePipeline)
                encoder.setBuffer(ringLevels[slot][level], offset: 0,
                                  index: 0)
                encoder.setBuffer(ringLevels[slot][level + 1], offset: 0,
                                  index: 1)
                encoder.setBytes(&params,
                                 length: MemoryLayout<MotionEngine.Params>
                                     .stride,
                                 index: 2)
                let group = MTLSize(width: 16, height: 16, depth: 1)
                let grid = MTLSize(
                    width: ((PipelineRenderer.width >> (level + 1)) + 15) / 16,
                    height: ((PipelineRenderer.paddedHeight >> (level + 1))
                             + 15) / 16,
                    depth: 1)
                encoder.dispatchThreadgroups(grid,
                                            threadsPerThreadgroup: group)
                encoder.endEncoding()
            }
        }
        // Estimate cur->prev (direction 0) and cur->next (direction 1).
        let refs = [prevSlot, nextSlot]
        for level in [2, 1, 0] {
            for direction in 0..<2 {
                guard let encoder = commandBuffer
                    .makeComputeCommandEncoder() else { return }
                let w = PipelineRenderer.width >> level
                let h = PipelineRenderer.paddedHeight >> level
                var params = MotionEngine.Params(
                    width: UInt32(w), height: UInt32(h),
                    blocksX: UInt32(w / 16), blocksY: UInt32(h / 16),
                    radius: level == 2 ? 8 : 2,
                    step: level == 0 ? 1 : 2,
                    useParent: level == 2 ? 0 : 1,
                    lambda: 8.0)
                encoder.setComputePipelineState(estimatePipeline)
                encoder.setBuffer(ringLevels[curSlot][level], offset: 0,
                                  index: 0)
                encoder.setBuffer(ringLevels[refs[direction]][level],
                                  offset: 0, index: 1)
                encoder.setBuffer(level == 2 ? dummyParent
                                  : vecLevels[direction][level + 1],
                                  offset: 0, index: 2)
                encoder.setBuffer(vecLevels[direction][level], offset: 0,
                                  index: 3)
                encoder.setBuffer(sadLevels[direction][level], offset: 0,
                                  index: 4)
                encoder.setBytes(&params,
                                 length: MemoryLayout<MotionEngine.Params>
                                     .stride,
                                 index: 5)
                let group = MTLSize(width: 16, height: 16, depth: 1)
                let grid = MTLSize(width: (w / 16 + 15) / 16,
                                   height: (h / 16 + 15) / 16, depth: 1)
                encoder.dispatchThreadgroups(grid,
                                            threadsPerThreadgroup: group)
                encoder.endEncoding()
            }
        }
        // Warp average.
        guard let encoder = commandBuffer.makeComputeCommandEncoder()
        else { return }
        var params = MotionEngine.Params(
            width: UInt32(PipelineRenderer.width),
            height: UInt32(PipelineRenderer.paddedHeight),
            blocksX: UInt32(PipelineRenderer.width / 16),
            blocksY: UInt32(PipelineRenderer.paddedHeight / 16),
            radius: 0, step: 1, useParent: 0, lambda: 0)
        encoder.setComputePipelineState(warpPipeline)
        encoder.setBuffer(ringLevels[curSlot][0], offset: 0, index: 0)
        encoder.setBuffer(ringLevels[prevSlot][0], offset: 0, index: 1)
        encoder.setBuffer(ringLevels[nextSlot][0], offset: 0, index: 2)
        encoder.setBuffer(vecLevels[0][0], offset: 0, index: 3)
        encoder.setBuffer(vecLevels[1][0], offset: 0, index: 4)
        encoder.setBuffer(sadLevels[0][0], offset: 0, index: 5)
        encoder.setBuffer(sadLevels[1][0], offset: 0, index: 6)
        encoder.setBuffer(outMC, offset: 0, index: 7)
        encoder.setBuffer(outSimple, offset: 0, index: 8)
        encoder.setBytes(&params,
                         length: MemoryLayout<MotionEngine.Params>.stride,
                         index: 9)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(
            width: (PipelineRenderer.width + 15) / 16,
            height: (PipelineRenderer.paddedHeight + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        statsLock.lock()
        drawCount += 1
        let drawCalls = drawCount
        statsLock.unlock()
        guard let drawable = view.currentDrawable,
              let descriptor = view.currentRenderPassDescriptor else {
            // Keep the stats text alive even if no drawable arrives,
            // so a stalled pipeline is diagnosable on screen.
            if running && drawCalls % 30 == 0 {
                DispatchQueue.main.async { [weak self] in
                    self?.updateStatsText()
                }
            }
            return
        }
        let now = CACurrentMediaTime()
        var acquiredInFlight = false
        if running {
            statsLock.lock()
            if startTime == 0 { startTime = now }
            if lastDrawTime > 0 {
                let interval = now - lastDrawTime
                let expected = 1001.0 / 60000.0
                if interval > expected * 1.5 {
                    droppedCount += max(0, Int((interval / expected)
                                               .rounded()) - 1)
                }
            }
            lastDrawTime = now
            recentDrawTimes.append(now)
            if recentDrawTimes.count > 240 {
                recentDrawTimes.removeFirst(recentDrawTimes.count - 240)
            }
            statsLock.unlock()

            if inFlight.wait(timeout: .now()) == .success {
                acquiredInFlight = true
                fieldIndex += 1
                let index = fieldIndex
                let slot = index % 3
                // Field supply (separate command buffer, reported
                // apart): GPU-generated synthetic field, or field
                // extraction from a decoded TS frame. A nil TS field
                // means decode underrun: keep the previous display
                // frame and skip processing this vsync.
                var supplyReady = true
                if source == .synthetic {
                    if let genCB = queue.makeCommandBuffer() {
                        encodeGen(genCB, index: index)
                        genCB.addCompletedHandler { [weak self] cb in
                            guard let self = self else { return }
                            self.statsLock.lock()
                            self.record(&self.genTimes,
                                        cb.gpuEndTime - cb.gpuStartTime)
                            self.statsLock.unlock()
                        }
                        genCB.commit()
                    }
                } else if let field = nextTSField() {
                    let stagingIndex = index % stagingBuffers.count
                    if stagingBuffers[stagingIndex].length
                        < field.frame.luma.count {
                        if let bigger = device.makeBuffer(
                            length: field.frame.luma.count,
                            options: .storageModeShared) {
                            stagingBuffers[stagingIndex] = bigger
                        }
                    }
                    let staging = stagingBuffers[stagingIndex]
                    field.frame.luma.withUnsafeBufferPointer { src in
                        if let base = src.baseAddress {
                            memcpy(staging.contents(), base,
                                   field.frame.luma.count)
                        }
                    }
                    if let extractCB = queue.makeCommandBuffer() {
                        encodeExtract(extractCB, staging: staging,
                                      frame: field.frame,
                                      parity: field.parity)
                        extractCB.addCompletedHandler { [weak self] cb in
                            guard let self = self else { return }
                            self.statsLock.lock()
                            self.record(&self.genTimes,
                                        cb.gpuEndTime - cb.gpuStartTime)
                            self.statsLock.unlock()
                        }
                        extractCB.commit()
                    }
                } else {
                    supplyReady = false
                    if drawCalls % 30 == 0 {
                        DispatchQueue.main.async { [weak self] in
                            self?.updateStatsText()
                        }
                    }
                }
                if !supplyReady {
                    // Underrun: render the previous frame as-is.
                } else if mode == .none {
                    displayBuffer = expandedBuffer
                    displayHeight = PipelineRenderer.frameHeight
                } else if let nnediCB = queue.makeCommandBuffer() {
                    var params = engine.makeParams(
                        width: PipelineRenderer.width,
                        fieldHeight: PipelineRenderer.fieldHeight)
                    let compactSet = compactSets[index % compactSets.count]
                    let snapshot = passSnapshots[index % passSnapshots.count]
                    engine.encodeCompact(
                        commandBuffer: nnediCB,
                        fieldBuffer: fieldBuffer,
                        outputBuffer: bobbedBuffer,
                        compact: compactSet,
                        params: &params,
                        width: PipelineRenderer.width,
                        fieldHeight: PipelineRenderer.fieldHeight)
                    // Snapshot the compaction counter for the
                    // prescreener pass-rate readout.
                    if let blit = nnediCB.makeBlitCommandEncoder() {
                        blit.copy(from: compactSet.counter,
                                  sourceOffset: 0,
                                  to: snapshot, destinationOffset: 0,
                                  size: MemoryLayout<UInt32>.stride)
                        blit.endEncoding()
                    }
                    encodeConvert(nnediCB, slot: slot)
                    nnediCB.addCompletedHandler { [weak self] cb in
                        guard let self = self else { return }
                        let count = snapshot.contents()
                            .bindMemory(to: UInt32.self, capacity: 1)[0]
                        let missing = Double(PipelineRenderer.width
                            * PipelineRenderer.fieldHeight)
                        self.statsLock.lock()
                        self.record(&self.nnediTimes,
                                    cb.gpuEndTime - cb.gpuStartTime)
                        // record() stores seconds*1000; pass the
                        // percentage pre-divided so it is stored
                        // as a plain percent value.
                        self.record(&self.passRates,
                                    Double(count) / missing * 100.0
                                        / 1000.0)
                        self.statsLock.unlock()
                    }
                    nnediCB.commit()
                    ringCount += 1
                    if mode == .nnediMC && ringCount >= 3,
                       let motionCB = queue.makeCommandBuffer() {
                        encodeMotion(motionCB,
                                     prevSlot: (index - 2) % 3,
                                     curSlot: (index - 1) % 3,
                                     nextSlot: slot)
                        motionCB.addCompletedHandler { [weak self] cb in
                            guard let self = self else { return }
                            self.statsLock.lock()
                            self.record(&self.motionTimes,
                                        cb.gpuEndTime - cb.gpuStartTime)
                            self.statsLock.unlock()
                        }
                        motionCB.commit()
                        displayBuffer = outMC
                        displayHeight = PipelineRenderer.frameHeight
                    } else {
                        displayBuffer = bobbedBuffer
                        displayHeight = PipelineRenderer.frameHeight
                    }
                }
                statsLock.lock()
                frameCount += 1
                let frames = frameCount
                statsLock.unlock()
                if frames % 15 == 0 {
                    DispatchQueue.main.async { [weak self] in
                        self?.updateStatsText()
                    }
                }
            } else {
                statsLock.lock()
                droppedCount += 1
                waitFailCount += 1
                statsLock.unlock()
                if drawCalls % 30 == 0 {
                    DispatchQueue.main.async { [weak self] in
                        self?.updateStatsText()
                    }
                }
            }
        }

        guard let renderCB = queue.makeCommandBuffer(),
              let encoder = renderCB.makeRenderCommandEncoder(
                descriptor: descriptor) else {
            if acquiredInFlight { inFlight.signal() }
            return
        }
        // Letterbox 16:9 into the drawable.
        let drawableSize = view.drawableSize
        let frameAspect = CGFloat(PipelineRenderer.width)
            / CGFloat(PipelineRenderer.frameHeight)
        let viewAspect = drawableSize.width / max(drawableSize.height, 1)
        var scale = SIMD2<Float>(1, 1)
        var offset = SIMD2<Float>(0, 0)
        if viewAspect > frameAspect {
            let visible = Float(frameAspect / viewAspect)
            scale.x = 1.0 / visible
            offset.x = -(scale.x - 1.0) / 2.0
        } else {
            let visible = Float(viewAspect / frameAspect)
            scale.y = 1.0 / visible
            offset.y = -(scale.y - 1.0) / 2.0
        }
        var renderParams = RenderParams(
            width: UInt32(PipelineRenderer.width),
            height: UInt32(displayHeight),
            uvScale: scale, uvOffset: offset)
        encoder.setRenderPipelineState(renderPipeline)
        encoder.setFragmentBuffer(displayBuffer, offset: 0, index: 0)
        encoder.setFragmentBytes(
            &renderParams, length: MemoryLayout<RenderParams>.stride,
            index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0,
                               vertexCount: 3)
        encoder.endEncoding()
        renderCB.present(drawable)
        if acquiredInFlight {
            renderCB.addCompletedHandler { [weak self] _ in
                self?.inFlight.signal()
            }
        }
        renderCB.commit()
    }
}

struct PipelineMetalView: UIViewRepresentable {
    let renderer: PipelineRenderer
    // `running` MUST be a stored value property here (v0.5.1 fix).
    // In v0.5.0 the only stored property was the renderer reference,
    // so SwiftUI's representable diffing saw an unchanged value when
    // running toggled and never called updateUIView; MTKView stayed
    // isPaused=true, draw() was never called, and the screen stayed
    // black with the stats text frozen at its initial value.
    let running: Bool

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        // Same device as the renderer's queue/buffers.
        view.device = renderer.device
        view.delegate = renderer
        view.colorPixelFormat = .bgra8Unorm
        view.preferredFramesPerSecond = 60
        view.enableSetNeedsDisplay = false
        view.isPaused = !running
        view.backgroundColor = .black
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        view.isPaused = !running
    }
}

struct PipelineView: View {
    @StateObject private var renderer: PipelineRenderer
    @Environment(\.dismiss) private var dismiss
    @State private var showingFilePicker = false

    init(engine: NNEDIMetalEngine) {
        // The engine has already created its Metal device, queue and
        // pipelines successfully, so renderer setup cannot fail in
        // practice; a failure here is a programming error.
        _renderer = StateObject(wrappedValue:
            try! PipelineRenderer(engine: engine))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("連続再生パイプライン v0.6.1")
                    .font(.headline)
                Spacer()
                Button("閉じる") {
                    renderer.setRunning(false)
                    dismiss()
                }
            }
            PipelineMetalView(renderer: renderer,
                              running: renderer.running)
                .aspectRatio(16.0 / 9.0, contentMode: .fit)
                .background(Color.black)
            Picker("素材", selection: Binding(
                get: { renderer.source },
                set: { renderer.setSource($0) })) {
                ForEach(PipelineSource.allCases) { source in
                    Text(source.rawValue).tag(source)
                }
            }
            .pickerStyle(.segmented)
            if renderer.source == .file {
                HStack(spacing: 12) {
                    Button("TSファイルを選ぶ") {
                        showingFilePicker = true
                    }
                    Text(renderer.fileName)
                        .font(.footnote)
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }
            }
            Picker("モード", selection: $renderer.mode) {
                ForEach(PipelineMode.allCases) { mode in
                    Text(mode.rawValue).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            HStack(spacing: 16) {
                Button(renderer.running ? "停止" : "再生開始") {
                    renderer.setRunning(!renderer.running)
                }
                Button("統計リセット") {
                    renderer.resetStats()
                }
            }
            Text(renderer.statsText)
                .font(.system(.footnote, design: .monospaced))
                .frame(maxWidth: .infinity, alignment: .leading)
            Text("素材はGPU生成の合成シーン、内蔵合成TS"
                + "（MPEG-2 / H.264、1920x1080i）、または実TSファイル。"
                + "TSはMPVKit同梱FFmpeg（libavcodec）でソフトウェア"
                + "デコードし、輝度フィールド→nnediボブ解除→動き推定＋"
                + "動き補償平均（1フレーム遅延）→表示を通しで60fps"
                + "ペーシング再生します（輝度のみ、音声・色差なし、"
                + "EOFでループ）。実ファイルではprescreener通過率と"
                + "デコードCPU時間が実測できます。")
                .font(.footnote)
                .foregroundColor(.secondary)
            Spacer()
        }
        .padding()
        .onDisappear {
            renderer.setRunning(false)
        }
        .fileImporter(isPresented: $showingFilePicker,
                      allowedContentTypes: [UTType.data],
                      allowsMultipleSelection: false) { result in
            if case .success(let urls) = result,
               let url = urls.first {
                renderer.setFileURL(url)
            }
        }
    }
}
