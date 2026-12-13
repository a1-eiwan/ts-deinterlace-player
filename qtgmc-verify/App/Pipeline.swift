import Foundation
import Metal
import MetalKit
import SwiftUI
import UIKit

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

    private let engine: NNEDIMetalEngine
    // Internal (not private) so PipelineMetalView can hand the SAME
    // device to MTKView; a separately created device could mismatch
    // the queue / buffers used for rendering.
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let genPipeline: MTLComputePipelineState
    private let expandPipeline: MTLComputePipelineState
    private let convertPipeline: MTLComputePipelineState
    private let downsamplePipeline: MTLComputePipelineState
    private let estimatePipeline: MTLComputePipelineState
    private let warpPipeline: MTLComputePipelineState
    private let renderPipeline: MTLRenderPipelineState

    private let fieldBuffer: MTLBuffer
    private let bobbedBuffer: MTLBuffer
    private let expandedBuffer: MTLBuffer
    private let compactBuffers: NNEDIMetalEngine.CompactBuffers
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
        compactBuffers = try engine.makeCompactBuffers(
            width: w, fieldHeight: PipelineRenderer.fieldHeight)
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
        frameCount = 0
        droppedCount = 0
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
        }
        running = newValue
        if !newValue {
            updateStatsText()
        }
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
        let frames = frameCount
        let dropped = droppedCount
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
        let totalAvg = nnediAvg + motionAvg
        var fps = 0.0
        if draws.count > 10, let first = draws.first,
           let last = draws.last, last > first {
            fps = Double(draws.count - 1) / (last - first)
        }
        let elapsed = start > 0 ? CACurrentMediaTime() - start : 0
        let budget = 16.68
        statsText = String(
            format: "モード: %@\n経過 %.0f 秒 / 表示 %d フレーム"
                + " / ドロップ %d\n表示fps（直近）: %.2f\n"
                + "GPU 生成 平均 %.2f ms / 最大 %.2f ms（別計上）\n"
                + "GPU nnedi+変換 平均 %.2f ms / 最大 %.2f ms\n"
                + "GPU 動き補償 平均 %.2f ms / 最大 %.2f ms\n"
                + "GPU 合計（nnedi+動き）平均 %.2f ms（予算の %.1f%%）\n"
                + "thermalState: %@\n"
                + "診断: draw %d 回 / inFlight待ち失敗 %d 回",
            mode.rawValue, elapsed, frames, dropped, fps,
            genAvg, genMax, nnediAvg, nnediMax,
            motionAvg, motionMax, totalAvg,
            totalAvg / budget * 100.0, thermalString(),
            drawCalls, waitFails)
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
            guard let expand = commandBuffer.makeComputeCommandEncoder()
            else { return }
            expand.setComputePipelineState(expandPipeline)
            expand.setBuffer(fieldBuffer, offset: 0, index: 0)
            expand.setBuffer(expandedBuffer, offset: 0, index: 1)
            expand.setBytes(&params,
                            length: MemoryLayout<PipelineParams>.stride,
                            index: 2)
            let expandGrid = MTLSize(
                width: (PipelineRenderer.width + 15) / 16,
                height: (PipelineRenderer.frameHeight + 15) / 16, depth: 1)
            expand.dispatchThreadgroups(expandGrid,
                                        threadsPerThreadgroup: group)
            expand.endEncoding()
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
                // Generation (separate command buffer, reported apart).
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
                if mode == .none {
                    displayBuffer = expandedBuffer
                    displayHeight = PipelineRenderer.frameHeight
                } else if let nnediCB = queue.makeCommandBuffer() {
                    var params = engine.makeParams(
                        width: PipelineRenderer.width,
                        fieldHeight: PipelineRenderer.fieldHeight)
                    engine.encodeCompact(
                        commandBuffer: nnediCB,
                        fieldBuffer: fieldBuffer,
                        outputBuffer: bobbedBuffer,
                        compact: compactBuffers,
                        params: &params,
                        width: PipelineRenderer.width,
                        fieldHeight: PipelineRenderer.fieldHeight)
                    encodeConvert(nnediCB, slot: slot)
                    nnediCB.addCompletedHandler { [weak self] cb in
                        guard let self = self else { return }
                        self.statsLock.lock()
                        self.record(&self.nnediTimes,
                                    cb.gpuEndTime - cb.gpuStartTime)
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
                Text("連続再生パイプライン v0.5.1")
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
            Text("合成インターレース素材（1920x1080相当、トップファースト、"
                + "輝度のみ）をGPU生成し、フィールド→nnediボブ解除→"
                + "動き推定＋動き補償平均（1フレーム遅延）→表示を通しで"
                + "60fpsペーシング再生します。生成コストは別計上。"
                + "数分回してfps・GPU時間・ドロップ・thermalStateの推移を"
                + "見てください。")
                .font(.footnote)
                .foregroundColor(.secondary)
            Spacer()
        }
        .padding()
        .onDisappear {
            renderer.setRunning(false)
        }
    }
}
