import Foundation
import Metal
import MetalKit
import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Continuous playback pipeline prototype (v0.5.0, color v0.7.0,
/// audio + A/V sync v0.8.0).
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
    // Chroma (v0.7.0): 4:2:0 at half resolution both axes.
    static let chromaWidth = 960
    static let chromaFieldHeight = 270
    static let chromaFrameHeight = 540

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
    private let genChromaPipeline: MTLComputePipelineState
    private let chromaBobPipeline: MTLComputePipelineState
    private let floatToHalfPipeline: MTLComputePipelineState
    private let chromaWarpPipeline: MTLComputePipelineState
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

    // Chroma buffers (v0.7.0): float fields/frames plus a half
    // ring for motion compensation, mirroring the luma path.
    private let cbFieldBuffer: MTLBuffer
    private let crFieldBuffer: MTLBuffer
    private let cbBobbedBuffer: MTLBuffer
    private let crBobbedBuffer: MTLBuffer
    private let cbExpandedBuffer: MTLBuffer
    private let crExpandedBuffer: MTLBuffer
    private var chromaRing: [[MTLBuffer]] = [] // [slot][cb, cr] half
    private let cbOutMC: MTLBuffer
    private let crOutMC: MTLBuffer
    private var stagingCbBuffers: [MTLBuffer] = []
    private var stagingCrBuffers: [MTLBuffer] = []
    // YUV -> RGB matrix selection (see TSStreamInfo.colorMode).
    // Synthetic source is generated as BT.709 limited.
    private var colorMode: UInt32 = 0

    private var displayBuffer: MTLBuffer
    private var displayCbBuffer: MTLBuffer
    private var displayCrBuffer: MTLBuffer
    private var displayHeight = PipelineRenderer.frameHeight
    private var fieldIndex = 0
    private var ringCount = 0
    private let inFlight = DispatchSemaphore(value: 3)

    // Statistics (guarded by statsLock; completion handlers append).
    private let statsLock = NSLock()
    private var genTimes: [Double] = []
    private var nnediTimes: [Double] = []
    private var motionTimes: [Double] = []
    // Chroma GPU time (v0.7.0): bob/expand+convert in one command
    // buffer, warp average in another; displayed as their sum.
    private var chromaTimes: [Double] = []
    private var chromaWarpTimes: [Double] = []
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
    // v0.8.0 audio / A/V sync state. Audio chunks are scheduled
    // by pts against an anchor set at the first displayed field;
    // draw() paces field consumption against the audio clock
    // (repeat a field when video is ahead -- the display runs at
    // 60 Hz while content is 59.94 fields/s -- and drop fields
    // when video falls far behind after an underrun).
    private let audioPlayer = PipelineAudioPlayer()
    private var audioSummaryText: String?
    private var audioGeneration = -1
    private var videoFps = 29.97
    private var syncRepeatCount = 0
    private var syncDropCount = 0
    // v0.8.1 pts discontinuity diagnostics (guarded by statsLock):
    // count of absorbed pts jumps and the most recent jump size.
    private var ptsJumpCount = 0
    private var lastPtsJumpMs = 0.0
    private var lastDisplayedPts: Double?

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
    private var nextFieldPts: Double? // pts of the pending second field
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
        var colorMode: UInt32
        var pad0: UInt32
        var pad1: UInt32
        var pad2: UInt32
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
        genChromaPipeline = try compute("pipelineGenChromaField")
        chromaBobPipeline = try compute("pipelineChromaBob")
        floatToHalfPipeline = try compute("pipelineFloatToHalf")
        chromaWarpPipeline = try compute("pipelineChromaWarpAverage")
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
        let cw = PipelineRenderer.chromaWidth
        cbFieldBuffer = try makeBuffer(
            cw * PipelineRenderer.chromaFieldHeight * floatSize)
        crFieldBuffer = try makeBuffer(
            cw * PipelineRenderer.chromaFieldHeight * floatSize)
        cbBobbedBuffer = try makeBuffer(
            cw * PipelineRenderer.chromaFrameHeight * floatSize)
        crBobbedBuffer = try makeBuffer(
            cw * PipelineRenderer.chromaFrameHeight * floatSize)
        cbExpandedBuffer = try makeBuffer(
            cw * PipelineRenderer.chromaFrameHeight * floatSize)
        crExpandedBuffer = try makeBuffer(
            cw * PipelineRenderer.chromaFrameHeight * floatSize)
        // Neutral chroma until the first frame is processed, so an
        // underrun at startup shows gray instead of green.
        for buffer in [cbExpandedBuffer, crExpandedBuffer] {
            let ptr = buffer.contents().bindMemory(
                to: Float.self,
                capacity: cw * PipelineRenderer.chromaFrameHeight)
            for i in 0..<(cw * PipelineRenderer.chromaFrameHeight) {
                ptr[i] = 128.0
            }
        }
        displayCbBuffer = cbExpandedBuffer
        displayCrBuffer = crExpandedBuffer
        for _ in 0..<3 {
            chromaRing.append([
                try makeBuffer(cw * PipelineRenderer.chromaFrameHeight
                               * halfSize),
                try makeBuffer(cw * PipelineRenderer.chromaFrameHeight
                               * halfSize),
            ])
            stagingCbBuffers.append(try makeBuffer(
                cw * PipelineRenderer.chromaFrameHeight))
            stagingCrBuffers.append(try makeBuffer(
                cw * PipelineRenderer.chromaFrameHeight))
        }
        cbOutMC = try makeBuffer(
            cw * PipelineRenderer.chromaFrameHeight * floatSize)
        crOutMC = try makeBuffer(
            cw * PipelineRenderer.chromaFrameHeight * floatSize)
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
        chromaTimes = []
        chromaWarpTimes = []
        decodeTimes = []
        passRates = []
        frameCount = 0
        droppedCount = 0
        underrunCount = 0
        loopCount = 0
        syncRepeatCount = 0
        syncDropCount = 0
        ptsJumpCount = 0
        lastPtsJumpMs = 0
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
            } else {
                audioPlayer.reset(generation: -1)
                audioSummaryText = nil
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
        if newSource == .synthetic {
            colorMode = 0 // generated as BT.709 limited
        }
        ringCount = 0
        currentFrame = nil
        nextParity = nil
        nextFieldPts = nil
        lastDisplayedPts = nil
        if newSource == .synthetic {
            audioSummaryText = nil
        }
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
        nextFieldPts = nil
        lastDisplayedPts = nil
        audioGeneration = generation
        audioSummaryText = nil
        audioPlayer.reset(generation: generation)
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
        audioGeneration = -1
        audioPlayer.reset(generation: -1)
    }

    private func producerIsCurrent(_ generation: Int) -> Bool {
        frameCondition.lock()
        let current = generation == producerGeneration
        frameCondition.unlock()
        return current
    }

    /// Decode-ahead loop. Loops the file at EOF (reopen) so a short
    /// bundled clip or a short recording can run for minutes.
    /// Audio chunks decoded along the way go straight to the
    /// audio player (v0.8.0). Video frame pts and audio chunk pts
    /// are normalized onto one monotonic timeline: each loop
    /// epoch adds an offset so the reopened stream continues
    /// where the previous epoch ended, keeping the A/V anchor
    /// valid across loops.
    private func producerLoop(path: String, generation: Int) {
        var epochBase = 0.0
        var epochEnd = 0.0 // max normalized end pts seen so far
        var firstEpoch = true
        var synthFramePts = 0.0 // fallback timeline when pts missing
        // Raw pts of the first video frame of an epoch, kept
        // across epochs so a loop restart continues exactly at
        // the previous epoch's end. Using the container start
        // time instead left a gap of (firstVideoPts - startTime)
        // at every loop, which the pacing logic absorbed as
        // ~4 extra field repeats per 5 s bundled clip (the
        // ~0.8 repeats/s seen in v0.8.0; the repeat counter
        // itself was correct, as the real-file run showed).
        var epochFirstRawVideoPts: Double?
        // Pts discontinuity absorption (v0.8.1): broadcast TS
        // splices (programme -> sponsor screen / CM) can jump
        // the pts timeline. Per stream, when the raw pts delta
        // deviates from the expected frame/chunk duration by
        // more than the threshold, a cumulative offset absorbs
        // the jump immediately so the normalized timeline stays
        // monotonic and continuous, instead of the pacing logic
        // chasing the jump with repeats/drops for seconds.
        // Smaller deviations (dropped frames, jitter) are left
        // to the existing pacing. Trade-off: a genuine gap in
        // only one stream is also absorbed, which can shift
        // that stream against the other; splices normally jump
        // both streams together, and each stream absorbing its
        // own jump keeps A/V sync in that case.
        let jumpThreshold = 0.12 // seconds of deviation
        var videoJumpOffset = 0.0
        var audioJumpOffset = 0.0
        var lastRawVideoPts: Double?
        var lastRawAudioPts: Double?
        var lastAudioDuration = 0.0
        while producerIsCurrent(generation) {
            let decoder = TSDecoder(path: path)
            do {
                try decoder.open()
            } catch {
                setSourceInfo("素材: デコード開始失敗 \(error)")
                return
            }
            var frameDuration = 1.0 / 29.97
            if let info = decoder.info {
                if info.fps > 0 {
                    frameDuration = 1.0 / info.fps
                }
                if firstEpoch {
                    epochBase = 0
                    epochEnd = info.startSeconds
                } else if let firstRaw = epochFirstRawVideoPts {
                    // Continue the timeline at the previous
                    // epoch's end, anchored on the first video
                    // frame's raw pts (see epochFirstRawVideoPts).
                    epochBase = epochEnd - firstRaw
                } else {
                    epochBase = epochEnd - info.startSeconds
                }
                DispatchQueue.main.async { [weak self] in
                    self?.topFieldFirst = info.topFieldFirst
                    self?.colorMode = UInt32(info.colorMode)
                    if info.fps > 0 {
                        self?.videoFps = info.fps
                    }
                    self?.audioSummaryText = info.audio?.summary
                }
                setSourceInfo(info.summary)
            }
            firstEpoch = false
            let base = epochBase
            // Discontinuity state is per epoch: the loop restart
            // itself is handled by epochBase, not counted as a
            // jump, and jump offsets reset so they are not
            // applied twice (epochEnd already includes them).
            videoJumpOffset = 0
            audioJumpOffset = 0
            lastRawVideoPts = nil
            lastRawAudioPts = nil
            lastAudioDuration = 0
            decoder.onAudioChunk = { [weak self] chunk in
                guard let self = self else { return }
                var normalized = chunk
                if normalized.pts.isFinite {
                    let rawPts = normalized.pts
                    if let lastRaw = lastRawAudioPts,
                       lastAudioDuration > 0 {
                        let deviation = (rawPts - lastRaw)
                            - lastAudioDuration
                        if abs(deviation) > jumpThreshold {
                            audioJumpOffset -= deviation
                            self.recordPtsJump(ms: deviation * 1000.0)
                        }
                    }
                    lastRawAudioPts = rawPts
                    lastAudioDuration = chunk.duration
                    normalized.pts = rawPts + base + audioJumpOffset
                    epochEnd = max(epochEnd,
                                   normalized.pts + chunk.duration)
                }
                self.audioPlayer.enqueue(normalized,
                                         generation: generation)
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
                var frame = decoded.frame
                if frame.pts.isFinite {
                    let rawPts = frame.pts
                    if epochFirstRawVideoPts == nil
                        || lastRawVideoPts == nil {
                        epochFirstRawVideoPts = rawPts
                    }
                    if let lastRaw = lastRawVideoPts {
                        let deviation = (rawPts - lastRaw)
                            - frameDuration
                        if abs(deviation) > jumpThreshold {
                            videoJumpOffset -= deviation
                            recordPtsJump(ms: deviation * 1000.0)
                        }
                    }
                    lastRawVideoPts = rawPts
                    frame.pts = rawPts + base + videoJumpOffset
                    synthFramePts = frame.pts + frameDuration
                } else {
                    // No pts in the stream: synthesize a timeline
                    // from the frame rate so sync still works.
                    frame.pts = synthFramePts
                    synthFramePts += frameDuration
                }
                epochEnd = max(epochEnd, frame.pts + frameDuration)
                frameCondition.lock()
                frameQueue.append(frame)
                frameCondition.unlock()
            }
            decoder.onAudioChunk = nil
            decoder.close()
            if reachedEOF && producerIsCurrent(generation) {
                statsLock.lock()
                loopCount += 1
                statsLock.unlock()
            }
        }
    }

    /// Record one absorbed pts jump for the stats line (v0.8.1).
    private func recordPtsJump(ms: Double) {
        statsLock.lock()
        ptsJumpCount += 1
        lastPtsJumpMs = ms
        statsLock.unlock()
    }

    private var fieldDuration: Double {
        videoFps > 0 ? 1.0 / (2.0 * videoFps) : 1.0 / 59.94
    }

    /// Pts of the next field that nextTSField() would return,
    /// without consuming it (nil when nothing is queued).
    private func peekNextFieldPts() -> Double? {
        if nextParity != nil {
            return nextFieldPts
        }
        frameCondition.lock()
        let pts = frameQueue.first?.pts
        frameCondition.unlock()
        return pts
    }

    /// Next field to display: second field of the current frame if
    /// pending, otherwise the first field of the next queued frame.
    /// Returns nil (and counts an underrun) when decode cannot
    /// keep up; the caller keeps showing the previous frame.
    private func nextTSField()
        -> (frame: TSDecodedFrame, parity: Int, pts: Double)? {
        if let frame = currentFrame, let parity = nextParity {
            nextParity = nil
            let pts = nextFieldPts ?? frame.pts
            nextFieldPts = nil
            return (frame, parity, pts)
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
        nextFieldPts = frame.pts + fieldDuration
        return (frame, firstParity, frame.pts)
    }

    /// A/V pacing decision for this vsync (v0.8.0). Returns true
    /// when the next field's pts is still in the future relative
    /// to the audio clock, so the previous frame should repeat.
    /// When video has fallen far behind (decode underrun), stale
    /// fields are dropped here to catch up. No-op without audio
    /// or before the anchor is set.
    private func audioPacingRepeat(now: Double) -> Bool {
        guard audioSummaryText != nil,
              let audioPts = audioPlayer.audioClockPts(now: now)
        else { return false }
        // Catch up after an underrun: discard fields that are
        // more than 150 ms behind the audio clock.
        var discarded = 0
        while let nextPts = peekNextFieldPts(),
              nextPts < audioPts - 0.15, discarded < 240 {
            _ = nextTSField()
            discarded += 1
        }
        if discarded > 0 {
            statsLock.lock()
            syncDropCount += discarded
            droppedCount += discarded
            statsLock.unlock()
        }
        guard let nextPts = peekNextFieldPts() else {
            return false
        }
        if nextPts > audioPts + fieldDuration * 0.5 {
            statsLock.lock()
            syncRepeatCount += 1
            statsLock.unlock()
            return true
        }
        return false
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
        let chroma = chromaTimes
        let chromaWarp = chromaWarpTimes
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
        let syncRepeats = syncRepeatCount
        let syncDrops = syncDropCount
        let ptsJumps = ptsJumpCount
        let lastJumpMs = lastPtsJumpMs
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
        let (chromaAvg, chromaMax) = avgMax(chroma)
        let (chromaWarpAvg, chromaWarpMax) = avgMax(chromaWarp)
        let chromaTotalAvg = chromaAvg + chromaWarpAvg
        let chromaTotalMax = chromaMax + chromaWarpMax
        let (decodeAvg, decodeMax) = avgMax(decode)
        let (passAvg, passMax) = avgMax(pass)
        let totalAvg = nnediAvg + motionAvg + chromaTotalAvg
        var fps = 0.0
        if draws.count > 10, let first = draws.first,
           let last = draws.last, last > first {
            fps = Double(draws.count - 1) / (last - first)
        }
        let elapsed = start > 0 ? CACurrentMediaTime() - start : 0
        let budget = 16.68
        // Compact stats (v0.8.0): every value on one screen so a
        // single screenshot shows chroma GPU time, total/budget,
        // pass rate, decode CPU, audio sync and thermal state.
        // GPU figures are average/max ms over the last 120 frames.
        var lines: [String] = []
        if source != .synthetic && !info.isEmpty {
            lines.append("素材 " + info)
        }
        if source != .synthetic {
            if let audioSummary = audioSummaryText {
                var audioLine = "音声 " + audioSummary
                if let displayed = lastDisplayedPts,
                   let audioPts = audioPlayer.audioClockPts(
                       now: CACurrentMediaTime()) {
                    let offsetMs = (displayed - audioPts) * 1000.0
                    audioLine += String(
                        format: " 同期ずれ %+.0fms", offsetMs)
                } else {
                    audioLine += " 同期ずれ --"
                }
                audioLine += String(
                    format: " リピート%d 同期ドロップ%d",
                    syncRepeats, syncDrops)
                if let audioError = audioPlayer.errorText {
                    audioLine += " " + audioError
                }
                lines.append(audioLine)
            } else {
                lines.append("音声 なし")
            }
        }
        lines.append(String(
            format: "%@/%@ 経過%.0fs 表示%d ドロップ%d fps%.2f",
            mode.rawValue, source.rawValue, elapsed, frames,
            dropped, fps))
        lines.append(String(
            format: "GPU 生成/抽出 %.2f/%.2f nnedi %.2f/%.2f",
            genAvg, genMax, nnediAvg, nnediMax))
        lines.append(String(
            format: "GPU 動き %.2f/%.2f 色差 %.2f/%.2f (平均/最大ms)",
            motionAvg, motionMax, chromaTotalAvg, chromaTotalMax))
        lines.append(String(
            format: "GPU合計 %.2fms 予算%.1f%% 通過率 %.1f%%/最大%.1f%%",
            totalAvg, totalAvg / budget * 100.0, passAvg, passMax))
        if source != .synthetic {
            lines.append(String(
                format: "デコードCPU %.2f/%.2fms/フレーム"
                    + " 供給不足%d ループ%d pts跳び%d回/直近%+.0fms",
                decodeAvg, decodeMax, underruns, loops,
                ptsJumps, lastJumpMs))
        }
        lines.append(String(
            format: "thermal %@ 診断 draw%d inFlight失敗%d",
            thermalString(), drawCalls, waitFails))
        statsText = lines.joined(separator: "\n")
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
        // Color synthetic scene (v0.7.0): Cb/Cr fields matching
        // the luma shapes, generated in the same command buffer
        // (counted with generation, reported apart).
        if let chromaEncoder = commandBuffer
            .makeComputeCommandEncoder() {
            var chromaParams = PipelineParams(
                width: UInt32(PipelineRenderer.chromaWidth),
                fieldHeight: UInt32(
                    PipelineRenderer.chromaFieldHeight),
                frameIndex: UInt32(index),
                parity: UInt32(index % 2))
            chromaEncoder.setComputePipelineState(genChromaPipeline)
            chromaEncoder.setBuffer(cbFieldBuffer, offset: 0, index: 0)
            chromaEncoder.setBuffer(crFieldBuffer, offset: 0, index: 1)
            chromaEncoder.setBytes(
                &chromaParams,
                length: MemoryLayout<PipelineParams>.stride, index: 2)
            let chromaGrid = MTLSize(
                width: (PipelineRenderer.chromaWidth + 15) / 16,
                height: (PipelineRenderer.chromaFieldHeight + 15) / 16,
                depth: 1)
            chromaEncoder.dispatchThreadgroups(
                chromaGrid, threadsPerThreadgroup: group)
            chromaEncoder.endEncoding()
        }
        if mode == .none {
            encodeExpand(commandBuffer)
        }
    }

    /// No-deinterlace mode: field rows doubled into expandedBuffer.
    private func encodeExpand(_ commandBuffer: MTLCommandBuffer) {
        encodeExpandPlane(commandBuffer, field: fieldBuffer,
                          frame: expandedBuffer,
                          width: PipelineRenderer.width,
                          fieldHeight: PipelineRenderer.fieldHeight)
    }

    private func encodeExpandPlane(_ commandBuffer: MTLCommandBuffer,
                                   field: MTLBuffer, frame: MTLBuffer,
                                   width: Int, fieldHeight: Int) {
        guard let expand = commandBuffer.makeComputeCommandEncoder()
        else { return }
        var params = PipelineParams(
            width: UInt32(width),
            fieldHeight: UInt32(fieldHeight),
            frameIndex: 0, parity: 0)
        expand.setComputePipelineState(expandPipeline)
        expand.setBuffer(field, offset: 0, index: 0)
        expand.setBuffer(frame, offset: 0, index: 1)
        expand.setBytes(&params,
                        length: MemoryLayout<PipelineParams>.stride,
                        index: 2)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let expandGrid = MTLSize(
            width: (width + 15) / 16,
            height: (fieldHeight * 2 + 15) / 16, depth: 1)
        expand.dispatchThreadgroups(expandGrid,
                                    threadsPerThreadgroup: group)
        expand.endEncoding()
    }

    /// TS source: extract one field from the staged decoded luma
    /// frame, scaling to 1920x540 in field space (1440x1080 and SD
    /// sources included; fields are never mixed vertically).
    private func encodeExtract(_ commandBuffer: MTLCommandBuffer,
                               staging: MTLBuffer,
                               stagingCb: MTLBuffer,
                               stagingCr: MTLBuffer,
                               frame: TSDecodedFrame, parity: Int) {
        encodeExtractPlane(commandBuffer, staging: staging,
                           srcWidth: frame.width,
                           srcHeight: frame.height, parity: parity,
                           dst: fieldBuffer,
                           dstWidth: PipelineRenderer.width,
                           dstFieldHeight: PipelineRenderer.fieldHeight)
        // Chroma fields (v0.7.0): same field-space extraction on
        // the native chroma plane, scaled to 960x270. Chroma row
        // parity follows the luma field (naive siting, see
        // Shaders.metal chroma note).
        encodeExtractPlane(commandBuffer, staging: stagingCb,
                           srcWidth: frame.chromaWidth,
                           srcHeight: frame.chromaHeight,
                           parity: parity, dst: cbFieldBuffer,
                           dstWidth: PipelineRenderer.chromaWidth,
                           dstFieldHeight:
                               PipelineRenderer.chromaFieldHeight)
        encodeExtractPlane(commandBuffer, staging: stagingCr,
                           srcWidth: frame.chromaWidth,
                           srcHeight: frame.chromaHeight,
                           parity: parity, dst: crFieldBuffer,
                           dstWidth: PipelineRenderer.chromaWidth,
                           dstFieldHeight:
                               PipelineRenderer.chromaFieldHeight)
        if mode == .none {
            encodeExpand(commandBuffer)
        }
    }

    private func encodeExtractPlane(_ commandBuffer: MTLCommandBuffer,
                                    staging: MTLBuffer,
                                    srcWidth: Int, srcHeight: Int,
                                    parity: Int, dst: MTLBuffer,
                                    dstWidth: Int,
                                    dstFieldHeight: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder()
        else { return }
        var params = ExtractParams(
            srcWidth: UInt32(srcWidth),
            srcHeight: UInt32(srcHeight),
            parity: UInt32(parity),
            dstWidth: UInt32(dstWidth),
            dstFieldHeight: UInt32(dstFieldHeight))
        encoder.setComputePipelineState(extractPipeline)
        encoder.setBuffer(staging, offset: 0, index: 0)
        encoder.setBuffer(dst, offset: 0, index: 1)
        encoder.setBytes(&params,
                         length: MemoryLayout<ExtractParams>.stride,
                         index: 2)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(
            width: (dstWidth + 15) / 16,
            height: (dstFieldHeight + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
    }

    /// Chroma stage (v0.7.0), own command buffer so its GPU time
    /// is measured separately: cubic bob Cb/Cr fields to 960x540
    /// and convert to the half ring for motion compensation. In
    /// no-deinterlace mode the fields are row-doubled instead.
    private func encodeChroma(_ commandBuffer: MTLCommandBuffer,
                              slot: Int) {
        let cw = PipelineRenderer.chromaWidth
        let cfh = PipelineRenderer.chromaFieldHeight
        if mode == .none {
            encodeExpandPlane(commandBuffer, field: cbFieldBuffer,
                              frame: cbExpandedBuffer,
                              width: cw, fieldHeight: cfh)
            encodeExpandPlane(commandBuffer, field: crFieldBuffer,
                              frame: crExpandedBuffer,
                              width: cw, fieldHeight: cfh)
            return
        }
        let planes: [(MTLBuffer, MTLBuffer, MTLBuffer)] = [
            (cbFieldBuffer, cbBobbedBuffer, chromaRing[slot][0]),
            (crFieldBuffer, crBobbedBuffer, chromaRing[slot][1]),
        ]
        for (field, bobbed, ring) in planes {
            guard let encoder = commandBuffer
                .makeComputeCommandEncoder() else { return }
            var params = PipelineParams(
                width: UInt32(cw), fieldHeight: UInt32(cfh),
                frameIndex: 0, parity: 0)
            encoder.setComputePipelineState(chromaBobPipeline)
            encoder.setBuffer(field, offset: 0, index: 0)
            encoder.setBuffer(bobbed, offset: 0, index: 1)
            encoder.setBytes(
                &params,
                length: MemoryLayout<PipelineParams>.stride, index: 2)
            let group = MTLSize(width: 16, height: 16, depth: 1)
            let grid = MTLSize(
                width: (cw + 15) / 16,
                height: (PipelineRenderer.chromaFrameHeight + 15) / 16,
                depth: 1)
            encoder.dispatchThreadgroups(grid,
                                         threadsPerThreadgroup: group)
            encoder.endEncoding()
            guard let convert = commandBuffer
                .makeComputeCommandEncoder() else { return }
            var convertParams = PipelineParams(
                width: UInt32(cw),
                fieldHeight: UInt32(
                    PipelineRenderer.chromaFrameHeight),
                frameIndex: 0, parity: 0)
            convert.setComputePipelineState(floatToHalfPipeline)
            convert.setBuffer(bobbed, offset: 0, index: 0)
            convert.setBuffer(ring, offset: 0, index: 1)
            convert.setBytes(
                &convertParams,
                length: MemoryLayout<PipelineParams>.stride, index: 2)
            convert.dispatchThreadgroups(grid,
                                         threadsPerThreadgroup: group)
            convert.endEncoding()
        }
    }

    /// Chroma warp average with luma vectors halved (v0.7.0).
    /// Runs after the luma motion command buffer on the same
    /// queue, so vectors/SAD are ready.
    private func encodeChromaWarp(_ commandBuffer: MTLCommandBuffer,
                                  prevSlot: Int, curSlot: Int,
                                  nextSlot: Int) {
        let outs = [cbOutMC, crOutMC]
        for plane in 0..<2 {
            guard let encoder = commandBuffer
                .makeComputeCommandEncoder() else { return }
            var params = MotionEngine.Params(
                width: UInt32(PipelineRenderer.chromaWidth),
                height: UInt32(PipelineRenderer.chromaFrameHeight),
                blocksX: UInt32(PipelineRenderer.width / 16),
                blocksY: UInt32(PipelineRenderer.paddedHeight / 16),
                radius: 0, step: 1, useParent: 0, lambda: 0)
            encoder.setComputePipelineState(chromaWarpPipeline)
            encoder.setBuffer(chromaRing[curSlot][plane], offset: 0,
                              index: 0)
            encoder.setBuffer(chromaRing[prevSlot][plane], offset: 0,
                              index: 1)
            encoder.setBuffer(chromaRing[nextSlot][plane], offset: 0,
                              index: 2)
            encoder.setBuffer(vecLevels[0][0], offset: 0, index: 3)
            encoder.setBuffer(vecLevels[1][0], offset: 0, index: 4)
            encoder.setBuffer(sadLevels[0][0], offset: 0, index: 5)
            encoder.setBuffer(sadLevels[1][0], offset: 0, index: 6)
            encoder.setBuffer(outs[plane], offset: 0, index: 7)
            encoder.setBytes(
                &params,
                length: MemoryLayout<MotionEngine.Params>.stride,
                index: 8)
            let group = MTLSize(width: 16, height: 16, depth: 1)
            let grid = MTLSize(
                width: (PipelineRenderer.chromaWidth + 15) / 16,
                height: (PipelineRenderer.chromaFrameHeight + 15) / 16,
                depth: 1)
            encoder.dispatchThreadgroups(grid,
                                         threadsPerThreadgroup: group)
            encoder.endEncoding()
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
                } else if audioPacingRepeat(now: now) {
                    // Video is ahead of the audio clock (60 Hz
                    // display vs 59.94 fields/s content): repeat
                    // the previous display frame this vsync.
                    supplyReady = false
                    if drawCalls % 30 == 0 {
                        DispatchQueue.main.async { [weak self] in
                            self?.updateStatsText()
                        }
                    }
                } else if let field = nextTSField() {
                    // A/V anchor + displayed pts (v0.8.0). The
                    // motion-compensated output lags one field
                    // behind the consumed field.
                    let displayedPts = field.pts
                        - (mode == .nnediMC ? fieldDuration : 0)
                    lastDisplayedPts = displayedPts
                    if !audioPlayer.hasAnchor {
                        audioPlayer.setAnchor(
                            pts: displayedPts,
                            hostTime: now + 1.0 / 60.0
                                - audioPlayer.outputLatency,
                            generation: audioGeneration)
                    }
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
                    // Chroma staging (v0.7.0), same rotation.
                    func stageChroma(
                        _ buffers: inout [MTLBuffer],
                        _ plane: [UInt8]) -> MTLBuffer {
                        if buffers[stagingIndex].length < plane.count {
                            if let bigger = device.makeBuffer(
                                length: plane.count,
                                options: .storageModeShared) {
                                buffers[stagingIndex] = bigger
                            }
                        }
                        let buffer = buffers[stagingIndex]
                        plane.withUnsafeBufferPointer { src in
                            if let base = src.baseAddress {
                                memcpy(buffer.contents(), base,
                                       plane.count)
                            }
                        }
                        return buffer
                    }
                    let stagingCb = stageChroma(&stagingCbBuffers,
                                                field.frame.cb)
                    let stagingCr = stageChroma(&stagingCrBuffers,
                                                field.frame.cr)
                    if let extractCB = queue.makeCommandBuffer() {
                        encodeExtract(extractCB, staging: staging,
                                      stagingCb: stagingCb,
                                      stagingCr: stagingCr,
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
                    if let chromaCB = queue.makeCommandBuffer() {
                        encodeChroma(chromaCB, slot: slot)
                        chromaCB.addCompletedHandler { [weak self] cb in
                            guard let self = self else { return }
                            self.statsLock.lock()
                            self.record(&self.chromaTimes,
                                        cb.gpuEndTime - cb.gpuStartTime)
                            self.statsLock.unlock()
                        }
                        chromaCB.commit()
                    }
                    displayBuffer = expandedBuffer
                    displayCbBuffer = cbExpandedBuffer
                    displayCrBuffer = crExpandedBuffer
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
                    // Chroma bob + ring convert (v0.7.0), timed
                    // separately from luma nnedi.
                    if let chromaCB = queue.makeCommandBuffer() {
                        encodeChroma(chromaCB, slot: slot)
                        chromaCB.addCompletedHandler { [weak self] cb in
                            guard let self = self else { return }
                            self.statsLock.lock()
                            self.record(&self.chromaTimes,
                                        cb.gpuEndTime - cb.gpuStartTime)
                            self.statsLock.unlock()
                        }
                        chromaCB.commit()
                    }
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
                        // Chroma warp with halved luma vectors.
                        if let chromaWarpCB = queue
                            .makeCommandBuffer() {
                            encodeChromaWarp(
                                chromaWarpCB,
                                prevSlot: (index - 2) % 3,
                                curSlot: (index - 1) % 3,
                                nextSlot: slot)
                            chromaWarpCB.addCompletedHandler {
                                [weak self] cb in
                                guard let self = self else { return }
                                self.statsLock.lock()
                                self.record(
                                    &self.chromaWarpTimes,
                                    cb.gpuEndTime - cb.gpuStartTime)
                                self.statsLock.unlock()
                            }
                            chromaWarpCB.commit()
                        }
                        displayBuffer = outMC
                        displayCbBuffer = cbOutMC
                        displayCrBuffer = crOutMC
                        displayHeight = PipelineRenderer.frameHeight
                    } else {
                        displayBuffer = bobbedBuffer
                        displayCbBuffer = cbBobbedBuffer
                        displayCrBuffer = crBobbedBuffer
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
            uvScale: scale, uvOffset: offset,
            colorMode: colorMode, pad0: 0, pad1: 0, pad2: 0)
        encoder.setRenderPipelineState(renderPipeline)
        encoder.setFragmentBuffer(displayBuffer, offset: 0, index: 0)
        encoder.setFragmentBuffer(displayCbBuffer, offset: 0, index: 1)
        encoder.setFragmentBuffer(displayCrBuffer, offset: 0, index: 2)
        encoder.setFragmentBytes(
            &renderParams, length: MemoryLayout<RenderParams>.stride,
            index: 3)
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
                Text("連続再生パイプライン v0.8.1")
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
            Text("TSはlibavcodecでSWデコードし、nnediボブ→動き補償"
                + "（1フレーム遅延）→カラー表示。音声はAAC等を"
                + "pts同期で再生（内蔵TSは1秒周期のビープ）。"
                + "EOFでループ。色差・垂直位相は素朴ボブの割り切り。")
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
