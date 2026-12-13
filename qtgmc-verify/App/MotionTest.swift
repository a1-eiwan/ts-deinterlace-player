import Foundation
import Metal

/// Motion estimation prototype (v0.3.0, optimized in v0.4.0):
/// hierarchical block matching plus a minimal motion-compensated
/// temporal average, as the next QTGMC-lite component after nnedi.
/// Luma only, integer-pixel vectors. v0.4.0: frames stored as half,
/// center-out candidate order with exact early termination of SAD,
/// packed_half4 row loads for interior windows. Search geometry and
/// full-resolution step 1 are unchanged (step 2 subsampling was
/// simulated and rejected: exact-match rate 98% -> about 65%).
///
/// Synthetic scene with known ground-truth motion, generated in-app:
///  - background panning at (+6, +2) px/frame, with a large flat
///    rectangle anchored to the background (estimation-ambiguous)
///  - circle moving at (-10, +4) px/frame
///  - rectangle moving at (+14, -6) px/frame
/// Frames prev/cur/next carry independent noise (sigma about 8);
/// the clean current frame is the RMSE reference, so temporal
/// averaging has something real to gain.
enum MotionScene {
    static let width = 1920
    static let height = 1088 // 1080 padded to a multiple of 16
    static let displayHeight = 1080
    static let blockSize = 16
    static let blocksX = width / blockSize   // 120
    static let blocksY = height / blockSize  // 68

    // Screen velocities in px/frame per layer label.
    // 0 background, 1 circle, 2 rectangle, 3 flat (background motion)
    static let velocities: [(Int, Int)] = [(6, 2), (-10, 4), (14, -6), (6, 2)]

    struct Frames {
        var prev: [Float]
        var cur: [Float]
        var next: [Float]
        var cleanCur: [Float]
        var labelPrev: [UInt8]
        var labelCur: [UInt8]
        var labelNext: [UInt8]
    }

    private static func hash01(_ x: Int, _ y: Int, _ seed: Int) -> Double {
        var h = UInt32(bitPattern: Int32(truncatingIfNeeded: x)) &* 374761393
        h = h &+ UInt32(bitPattern: Int32(truncatingIfNeeded: y)) &* 668265263
        h = h &+ UInt32(bitPattern: Int32(truncatingIfNeeded: seed)) &* 974634211
        h = (h ^ (h >> 13)) &* 1274126177
        h = h ^ (h >> 16)
        return Double(h & 0xffff) / 65535.0
    }

    private static func texture(_ wx: Double, _ wy: Double,
                                _ seed: Int) -> Double {
        var v = 110.0 + 45.0 * sin(wx / 37.0 + Double(seed))
            * cos(wy / 29.0 - Double(seed))
        v += 28.0 * sin((wx + 2.0 * wy) / 11.0 + 2.0 * Double(seed))
        v += 18.0 * sin((2.0 * wx - wy) / 5.3)
        let cellX = Int(floor(wx / 6.0))
        let cellY = Int(floor(wy / 6.0))
        v += (hash01(cellX, cellY, seed) - 0.5) * 95.0
        v += 6.0 * sin(wx / 2.7 + wy / 3.9)
        return v
    }

    private static func noise(_ x: Int, _ y: Int, _ t: Int) -> Double {
        // Sum of 4 uniforms, scaled to sigma about 8.
        var sum = 0.0
        for k in 0..<4 {
            sum += hash01(x * 4 + k, y, 5000 + t * 131)
        }
        return (sum - 2.0) * 13.86
    }

    private static func makeFrame(t: Int)
        -> (clean: [Float], noisy: [Float], label: [UInt8]) {
        var clean = [Float](repeating: 0, count: width * height)
        var noisy = [Float](repeating: 0, count: width * height)
        var label = [UInt8](repeating: 0, count: width * height)
        let bg = velocities[0]
        let obj1 = velocities[1]
        let obj2 = velocities[2]
        let center1X = 600.0 + Double(obj1.0 * t)
        let center1Y = 400.0 + Double(obj1.1 * t)
        let center2X = 1360.0 + Double(obj2.0 * t)
        let center2Y = 720.0 + Double(obj2.1 * t)
        for y in 0..<height {
            for x in 0..<width {
                let wx = Double(x - bg.0 * t)
                let wy = Double(y - bg.1 * t)
                var v = texture(wx, wy, 1)
                var lab: UInt8 = 0
                if wx > 160.0 && wx < 600.0 && wy > 720.0 && wy < 1000.0 {
                    v = 150.0
                    lab = 3
                }
                let d1x = Double(x) - center1X
                let d1y = Double(y) - center1Y
                if d1x * d1x + d1y * d1y < 220.0 * 220.0 {
                    v = texture(Double(x - obj1.0 * t),
                                Double(y - obj1.1 * t), 7) + 30.0
                    lab = 1
                }
                if abs(Double(x) - center2X) < 300.0
                    && abs(Double(y) - center2Y) < 180.0 {
                    v = texture(Double(x - obj2.0 * t),
                                Double(y - obj2.1 * t), 13) - 25.0
                    lab = 2
                }
                let clamped = min(255.0, max(0.0, v))
                let index = y * width + x
                clean[index] = Float(clamped)
                noisy[index] = Float(min(255.0, max(0.0,
                    clamped + noise(x, y, t))))
                label[index] = lab
            }
        }
        return (clean, noisy, label)
    }

    static func makeFrames() -> Frames {
        let prev = makeFrame(t: -1)
        let cur = makeFrame(t: 0)
        let next = makeFrame(t: 1)
        return Frames(prev: prev.noisy, cur: cur.noisy, next: next.noisy,
                      cleanCur: cur.clean,
                      labelPrev: prev.label, labelCur: cur.label,
                      labelNext: next.label)
    }
}

/// Metal runner for the motion estimation prototype. Buffers are
/// preallocated for 1920x1088 and reused across benchmark runs.
final class MotionEngine {
    struct Params {
        var width: UInt32
        var height: UInt32
        var blocksX: UInt32
        var blocksY: UInt32
        var radius: UInt32
        var step: UInt32
        var useParent: UInt32
        var lambda: Float
    }

    struct Result {
        var vecPrev: [(Int, Int)]
        var vecNext: [(Int, Int)]
        var mcAverage: [Float]
        var simpleAverage: [Float]
        var gpuSeconds: Double
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let downsamplePipeline: MTLComputePipelineState
    private let estimatePipeline: MTLComputePipelineState
    private let warpPipeline: MTLComputePipelineState

    // Pyramid frame buffers per input frame: level 0, 1, 2.
    private var curLevels: [MTLBuffer] = []
    private var prevLevels: [MTLBuffer] = []
    private var nextLevels: [MTLBuffer] = []
    // Vector + SAD buffers per level, per direction.
    private var vecPrevLevels: [MTLBuffer] = []
    private var vecNextLevels: [MTLBuffer] = []
    private var sadPrevLevels: [MTLBuffer] = []
    private var sadNextLevels: [MTLBuffer] = []
    private let outMC: MTLBuffer
    private let outSimple: MTLBuffer
    private let dummyParent: MTLBuffer

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw NNEDIWeightsError.unsupported("Metal device unavailable")
        }
        self.device = device
        self.queue = queue
        let library = try device.makeDefaultLibrary(bundle: .main)
        guard let downFn = library.makeFunction(name: "motionDownsample2x"),
              let estFn = library.makeFunction(name: "motionEstimate"),
              let warpFn = library.makeFunction(name: "motionWarpAverage")
        else {
            throw NNEDIWeightsError.unsupported("motion functions not found")
        }
        downsamplePipeline = try device.makeComputePipelineState(function: downFn)
        estimatePipeline = try device.makeComputePipelineState(function: estFn)
        warpPipeline = try device.makeComputePipelineState(function: warpFn)

        func makeBuffer(_ count: Int, _ elementSize: Int) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(
                length: count * elementSize, options: .storageModeShared)
            else {
                throw NNEDIWeightsError.unsupported("motion buffer allocation")
            }
            return buffer
        }
        let floatSize = MemoryLayout<Float>.stride
        let halfSize = MemoryLayout<Float16>.stride
        let uintSize = MemoryLayout<UInt32>.stride
        for level in 0..<3 {
            let w = MotionScene.width >> level
            let h = MotionScene.height >> level
            curLevels.append(try makeBuffer(w * h, halfSize))
            prevLevels.append(try makeBuffer(w * h, halfSize))
            nextLevels.append(try makeBuffer(w * h, halfSize))
            let blocks = (w / 16) * (h / 16)
            vecPrevLevels.append(try makeBuffer(blocks, uintSize))
            vecNextLevels.append(try makeBuffer(blocks, uintSize))
            sadPrevLevels.append(try makeBuffer(blocks, floatSize))
            sadNextLevels.append(try makeBuffer(blocks, floatSize))
        }
        outMC = try makeBuffer(MotionScene.width * MotionScene.height, floatSize)
        outSimple = try makeBuffer(MotionScene.width * MotionScene.height,
                                   floatSize)
        dummyParent = try makeBuffer(1, uintSize)
    }

    private func upload(_ pixels: [Float], to buffer: MTLBuffer) {
        // Frames are stored as half on the GPU (v0.4.0). Conversion
        // happens here, outside the measured GPU time, as frame
        // upload already did in v0.3.0.
        let pointer = buffer.contents()
            .bindMemory(to: Float16.self, capacity: pixels.count)
        for i in 0..<pixels.count {
            pointer[i] = Float16(pixels[i])
        }
    }

    private func encodeDownsample(_ commandBuffer: MTLCommandBuffer,
                                  src: MTLBuffer, dst: MTLBuffer,
                                  srcWidth: Int, srcHeight: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder()
        else { return }
        var params = Params(width: UInt32(srcWidth),
                            height: UInt32(srcHeight),
                            blocksX: 0, blocksY: 0, radius: 0, step: 1,
                            useParent: 0, lambda: 0)
        encoder.setComputePipelineState(downsamplePipeline)
        encoder.setBuffer(src, offset: 0, index: 0)
        encoder.setBuffer(dst, offset: 0, index: 1)
        encoder.setBytes(&params, length: MemoryLayout<Params>.stride,
                         index: 2)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: (srcWidth / 2 + 15) / 16,
                           height: (srcHeight / 2 + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
    }

    private func encodeEstimateLevel(_ commandBuffer: MTLCommandBuffer,
                                     cur: MTLBuffer, ref: MTLBuffer,
                                     parent: MTLBuffer, outVec: MTLBuffer,
                                     outSad: MTLBuffer, level: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder()
        else { return }
        let w = MotionScene.width >> level
        let h = MotionScene.height >> level
        let radius: UInt32 = level == 2 ? 8 : 2
        let step: UInt32 = level == 0 ? 1 : 2
        var params = Params(width: UInt32(w), height: UInt32(h),
                            blocksX: UInt32(w / 16),
                            blocksY: UInt32(h / 16),
                            radius: radius, step: step,
                            useParent: level == 2 ? 0 : 1,
                            lambda: 8.0)
        encoder.setComputePipelineState(estimatePipeline)
        encoder.setBuffer(cur, offset: 0, index: 0)
        encoder.setBuffer(ref, offset: 0, index: 1)
        encoder.setBuffer(parent, offset: 0, index: 2)
        encoder.setBuffer(outVec, offset: 0, index: 3)
        encoder.setBuffer(outSad, offset: 0, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<Params>.stride,
                         index: 5)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: (w / 16 + 15) / 16,
                           height: (h / 16 + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
    }

    private func encodeEstimation(_ commandBuffer: MTLCommandBuffer) {
        // Pyramids for cur / prev / next.
        let levelSets = [curLevels, prevLevels, nextLevels]
        for levels in levelSets {
            encodeDownsample(commandBuffer, src: levels[0], dst: levels[1],
                             srcWidth: MotionScene.width,
                             srcHeight: MotionScene.height)
            encodeDownsample(commandBuffer, src: levels[1], dst: levels[2],
                             srcWidth: MotionScene.width / 2,
                             srcHeight: MotionScene.height / 2)
        }
        // Estimate cur->prev and cur->next, coarse to fine.
        for level in [2, 1, 0] {
            let parentPrev = level == 2 ? dummyParent : vecPrevLevels[level + 1]
            let parentNext = level == 2 ? dummyParent : vecNextLevels[level + 1]
            encodeEstimateLevel(commandBuffer, cur: curLevels[level],
                                ref: prevLevels[level], parent: parentPrev,
                                outVec: vecPrevLevels[level],
                                outSad: sadPrevLevels[level], level: level)
            encodeEstimateLevel(commandBuffer, cur: curLevels[level],
                                ref: nextLevels[level], parent: parentNext,
                                outVec: vecNextLevels[level],
                                outSad: sadNextLevels[level], level: level)
        }
    }

    private func encodeWarp(_ commandBuffer: MTLCommandBuffer) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder()
        else { return }
        var params = Params(width: UInt32(MotionScene.width),
                            height: UInt32(MotionScene.height),
                            blocksX: UInt32(MotionScene.blocksX),
                            blocksY: UInt32(MotionScene.blocksY),
                            radius: 0, step: 1, useParent: 0, lambda: 0)
        encoder.setComputePipelineState(warpPipeline)
        encoder.setBuffer(curLevels[0], offset: 0, index: 0)
        encoder.setBuffer(prevLevels[0], offset: 0, index: 1)
        encoder.setBuffer(nextLevels[0], offset: 0, index: 2)
        encoder.setBuffer(vecPrevLevels[0], offset: 0, index: 3)
        encoder.setBuffer(vecNextLevels[0], offset: 0, index: 4)
        encoder.setBuffer(sadPrevLevels[0], offset: 0, index: 5)
        encoder.setBuffer(sadNextLevels[0], offset: 0, index: 6)
        encoder.setBuffer(outMC, offset: 0, index: 7)
        encoder.setBuffer(outSimple, offset: 0, index: 8)
        encoder.setBytes(&params, length: MemoryLayout<Params>.stride,
                         index: 9)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: (MotionScene.width + 15) / 16,
                           height: (MotionScene.height + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
    }

    private func loadFrames(_ frames: MotionScene.Frames) {
        upload(frames.cur, to: curLevels[0])
        upload(frames.prev, to: prevLevels[0])
        upload(frames.next, to: nextLevels[0])
    }

    private func readVectors(_ buffer: MTLBuffer) -> [(Int, Int)] {
        let count = MotionScene.blocksX * MotionScene.blocksY
        let pointer = buffer.contents()
            .bindMemory(to: UInt32.self, capacity: count)
        var vectors: [(Int, Int)] = []
        vectors.reserveCapacity(count)
        for i in 0..<count {
            let packed = pointer[i]
            var dx = Int(packed & 0xffff)
            var dy = Int((packed >> 16) & 0xffff)
            if dx >= 32768 { dx -= 65536 }
            if dy >= 32768 { dy -= 65536 }
            vectors.append((dx, dy))
        }
        return vectors
    }

    private func readPixels(_ buffer: MTLBuffer) -> [Float] {
        let count = MotionScene.width * MotionScene.height
        let pointer = buffer.contents()
            .bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    /// One full run: estimation both directions + warp average.
    func run(frames: MotionScene.Frames) throws -> Result {
        loadFrames(frames)
        guard let commandBuffer = queue.makeCommandBuffer() else {
            throw NNEDIWeightsError.unsupported("command buffer")
        }
        encodeEstimation(commandBuffer)
        encodeWarp(commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }
        return Result(vecPrev: readVectors(vecPrevLevels[0]),
                      vecNext: readVectors(vecNextLevels[0]),
                      mcAverage: readPixels(outMC),
                      simpleAverage: readPixels(outSimple),
                      gpuSeconds: commandBuffer.gpuEndTime
                          - commandBuffer.gpuStartTime)
    }

    /// Repeated dispatch on pre-uploaded frames.
    /// includeWarp=false measures estimation only (pyramids + search,
    /// both directions); true adds the warp average.
    func benchmark(frames: MotionScene.Frames, includeWarp: Bool,
                   warmup: Int, iterations: Int) throws -> [Double] {
        loadFrames(frames)
        var times: [Double] = []
        for i in 0..<(warmup + iterations) {
            guard let commandBuffer = queue.makeCommandBuffer() else {
                throw NNEDIWeightsError.unsupported("command buffer")
            }
            encodeEstimation(commandBuffer)
            if includeWarp {
                encodeWarp(commandBuffer)
            }
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            if i >= warmup {
                times.append(commandBuffer.gpuEndTime
                             - commandBuffer.gpuStartTime)
            }
        }
        return times
    }
}
