import Foundation
import Metal

/// Metal runner for the nnedi3 verification app: one kept field plane
/// (Float, 0...255) in, one deinterlaced frame plane out.
/// Output height = fieldHeight * 2 (1920x540 field -> 1920x1080 frame).
/// Naive single-kernel version WITHOUT prescreener compaction:
/// measured GPU time is an upper bound, not the achievable speed.
final class NNEDIMetalEngine {
    struct Params {
        var width: UInt32
        var fieldHeight: UInt32
        var xdim: UInt32
        var ydim: UInt32
        var nns: UInt32
        var pscrnEnabled: UInt32
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let deinterlacePipeline: MTLComputePipelineState
    private let copyPipeline: MTLComputePipelineState
    private let prescreenerBuffer: MTLBuffer
    private let predictorBuffer: MTLBuffer
    let config: NNEDIConfig
    let prescreenerPacked: [Float]

    init(weights: NNEDIWeights) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw NNEDIWeightsError.unsupported("Metal device unavailable")
        }
        self.device = device
        self.queue = queue
        self.config = weights.config
        self.prescreenerPacked = weights.prescreenerPacked

        let library = try device.makeDefaultLibrary(bundle: .main)
        guard let deinterlaceFn = library.makeFunction(name: "nnediDeinterlace"),
              let copyFn = library.makeFunction(name: "copyKeptLines") else {
            throw NNEDIWeightsError.unsupported("Metal functions not found")
        }
        deinterlacePipeline = try device.makeComputePipelineState(function: deinterlaceFn)
        copyPipeline = try device.makeComputePipelineState(function: copyFn)

        let prescreener = weights.prescreenerPacked.isEmpty
            ? [Float(0)] : weights.prescreenerPacked
        guard let pBuf = device.makeBuffer(
            bytes: prescreener,
            length: prescreener.count * MemoryLayout<Float>.stride,
            options: .storageModeShared),
              let wBuf = device.makeBuffer(
            bytes: weights.predictorPacked,
            length: weights.predictorPacked.count * MemoryLayout<Float>.stride,
            options: .storageModeShared) else {
            throw NNEDIWeightsError.unsupported("weight buffer allocation failed")
        }
        prescreenerBuffer = pBuf
        predictorBuffer = wBuf
    }

    private func makeParams(width: Int, fieldHeight: Int) -> Params {
        return Params(width: UInt32(width),
                      fieldHeight: UInt32(fieldHeight),
                      xdim: UInt32(config.xdim),
                      ydim: UInt32(config.ydim),
                      nns: UInt32(config.nns),
                      pscrnEnabled: config.pscrn == 0 ? 0 : 1)
    }

    private func encode(commandBuffer: MTLCommandBuffer,
                        fieldBuffer: MTLBuffer,
                        outputBuffer: MTLBuffer,
                        params: inout Params,
                        width: Int, fieldHeight: Int) {
        let jobs: [(MTLComputePipelineState, Int)] = [
            (copyPipeline, fieldHeight),
            (deinterlacePipeline, fieldHeight)
        ]
        for job in jobs {
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
            encoder.setComputePipelineState(job.0)
            encoder.setBuffer(fieldBuffer, offset: 0, index: 0)
            encoder.setBuffer(outputBuffer, offset: 0, index: 1)
            encoder.setBuffer(prescreenerBuffer, offset: 0, index: 2)
            encoder.setBuffer(predictorBuffer, offset: 0, index: 3)
            encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 4)
            let group = MTLSize(width: 16, height: 16, depth: 1)
            let grid = MTLSize(width: (width + 15) / 16,
                               height: (job.1 + 15) / 16, depth: 1)
            encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
            encoder.endEncoding()
        }
    }

    /// field: row-major kept field, width * fieldHeight floats in 0...255.
    /// Returns (output, gpuSeconds, wallSeconds). Output height = fieldHeight*2.
    func deinterlace(field: [Float], width: Int, fieldHeight: Int)
        throws -> (output: [Float], gpuSeconds: Double, wallSeconds: Double) {
        precondition(field.count == width * fieldHeight)
        let outputHeight = fieldHeight * 2
        guard let fieldBuffer = device.makeBuffer(
            bytes: field, length: field.count * MemoryLayout<Float>.stride,
            options: .storageModeShared),
              let outputBuffer = device.makeBuffer(
            length: width * outputHeight * MemoryLayout<Float>.stride,
            options: .storageModeShared),
              let commandBuffer = queue.makeCommandBuffer() else {
            throw NNEDIWeightsError.unsupported("buffer allocation failed")
        }
        var params = makeParams(width: width, fieldHeight: fieldHeight)
        encode(commandBuffer: commandBuffer, fieldBuffer: fieldBuffer,
               outputBuffer: outputBuffer, params: &params,
               width: width, fieldHeight: fieldHeight)
        let start = Date()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let wall = Date().timeIntervalSince(start)
        if let error = commandBuffer.error { throw error }
        let gpu = commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
        let count = width * outputHeight
        let pointer = outputBuffer.contents().bindMemory(to: Float.self, capacity: count)
        let output = Array(UnsafeBufferPointer(start: pointer, count: count))
        return (output, gpu, wall)
    }

    /// Repeated dispatch on pre-allocated buffers.
    /// Returns per-run GPU seconds (warmup runs excluded).
    func benchmark(field: [Float], width: Int, fieldHeight: Int,
                   warmup: Int, iterations: Int) throws -> [Double] {
        precondition(field.count == width * fieldHeight)
        let outputHeight = fieldHeight * 2
        guard let fieldBuffer = device.makeBuffer(
            bytes: field, length: field.count * MemoryLayout<Float>.stride,
            options: .storageModeShared),
              let outputBuffer = device.makeBuffer(
            length: width * outputHeight * MemoryLayout<Float>.stride,
            options: .storageModeShared) else {
            throw NNEDIWeightsError.unsupported("buffer allocation failed")
        }
        var params = makeParams(width: width, fieldHeight: fieldHeight)
        var times: [Double] = []
        for i in 0..<(warmup + iterations) {
            guard let commandBuffer = queue.makeCommandBuffer() else {
                throw NNEDIWeightsError.unsupported("command buffer")
            }
            encode(commandBuffer: commandBuffer, fieldBuffer: fieldBuffer,
                   outputBuffer: outputBuffer, params: &params,
                   width: width, fieldHeight: fieldHeight)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            if i >= warmup {
                times.append(commandBuffer.gpuEndTime - commandBuffer.gpuStartTime)
            }
        }
        return times
    }
}
