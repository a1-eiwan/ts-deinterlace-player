import Foundation
import Metal

/// Metal runner for the nnedi3 verification app: one kept field plane
/// (Float, 0...255) in, one deinterlaced frame plane out.
/// Output height = fieldHeight * 2 (1920x540 field -> 1920x1080 frame).
///
/// Two modes, switchable for comparison:
///  - naive: single kernel, one thread per missing-line pixel.
///    SIMD divergence makes its GPU time an upper bound.
///  - compact: two-pass compaction. Pass 1 prescreens, writes cubic
///    pixels and appends predictor pixel coordinates to a list
///    (per-threadgroup block reservation). Pass 2 runs the predictor
///    only for listed pixels via indirect dispatch.
///    v0.4.0 optimized path: pass 1 shares the prescreener state
///    across each 4-pixel group; pass 2 uses transposed half
///    weights with float accumulation (default config only).
final class NNEDIMetalEngine {
    enum Mode {
        case naive
        case compact
    }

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
    private let prescreenCompactPipeline: MTLComputePipelineState
    private let prescreenCompact4Pipeline: MTLComputePipelineState
    private let makeArgsPipeline: MTLComputePipelineState
    private let predictListPipeline: MTLComputePipelineState
    private let predictListOptPipeline: MTLComputePipelineState
    private let copy4Pipeline: MTLComputePipelineState
    private let prescreenerBuffer: MTLBuffer
    private let predictorBuffer: MTLBuffer
    // Optimized predictor (v0.4.0), only for the default config
    // (xdim 32, ydim 4, nns 32): transposed half weights + float biases.
    private let predictorHalfBuffer: MTLBuffer?
    private let predictorBiasBuffer: MTLBuffer?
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
              let copyFn = library.makeFunction(name: "copyKeptLines"),
              let copy4Fn = library.makeFunction(name: "copyKeptLines4"),
              let compactFn = library.makeFunction(name: "nnediPrescreenCompact"),
              let compact4Fn = library.makeFunction(name: "nnediPrescreenCompact4"),
              let argsFn = library.makeFunction(name: "nnediMakeIndirectArgs"),
              let predictFn = library.makeFunction(name: "nnediPredictList"),
              let predictOptFn = library.makeFunction(name: "nnediPredictListOpt") else {
            throw NNEDIWeightsError.unsupported("Metal functions not found")
        }
        deinterlacePipeline = try device.makeComputePipelineState(function: deinterlaceFn)
        copyPipeline = try device.makeComputePipelineState(function: copyFn)
        copy4Pipeline = try device.makeComputePipelineState(function: copy4Fn)
        prescreenCompactPipeline = try device.makeComputePipelineState(function: compactFn)
        prescreenCompact4Pipeline = try device.makeComputePipelineState(function: compact4Fn)
        makeArgsPipeline = try device.makeComputePipelineState(function: argsFn)
        predictListPipeline = try device.makeComputePipelineState(function: predictFn)
        predictListOptPipeline = try device.makeComputePipelineState(function: predictOptFn)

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

        // Build the optimized predictor weights: transpose the
        // [neuron][k] float matrices to [k][neuron] half layout so
        // the kernel streams weights sequentially per patch element.
        // Half weights with float accumulation: simulated max output
        // error about 0.15 gray levels vs the float predictor.
        if weights.config.xdim == 32 && weights.config.ydim == 4
            && weights.config.nns == 32 {
            let fs = 128
            let nns = 32
            let packed = weights.predictorPacked
            var halfBits = [UInt16](repeating: 0, count: 2 * fs * nns)
            for matrix in 0..<2 {
                for nn in 0..<nns {
                    for k in 0..<fs {
                        let v = packed[matrix * nns * fs + nn * fs + k]
                        halfBits[matrix * fs * nns + k * nns + nn] =
                            Float16(v).bitPattern
                    }
                }
            }
            let biases = Array(packed[(2 * nns * fs)..<(2 * nns * fs + 2 * nns)])
            predictorHalfBuffer = device.makeBuffer(
                bytes: halfBits,
                length: halfBits.count * MemoryLayout<UInt16>.stride,
                options: .storageModeShared)
            predictorBiasBuffer = device.makeBuffer(
                bytes: biases,
                length: biases.count * MemoryLayout<Float>.stride,
                options: .storageModeShared)
        } else {
            predictorHalfBuffer = nil
            predictorBiasBuffer = nil
        }
    }

    private func makeParams(width: Int, fieldHeight: Int) -> Params {
        return Params(width: UInt32(width),
                      fieldHeight: UInt32(fieldHeight),
                      xdim: UInt32(config.xdim),
                      ydim: UInt32(config.ydim),
                      nns: UInt32(config.nns),
                      pscrnEnabled: config.pscrn == 0 ? 0 : 1)
    }

    /// Scratch buffers for the compaction path, sized for one frame.
    private struct CompactBuffers {
        let list: MTLBuffer
        let counter: MTLBuffer
        let indirectArgs: MTLBuffer
    }

    private func makeCompactBuffers(width: Int, fieldHeight: Int) throws -> CompactBuffers {
        let maxEntries = width * fieldHeight
        guard let list = device.makeBuffer(
            length: maxEntries * MemoryLayout<UInt32>.stride,
            options: .storageModeShared),
              let counter = device.makeBuffer(
            length: MemoryLayout<UInt32>.stride,
            options: .storageModeShared),
              let args = device.makeBuffer(
            length: 3 * MemoryLayout<UInt32>.stride,
            options: .storageModeShared) else {
            throw NNEDIWeightsError.unsupported("compact buffer allocation failed")
        }
        return CompactBuffers(list: list, counter: counter, indirectArgs: args)
    }

    private func encodeCopy(commandBuffer: MTLCommandBuffer,
                            fieldBuffer: MTLBuffer,
                            outputBuffer: MTLBuffer,
                            params: inout Params,
                            width: Int, fieldHeight: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        let useCopy4 = width % 4 == 0
        encoder.setComputePipelineState(useCopy4 ? copy4Pipeline : copyPipeline)
        encoder.setBuffer(fieldBuffer, offset: 0, index: 0)
        encoder.setBuffer(outputBuffer, offset: 0, index: 1)
        encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 4)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let gridWidth = useCopy4 ? (width / 4 + 15) / 16 : (width + 15) / 16
        let grid = MTLSize(width: gridWidth,
                           height: (fieldHeight + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
    }

    private func encodeNaive(commandBuffer: MTLCommandBuffer,
                             fieldBuffer: MTLBuffer,
                             outputBuffer: MTLBuffer,
                             params: inout Params,
                             width: Int, fieldHeight: Int) {
        encodeCopy(commandBuffer: commandBuffer, fieldBuffer: fieldBuffer,
                   outputBuffer: outputBuffer, params: &params,
                   width: width, fieldHeight: fieldHeight)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(deinterlacePipeline)
        encoder.setBuffer(fieldBuffer, offset: 0, index: 0)
        encoder.setBuffer(outputBuffer, offset: 0, index: 1)
        encoder.setBuffer(prescreenerBuffer, offset: 0, index: 2)
        encoder.setBuffer(predictorBuffer, offset: 0, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 4)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: (width + 15) / 16,
                           height: (fieldHeight + 15) / 16, depth: 1)
        encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        encoder.endEncoding()
    }

    private func encodeCompact(commandBuffer: MTLCommandBuffer,
                               fieldBuffer: MTLBuffer,
                               outputBuffer: MTLBuffer,
                               compact: CompactBuffers,
                               params: inout Params,
                               width: Int, fieldHeight: Int) {
        // Zero the predictor counter on the GPU (part of the measured
        // frame cost, as it would be in a real player).
        if let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.fill(buffer: compact.counter,
                      range: 0..<MemoryLayout<UInt32>.stride, value: 0)
            blit.endEncoding()
        }
        encodeCopy(commandBuffer: commandBuffer, fieldBuffer: fieldBuffer,
                   outputBuffer: outputBuffer, params: &params,
                   width: width, fieldHeight: fieldHeight)

        // Pass 1: prescreen + cubic + list append. The optimized
        // kernel handles one 4-pixel group per thread (shared
        // prescreener state) when the width allows it.
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            let useGroup4 = width % 4 == 0
            encoder.setComputePipelineState(
                useGroup4 ? prescreenCompact4Pipeline
                          : prescreenCompactPipeline)
            encoder.setBuffer(fieldBuffer, offset: 0, index: 0)
            encoder.setBuffer(outputBuffer, offset: 0, index: 1)
            encoder.setBuffer(prescreenerBuffer, offset: 0, index: 2)
            encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 4)
            encoder.setBuffer(compact.list, offset: 0, index: 5)
            encoder.setBuffer(compact.counter, offset: 0, index: 6)
            let total = useGroup4 ? (width / 4) * fieldHeight
                                  : width * fieldHeight
            let group = MTLSize(width: 256, height: 1, depth: 1)
            let grid = MTLSize(width: (total + 255) / 256, height: 1, depth: 1)
            encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
            encoder.endEncoding()
        }

        // Indirect dispatch arguments from the counter.
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(makeArgsPipeline)
            encoder.setBuffer(compact.counter, offset: 0, index: 6)
            encoder.setBuffer(compact.indirectArgs, offset: 0, index: 7)
            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            encoder.endEncoding()
        }

        // Pass 2: predictor for listed pixels only. Optimized kernel
        // (transposed half weights, float accumulation) when the
        // default config weights were prepared.
        if let encoder = commandBuffer.makeComputeCommandEncoder() {
            encoder.setComputePipelineState(
                predictorHalfBuffer != nil ? predictListOptPipeline
                                           : predictListPipeline)
            encoder.setBuffer(fieldBuffer, offset: 0, index: 0)
            encoder.setBuffer(outputBuffer, offset: 0, index: 1)
            encoder.setBuffer(predictorHalfBuffer ?? predictorBuffer,
                              offset: 0, index: 3)
            if let biasBuffer = predictorBiasBuffer {
                encoder.setBuffer(biasBuffer, offset: 0, index: 7)
            }
            encoder.setBytes(&params, length: MemoryLayout<Params>.stride, index: 4)
            encoder.setBuffer(compact.list, offset: 0, index: 5)
            encoder.setBuffer(compact.counter, offset: 0, index: 6)
            encoder.dispatchThreadgroups(indirectBuffer: compact.indirectArgs,
                                         indirectBufferOffset: 0,
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.endEncoding()
        }
    }

    private func encode(commandBuffer: MTLCommandBuffer,
                        fieldBuffer: MTLBuffer,
                        outputBuffer: MTLBuffer,
                        compact: CompactBuffers?,
                        mode: Mode,
                        params: inout Params,
                        width: Int, fieldHeight: Int) {
        switch mode {
        case .naive:
            encodeNaive(commandBuffer: commandBuffer, fieldBuffer: fieldBuffer,
                        outputBuffer: outputBuffer, params: &params,
                        width: width, fieldHeight: fieldHeight)
        case .compact:
            if let compact = compact {
                encodeCompact(commandBuffer: commandBuffer, fieldBuffer: fieldBuffer,
                              outputBuffer: outputBuffer, compact: compact,
                              params: &params, width: width, fieldHeight: fieldHeight)
            }
        }
    }

    /// field: row-major kept field, width * fieldHeight floats in 0...255.
    /// Returns (output, gpuSeconds, wallSeconds, predictorCount).
    /// predictorCount is the compaction list length, or -1 in naive mode.
    /// Output height = fieldHeight * 2.
    func deinterlace(field: [Float], width: Int, fieldHeight: Int, mode: Mode)
        throws -> (output: [Float], gpuSeconds: Double,
                   wallSeconds: Double, predictorCount: Int) {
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
        var compact: CompactBuffers? = nil
        if mode == .compact {
            compact = try makeCompactBuffers(width: width, fieldHeight: fieldHeight)
        }
        var params = makeParams(width: width, fieldHeight: fieldHeight)
        encode(commandBuffer: commandBuffer, fieldBuffer: fieldBuffer,
               outputBuffer: outputBuffer, compact: compact, mode: mode,
               params: &params, width: width, fieldHeight: fieldHeight)
        let start = Date()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        let wall = Date().timeIntervalSince(start)
        if let error = commandBuffer.error { throw error }
        let gpu = commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
        let count = width * outputHeight
        let pointer = outputBuffer.contents().bindMemory(to: Float.self, capacity: count)
        let output = Array(UnsafeBufferPointer(start: pointer, count: count))
        var predictorCount = -1
        if let compact = compact {
            let counterPointer = compact.counter.contents()
                .bindMemory(to: UInt32.self, capacity: 1)
            predictorCount = Int(counterPointer[0])
        }
        return (output, gpu, wall, predictorCount)
    }

    /// Repeated dispatch on pre-allocated buffers.
    /// Returns per-run GPU seconds (warmup runs excluded).
    func benchmark(field: [Float], width: Int, fieldHeight: Int, mode: Mode,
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
        var compact: CompactBuffers? = nil
        if mode == .compact {
            compact = try makeCompactBuffers(width: width, fieldHeight: fieldHeight)
        }
        var params = makeParams(width: width, fieldHeight: fieldHeight)
        var times: [Double] = []
        for i in 0..<(warmup + iterations) {
            guard let commandBuffer = queue.makeCommandBuffer() else {
                throw NNEDIWeightsError.unsupported("command buffer")
            }
            encode(commandBuffer: commandBuffer, fieldBuffer: fieldBuffer,
                   outputBuffer: outputBuffer, compact: compact, mode: mode,
                   params: &params, width: width, fieldHeight: fieldHeight)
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
