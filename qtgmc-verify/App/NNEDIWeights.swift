import Foundation

/// nnedi3_weights.bin parser, following FFmpeg libavfilter/vf_nnedi.c
/// `read_weights()` + `subtract_mean_*()` exactly.
///
/// File layout (little-endian float32, no header, 13,574,928 bytes):
///   prescreener[0] old: 252 floats
///   prescreener[1...3] new levels 0...2: 280 floats each (shuffled, unshuffled here)
///   predictor[etype 0...1][nnsIdx 0...4][nsizeIdx 0...6]:
///     softmax_q1, elliott_q1, softmax_bias_q1, elliott_bias_q1,
///     softmax_q2, elliott_q2, softmax_bias_q2, elliott_bias_q2
///
/// NOTE: unverified on device (no Metal/Swift toolchain in the dev VM).
/// Logic mirrors tools/parse_weights.py + tools/cpu_reference.py, which
/// are verified against the real weights file.
struct NNEDIConfig {
    var etype: Int = 0        // 0 = abs error, 1 = squared error
    var nnsIdx: Int = 1       // 0...4 -> 16,32,64,128,256 neurons
    var nsizeIdx: Int = 6     // 0...6 -> patch sizes below
    var pscrn: Int = 2        // 0 = none, 2...4 = new prescreener levels 0...2
    var qual: Int = 1         // prototype supports qual=1 only

    static let xdimTable = [8, 16, 32, 48, 8, 16, 32]
    static let ydimTable = [6, 6, 6, 6, 4, 4, 4]
    static let nnsTable = [16, 32, 64, 128, 256]
    var xdim: Int { Self.xdimTable[nsizeIdx] }
    var ydim: Int { Self.ydimTable[nsizeIdx] }
    var nns: Int { Self.nnsTable[nnsIdx] }
    var filterSize: Int { xdim * ydim }
}

enum NNEDIWeightsError: Error {
    case badSize(Int)
    case unsupported(String)
}

struct NNEDIWeights {
    /// Packed for Metal: kernel_l0[4][64], bias_l0[4], kernel_l1[4][4], bias_l1[4]
    /// (empty when pscrn == 0). Already mean-subtracted / scaled by 1/127.5.
    let prescreenerPacked: [Float]
    /// Packed for Metal: softmax_q1[nns*fs], elliott_q1[nns*fs],
    /// softmax_bias_q1[nns], elliott_bias_q1[nns]. Already mean-subtracted.
    let predictorPacked: [Float]
    let config: NNEDIConfig

    static let expectedBytes = 13_574_928

    init(data: Data, config: NNEDIConfig) throws {
        guard data.count == Self.expectedBytes else {
            throw NNEDIWeightsError.badSize(data.count)
        }
        guard config.qual == 1 else {
            throw NNEDIWeightsError.unsupported("qual=2 not in prototype")
        }
        guard config.pscrn == 0 || (2...4).contains(config.pscrn) else {
            throw NNEDIWeightsError.unsupported("old prescreener (pscrn=1) not in prototype")
        }
        // Little-endian float32 file; iOS devices are little-endian.
        let floats: [Float] = data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Float.self))
        }
        var pos = 0
        func take(_ n: Int) -> [Float] {
            defer { pos += n }
            return Array(floats[pos..<(pos + n)])
        }

        // --- prescreeners: walk all, keep the selected new one ---
        _ = take(252) // old prescreener
        var prescreenerPacked: [Float] = []
        for level in 0..<3 {
            let shuffled0 = take(4 * 64)
            let bias0 = take(4)
            let shuffled1 = take(4 * 4)
            let bias1 = take(4)
            if config.pscrn == level + 2 {
                var kernel0 = [Float](repeating: 0, count: 4 * 64)
                for n in 0..<4 {
                    for k in 0..<64 {
                        kernel0[n * 64 + k] = shuffled0[(k / 8) * 32 + n * 8 + k % 8]
                    }
                    // subtract_mean_new: (w - mean(row)) / 127.5
                    let mean = (0..<64).reduce(Float(0)) { $0 + kernel0[n * 64 + $1] } / 64
                    for k in 0..<64 {
                        kernel0[n * 64 + k] = (kernel0[n * 64 + k] - mean) / 127.5
                    }
                }
                var kernel1 = [Float](repeating: 0, count: 4 * 4)
                for n in 0..<4 {
                    for k in 0..<4 { kernel1[n * 4 + k] = shuffled1[k * 4 + n] }
                }
                prescreenerPacked = kernel0 + bias0 + kernel1 + bias1
            }
        }

        // --- predictors: walk in file order, keep selected model ---
        var predictorPacked: [Float] = []
        for etype in 0..<2 {
            for nnsIdx in 0..<5 {
                for nsizeIdx in 0..<7 {
                    let nns = NNEDIConfig.nnsTable[nnsIdx]
                    let fs = NNEDIConfig.xdimTable[nsizeIdx] * NNEDIConfig.ydimTable[nsizeIdx]
                    var sm1 = take(nns * fs); var el1 = take(nns * fs)
                    var smb1 = take(nns); let elb1 = take(nns)
                    _ = take(nns * fs); _ = take(nns * fs) // q2 weights
                    _ = take(nns); _ = take(nns)           // q2 biases
                    if etype == config.etype && nnsIdx == config.nnsIdx
                        && nsizeIdx == config.nsizeIdx {
                        Self.subtractMeanPredictor(softmax: &sm1, elliott: &el1,
                                                   softmaxBias: &smb1, nns: nns, fs: fs)
                        predictorPacked = sm1 + el1 + smb1 + elb1
                    }
                }
            }
        }
        precondition(pos == floats.count, "weights parse must consume whole file")
        self.prescreenerPacked = prescreenerPacked
        self.predictorPacked = predictorPacked
        self.config = config
    }

    /// FFmpeg subtract_mean_predictor (one quality set).
    private static func subtractMeanPredictor(softmax: inout [Float],
                                              elliott: inout [Float],
                                              softmaxBias: inout [Float],
                                              nns: Int, fs: Int) {
        var smMeans = [Double](repeating: 0, count: nns)
        var elMeans = [Double](repeating: 0, count: nns)
        var meanFilter = [Double](repeating: 0, count: fs)
        for nn in 0..<nns {
            smMeans[nn] = (0..<fs).reduce(0.0) { $0 + Double(softmax[nn * fs + $1]) } / Double(fs)
            elMeans[nn] = (0..<fs).reduce(0.0) { $0 + Double(elliott[nn * fs + $1]) } / Double(fs)
            for k in 0..<fs {
                meanFilter[k] += Double(softmax[nn * fs + k]) - smMeans[nn]
            }
        }
        for k in 0..<fs { meanFilter[k] /= Double(nns) }
        let meanBias = softmaxBias.reduce(0.0) { $0 + Double($1) } / Double(nns)
        for nn in 0..<nns {
            for k in 0..<fs {
                softmax[nn * fs + k] -= Float(smMeans[nn] + meanFilter[k])
                elliott[nn * fs + k] -= Float(elMeans[nn])
            }
            softmaxBias[nn] -= Float(meanBias)
        }
    }
}
