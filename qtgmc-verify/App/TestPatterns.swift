import Foundation

/// Synthetic test material generated in-app (no external files needed),
/// plus a CPU replica of the prescreener used only to measure the
/// predictor pass-through rate.
enum TestPatterns {

    /// GoldenVectors input: width 64, fieldHeight 32.
    /// K[r][x] = (x*3 + r*7) % 256, or 200 when (x + r) % 5 == 0.
    static func goldenField() -> [Float] {
        let width = 64
        let fieldHeight = 32
        var field = [Float](repeating: 0, count: width * fieldHeight)
        for r in 0..<fieldHeight {
            for x in 0..<width {
                if (x + r) % 5 == 0 {
                    field[r * width + x] = 200
                } else {
                    field[r * width + x] = Float((x * 3 + r * 7) % 256)
                }
            }
        }
        return field
    }

    // Expected values from prototype/GoldenVectors.json (CPU reference).
    // Samples are x = 0, 8, 16, ..., 56 on the given output line.
    static let goldenLine1: [Float] = [
        85.3742, 11.6562, 49.6754, 138.1912,
        100.9519, 167.1154, 142.9062, 170.8438
    ]
    static let goldenLine31: [Float] = [
        136.5997, 127.1562, 151.4375, 190.0,
        204.5, 217.6301, 146.4082, 7.4008
    ]
    /// Sum over all missing lines y=1,3,...,61 of the golden output.
    static let goldenChecksum: Double = 288539.626
    static let goldenCubicCount = 782
    static let goldenPredictorCount = 1202

    /// Progressive ground-truth chart: diagonal lines of several slopes,
    /// radial spokes, checkerboard, text-like block glyphs, a telop bar
    /// and a smooth gradient. Values in 0...255.
    static func chart(width: Int, height: Int) -> [Float] {
        var img = [Float](repeating: 0, count: width * height)
        let cx = Double(width) * 0.72
        let cy = Double(height) * 0.34
        for y in 0..<height {
            for x in 0..<width {
                var v = 36.0 + 70.0 * Double(x) / Double(width)
                    + 30.0 * Double(y) / Double(height)
                // Diagonal step edge (shallow slope).
                if Double(x) + Double(y) * 0.7 > Double(width) * 0.62 {
                    v += 80.0
                }
                // Thin diagonal lines, several slopes (left half).
                if x < width / 2 {
                    if (x + y) % 24 < 2 { v = 235.0 }
                    if (x + 3 * y) % 36 < 2 { v = 20.0 }
                    if (2 * x + y) % 30 < 2 { v = 210.0 }
                }
                // Radial spokes around (cx, cy).
                let dx = Double(x) - cx
                let dy = Double(y) - cy
                let dist = (dx * dx + dy * dy).squareRoot()
                if dist < Double(height) * 0.30 {
                    let angle = atan2(dy, dx)
                    if sin(angle * 24.0) > 0.55 { v = 225.0 }
                    if dist < 6.0 { v = 30.0 }
                }
                // Checkerboard patch (bottom-left).
                if x > width / 16 && x < width / 16 + width / 4
                    && y > height * 5 / 8 && y < height * 7 / 8 {
                    let cell = max(2, width / 160)
                    if ((x / cell) + (y / cell)) % 2 == 0 {
                        v = 230.0
                    } else {
                        v = 25.0
                    }
                }
                // Text-like block glyphs (rows of pseudo characters).
                if y > height / 12 && y < height / 12 + height / 6
                    && x > width / 16 && x < width * 7 / 16 {
                    let gx = (x - width / 16) % max(6, width / 64)
                    let gy = (y - height / 12) % max(8, height / 40)
                    let gw = max(6, width / 64)
                    let gh = max(8, height / 40)
                    let seed = ((x - width / 16) / gw) * 7
                        + ((y - height / 12) / gh) * 13
                    let on = (gx == 0 || gy == 0 || gx == gw - 1 || gy == gh - 1)
                        || ((seed + gx * 3 + gy * 5) % 4 == 0)
                    v = on ? 240.0 : 45.0
                }
                // Telop bar with bright blocks (bottom).
                if y > height * 15 / 16 {
                    v = 28.0
                    let bw = max(8, width / 48)
                    if (x % (bw * 2)) < bw && y < height - 2 {
                        v = 238.0
                    }
                }
                img[y * width + x] = Float(min(255.0, max(0.0, v)))
            }
        }
        return img
    }

    /// Mostly smooth / flat progressive chart with a few edges, for a
    /// low prescreener pass-through load (measured with the CPU
    /// reference: about 8.5% at 1920x1080, vs 46% for chart()).
    /// Gives a second point on the pass-rate vs GPU-time curve, closer
    /// to real broadcast material than the high-frequency chart.
    static func smoothChart(width: Int, height: Int) -> [Float] {
        var img = [Float](repeating: 0, count: width * height)
        let cx = Double(width) * 0.72
        let cy = Double(height) * 0.34
        for y in 0..<height {
            for x in 0..<width {
                var v = 60.0 + 60.0 * Double(x) / Double(width)
                    + 40.0 * Double(y) / Double(height)
                v += 18.0 * sin(Double(x) / 140.0) * cos(Double(y) / 110.0)
                // Large flat rectangles (few edges).
                if x > width / 8 && x < width * 3 / 8
                    && y > height / 6 && y < height * 2 / 5 {
                    v = 150.0
                }
                if x > width / 2 && x < width * 7 / 8
                    && y > height * 3 / 5 && y < height * 5 / 6 {
                    v = 90.0
                }
                // Shallow diagonal step edge.
                if Double(x) + Double(y) * 0.7 > Double(width) * 0.62 {
                    v += 35.0
                }
                // A few thin diagonal lines.
                if x < width / 2 && (x + y) % 96 < 2 {
                    v = 235.0
                }
                // Circle outline.
                let dx = Double(x) - cx
                let dy = Double(y) - cy
                let dist = (dx * dx + dy * dy).squareRoot()
                if abs(dist - Double(height) * 0.22) < 2.0 {
                    v = 225.0
                }
                img[y * width + x] = Float(min(255.0, max(0.0, v)))
            }
        }
        return img
    }

    /// Keep even lines of a progressive frame as the top field.
    static func topField(of frame: [Float], width: Int, height: Int) -> [Float] {
        let fieldHeight = height / 2
        var field = [Float](repeating: 0, count: width * fieldHeight)
        for r in 0..<fieldHeight {
            for x in 0..<width {
                field[r * width + x] = frame[2 * r * width + x]
            }
        }
        return field
    }

    /// CPU replica of the Metal prescreener decision.
    /// Returns (cubicCount, predictorCount) over missing lines
    /// r = 0 ..< fieldHeight-1 (same range as the golden stats).
    static func prescreenerCounts(field: [Float], width: Int, fieldHeight: Int,
                                  packed: [Float]) -> (Int, Int) {
        func sample(_ x: Int, _ r: Int) -> Float {
            let cx = min(max(x, 0), width - 1)
            let cr = min(max(r, 0), fieldHeight - 1)
            return field[cr * width + cx]
        }
        var cubic = 0
        var predictor = 0
        for r in 0..<(fieldHeight - 1) {
            var x = 0
            while x < width {
                // One prescreener evaluation covers a group of 4 pixels.
                var state = [Float](repeating: 0, count: 4)
                for n in 0..<4 {
                    var sum: Float = 0
                    var k = 0
                    for dr in -1...2 {
                        for dx in -6..<10 {
                            sum += packed[n * 64 + k] * sample(x + dx, r + dr)
                            k += 1
                        }
                    }
                    let s = sum + packed[256 + n] + 1e-20
                    state[n] = s / (1.0 + abs(s))
                }
                for lane in 0..<4 {
                    if x + lane >= width { break }
                    var out: Float = 0
                    for i in 0..<4 {
                        out += packed[260 + lane * 4 + i] * state[i]
                    }
                    out += packed[276 + lane] + 1e-20
                    if out > 0 {
                        cubic += 1
                    } else {
                        predictor += 1
                    }
                }
                x += 4
            }
        }
        return (cubic, predictor)
    }
}
