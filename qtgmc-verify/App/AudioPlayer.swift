import AVFoundation
import Foundation
import QuartzCore

/// Audio playback for the pipeline (v0.8.0).
///
/// Decoded chunks arrive from the TS producer thread ahead of
/// display (the video queue holds up to 12 frames). Playback is
/// anchored to the stream timeline: when the first field is
/// displayed, the pipeline calls setAnchor(pts:hostTime:) with
/// the pts that should be heard at that host time, and every
/// chunk is scheduled on AVAudioPlayerNode at
/// anchorHost + (chunk.pts - anchorPts). Loop epochs are folded
/// into chunk pts by the producer, so scheduling stays monotonic
/// across EOF reopens. Chunks that would start in the past are
/// trimmed from the head so their remaining samples still land
/// on the timeline; fully stale chunks are dropped and counted.
///
/// Video pacing against this clock (field repeat / catch-up
/// drop) lives in PipelineRenderer; this class only owns the
/// engine, the anchor, and buffer scheduling.
final class PipelineAudioPlayer {
    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private let lock = NSLock()
    private var currentFormat: AVAudioFormat?
    private var generation = -1
    private var anchorPts: Double?
    private var anchorHostTime = 0.0
    private var pending: [TSAudioChunk] = []
    private(set) var scheduledCount = 0
    private(set) var droppedCount = 0
    private(set) var errorText: String?

    init() {
        engine.attach(playerNode)
    }

    /// Output latency of the current route, used by the pipeline
    /// to schedule sound slightly ahead of the picture.
    var outputLatency: Double {
        AVAudioSession.sharedInstance().outputLatency
    }

    /// Stop playback and forget the anchor. Chunks tagged with a
    /// different generation than `newGeneration` are ignored, so
    /// a stale producer cannot leak audio across a source switch.
    func reset(generation newGeneration: Int) {
        lock.lock()
        generation = newGeneration
        anchorPts = nil
        pending = []
        scheduledCount = 0
        droppedCount = 0
        lock.unlock()
        playerNode.stop()
    }

    /// Anchor the stream timeline to the host clock. Called from
    /// the draw path when the first field with audio is shown.
    func setAnchor(pts: Double, hostTime: Double,
                   generation anchorGeneration: Int) {
        lock.lock()
        guard anchorGeneration == generation else {
            lock.unlock()
            return
        }
        anchorPts = pts
        anchorHostTime = hostTime
        let queued = pending
        pending = []
        lock.unlock()
        for chunk in queued {
            schedule(chunk)
        }
    }

    var hasAnchor: Bool {
        lock.lock()
        defer { lock.unlock() }
        return anchorPts != nil
    }

    /// Stream-timeline time that should be audible at host time
    /// `now` (CACurrentMediaTime basis), or nil before anchoring.
    func audioClockPts(now: Double) -> Double? {
        lock.lock()
        defer { lock.unlock() }
        guard let anchorPts = anchorPts else { return nil }
        return anchorPts + (now - anchorHostTime)
    }

    /// Producer-thread entry point for decoded chunks.
    func enqueue(_ chunk: TSAudioChunk, generation chunkGeneration: Int) {
        lock.lock()
        guard chunkGeneration == generation else {
            lock.unlock()
            return
        }
        if anchorPts == nil {
            // Not anchored yet (first field not displayed): hold
            // the chunks. The producer runs at most ~12 video
            // frames ahead, so this stays small; cap anyway.
            pending.append(chunk)
            if pending.count > 240 {
                pending.removeFirst(pending.count - 240)
                droppedCount += 1
            }
            lock.unlock()
            return
        }
        lock.unlock()
        schedule(chunk)
    }

    private func schedule(_ chunk: TSAudioChunk) {
        lock.lock()
        guard let anchorPts = anchorPts else {
            lock.unlock()
            return
        }
        let anchorHost = anchorHostTime
        lock.unlock()
        guard chunk.pts.isFinite, chunk.sampleRate > 0,
              chunk.channels > 0 else { return }
        let frameCount = chunk.samples.count / chunk.channels
        guard frameCount > 0 else { return }
        let startHost = anchorHost + (chunk.pts - anchorPts)
        let now = CACurrentMediaTime()
        // Trim samples that belong to the past (plus a small
        // scheduling margin) so the rest stays on the timeline.
        var trimFrames = 0
        var scheduleHost = startHost
        let earliest = now + 0.03
        if startHost < earliest {
            trimFrames = Int((earliest - startHost)
                             * Double(chunk.sampleRate))
            scheduleHost = startHost
                + Double(trimFrames) / Double(chunk.sampleRate)
            if trimFrames >= frameCount {
                lock.lock()
                droppedCount += 1
                lock.unlock()
                return
            }
        }
        guard ensureEngine(sampleRate: chunk.sampleRate,
                           channels: chunk.channels) else { return }
        guard let format = currentFormat,
              let buffer = AVAudioPCMBuffer(
                  pcmFormat: format,
                  frameCapacity: AVAudioFrameCount(
                      frameCount - trimFrames)),
              let channelData = buffer.floatChannelData else {
            return
        }
        buffer.frameLength = AVAudioFrameCount(frameCount - trimFrames)
        for channel in 0..<chunk.channels {
            let dst = channelData[channel]
            for index in 0..<(frameCount - trimFrames) {
                dst[index] = chunk.samples[
                    (index + trimFrames) * chunk.channels + channel]
            }
        }
        let time = AVAudioTime(
            hostTime: PipelineAudioPlayer.machTime(
                seconds: scheduleHost))
        playerNode.scheduleBuffer(buffer, at: time, options: [],
                                  completionHandler: nil)
        if !playerNode.isPlaying {
            playerNode.play()
        }
        lock.lock()
        scheduledCount += 1
        lock.unlock()
    }

    /// Start the engine (and the playback audio session) if
    /// needed, reconnecting when the stream format changes.
    private func ensureEngine(sampleRate: Int,
                              channels: Int) -> Bool {
        if let format = currentFormat,
           Int(format.sampleRate) == sampleRate,
           Int(format.channelCount) == channels,
           engine.isRunning {
            return true
        }
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .moviePlayback)
            try session.setActive(true)
        } catch {
            errorText = "audio session: \(error.localizedDescription)"
            // Keep going: the engine may still run (e.g. in a
            // container whose session is managed elsewhere).
        }
        guard let format = AVAudioFormat(
            standardFormatWithSampleRate: Double(sampleRate),
            channels: AVAudioChannelCount(channels)) else {
            errorText = "audio format \(sampleRate)Hz \(channels)ch"
            return false
        }
        if engine.isRunning {
            engine.stop()
        }
        engine.disconnectNodeOutput(playerNode)
        engine.connect(playerNode, to: engine.mainMixerNode,
                       format: format)
        currentFormat = format
        do {
            try engine.start()
            errorText = nil
            return true
        } catch {
            errorText = "audio engine: \(error.localizedDescription)"
            return false
        }
    }

    /// CACurrentMediaTime seconds to mach_absolute_time units,
    /// which is what AVAudioTime(hostTime:) expects.
    private static func machTime(seconds: Double) -> UInt64 {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        guard info.numer != 0 else { return UInt64(seconds * 1e9) }
        let nanos = seconds * 1_000_000_000.0
        return UInt64(nanos * Double(info.denom) / Double(info.numer))
    }
}
