import Foundation
import Libavcodec
import Libavformat
import Libavutil

/// Real TS decode path (v0.6.0).
///
/// Route: MPVKit-GPL's bundled FFmpeg libraries (Libavformat /
/// Libavcodec / Libavutil modules, the same package the main player
/// uses for Libmpv) called directly from Swift. Software decoding
/// only -- no hwaccel is requested, so MBAFF interlaced H.264 and
/// MPEG-2 Video (BS / terrestrial) both decode through libavcodec,
/// and the decoded AVFrame's luma plane is handed to the existing
/// Metal pipeline for field separation. libmpv's frame access
/// (render API / screenshot-raw) was rejected: it returns rendered
/// frames, not raw fields, and pacing control is poor.
///
/// Only 8-bit formats whose first plane is luma (yuv420p family,
/// nv12, gray8, ...) are accepted; anything else is reported as an
/// error instead of silently misreading the plane. Chroma planes
/// are returned as tight-packed Cb/Cr (v0.7.0). Audio (v0.8.0):
/// the best audio stream (broadcast TS: AAC 48 kHz) is decoded
/// alongside video and emitted as float chunks through
/// onAudioChunk, timestamped in the same stream timeline as the
/// video frame pts so the pipeline can sync A/V by pts.
struct TSAudioInfo {
    var codecName: String
    var sampleRate: Int
    var channels: Int

    var summary: String {
        let khz = Double(sampleRate) / 1000.0
        return String(format: "%@ %.1fkHz %dch", codecName, khz,
                      channels)
    }
}

/// One decoded audio chunk, converted to interleaved Float32.
/// Mono stays mono; anything with 2+ channels is reduced to
/// stereo from the first two channels (5.1 downmix is a
/// documented simplification of this prototype).
struct TSAudioChunk {
    /// Start time in seconds on the stream timeline (same basis
    /// as TSDecodedFrame.pts). NaN when the stream has no pts.
    var pts: Double
    var sampleRate: Int
    var channels: Int
    var samples: [Float]

    var duration: Double {
        guard sampleRate > 0, channels > 0 else { return 0 }
        return Double(samples.count / channels) / Double(sampleRate)
    }
}

struct TSStreamInfo {
    var codecName: String
    var width: Int
    var height: Int
    var fps: Double
    var fieldOrderText: String
    var topFieldFirst: Bool
    var pixFmtName: String
    // Color metadata for YUV -> RGB conversion (v0.7.0):
    // 0 = BT.709 limited, 1 = BT.601 limited,
    // 2 = BT.709 full, 3 = BT.601 full. Unspecified / BT.2020
    // metadata falls back to BT.709 (documented simplification).
    var colorMode: Int
    var colorText: String
    /// Audio stream info (v0.8.0); nil when the TS has no audio
    /// stream or no decoder for it (playback stays silent).
    var audio: TSAudioInfo?
    /// Container start time / duration in seconds (for loop
    /// epoch offsets); 0 when unknown.
    var startSeconds: Double
    var durationSeconds: Double

    /// Compact one-line summary (v0.8.0 stats rework: the long
    /// form pushed the GPU / pass-rate / thermal lines off the
    /// screen in v0.7.0 screenshots).
    var summary: String {
        let fpsText = fps > 0 ? String(format: "%.2f", fps) : "?"
        return "\(codecName) \(width)x\(height) \(fpsText)fps "
            + "\(fieldOrderText) \(pixFmtName) \(colorText)"
    }
}

struct TSDecodedFrame {
    /// Tight-packed luma plane, width * height bytes, 0...255.
    var luma: [UInt8]
    var width: Int
    var height: Int
    /// Tight-packed Cb / Cr planes (v0.7.0), each
    /// chromaWidth * chromaHeight bytes. For 4:2:0 these are
    /// ceil(width/2) x ceil(height/2); 4:2:2 and 4:4:4 keep
    /// their native chroma size and the GPU extract scales them.
    /// Gray sources get neutral 128 chroma.
    var cb: [UInt8]
    var cr: [UInt8]
    var chromaWidth: Int
    var chromaHeight: Int
    /// Frame presentation time in seconds on the stream timeline
    /// (v0.8.0, for A/V sync). NaN when the stream has no pts;
    /// the producer synthesizes a timeline in that case.
    var pts: Double
}

final class TSDecoder {
    // AVERROR_EOF / AVERROR(EAGAIN) are macros and are not imported
    // into Swift; spell out their values.
    private static let avErrorEOF: Int32 = -541478725
    private static let avErrorAgain: Int32 = -35 // -EAGAIN on Darwin

    private let path: String
    private var formatCtx: UnsafeMutablePointer<AVFormatContext>?
    private var codecCtx: UnsafeMutablePointer<AVCodecContext>?
    private var audioCtx: UnsafeMutablePointer<AVCodecContext>?
    private var packet: UnsafeMutablePointer<AVPacket>?
    private var frame: UnsafeMutablePointer<AVFrame>?
    private var audioFrame: UnsafeMutablePointer<AVFrame>?
    private var videoIndex: Int32 = -1
    private var audioIndex: Int32 = -1
    private var videoTimeBase = 0.0
    private var audioTimeBase = 0.0
    private var flushSent = false
    private var audioFlushSent = false
    private(set) var info: TSStreamInfo?
    private(set) var fatalError: String?
    /// Called on the decoding thread for each decoded audio
    /// chunk, in stream order, while nextFrame() reads packets.
    var onAudioChunk: ((TSAudioChunk) -> Void)?

    init(path: String) {
        self.path = path
    }

    deinit {
        close()
    }

    func open() throws {
        close()
        fatalError = nil
        flushSent = false
        audioFlushSent = false
        var ctx: UnsafeMutablePointer<AVFormatContext>?
        let openRet = avformat_open_input(&ctx, path, nil, nil)
        guard openRet == 0, let format = ctx else {
            throw NNEDIWeightsError.unsupported(
                "avformat_open_input failed (\(openRet))")
        }
        formatCtx = format
        let infoRet = avformat_find_stream_info(format, nil)
        guard infoRet >= 0 else {
            throw NNEDIWeightsError.unsupported(
                "avformat_find_stream_info failed (\(infoRet))")
        }
        let streamIndex = av_find_best_stream(
            format, AVMEDIA_TYPE_VIDEO, -1, -1, nil, 0)
        guard streamIndex >= 0,
              let streams = format.pointee.streams,
              let stream = streams[Int(streamIndex)],
              let codecpar = stream.pointee.codecpar else {
            throw NNEDIWeightsError.unsupported("no video stream")
        }
        videoIndex = streamIndex
        guard let codec = avcodec_find_decoder(codecpar.pointee.codec_id)
        else {
            throw NNEDIWeightsError.unsupported(
                "no decoder for codec_id \(codecpar.pointee.codec_id.rawValue)")
        }
        guard let decoder = avcodec_alloc_context3(codec) else {
            throw NNEDIWeightsError.unsupported("avcodec_alloc_context3")
        }
        codecCtx = decoder
        let parRet = avcodec_parameters_to_context(decoder, codecpar)
        guard parRet >= 0 else {
            throw NNEDIWeightsError.unsupported(
                "avcodec_parameters_to_context failed (\(parRet))")
        }
        // Software decoding with frame/slice threading. The producer
        // decodes ahead into a queue, so threading latency is fine;
        // decode time per frame is reported as measured.
        decoder.pointee.thread_count = 4
        let codecRet = avcodec_open2(decoder, codec, nil)
        guard codecRet >= 0 else {
            throw NNEDIWeightsError.unsupported(
                "avcodec_open2 failed (\(codecRet))")
        }
        packet = av_packet_alloc()
        frame = av_frame_alloc()
        audioFrame = av_frame_alloc()
        guard packet != nil, frame != nil, audioFrame != nil else {
            throw NNEDIWeightsError.unsupported("packet/frame alloc")
        }
        videoTimeBase = TSDecoder.timeBaseSeconds(
            stream.pointee.time_base)

        // Audio stream (v0.8.0), best effort: a TS without audio
        // (or without a decoder for it) plays silently instead of
        // failing the whole open.
        var audioInfo: TSAudioInfo? = nil
        let audioStreamIndex = av_find_best_stream(
            format, AVMEDIA_TYPE_AUDIO, -1, streamIndex, nil, 0)
        if audioStreamIndex >= 0,
           let audioStream = streams[Int(audioStreamIndex)],
           let audioPar = audioStream.pointee.codecpar,
           let audioCodec = avcodec_find_decoder(
               audioPar.pointee.codec_id),
           let audioDecoder = avcodec_alloc_context3(audioCodec) {
            audioCtx = audioDecoder
            if avcodec_parameters_to_context(audioDecoder, audioPar) >= 0 {
                audioDecoder.pointee.thread_count = 1
                if avcodec_open2(audioDecoder, audioCodec, nil) >= 0 {
                    audioIndex = audioStreamIndex
                    audioTimeBase = TSDecoder.timeBaseSeconds(
                        audioStream.pointee.time_base)
                    audioInfo = TSAudioInfo(
                        codecName: String(cString: avcodec_get_name(
                            audioPar.pointee.codec_id)),
                        sampleRate: Int(
                            audioDecoder.pointee.sample_rate),
                        channels: Int(audioDecoder.pointee
                            .ch_layout.nb_channels))
                }
            }
            if audioIndex < 0 {
                // Audio setup failed partway; drop the context so
                // close() and nextFrame() stay consistent.
                avcodec_free_context(&audioCtx)
            }
        }

        let codecName = String(
            cString: avcodec_get_name(codecpar.pointee.codec_id))
        let avgRate = stream.pointee.avg_frame_rate
        let rRate = stream.pointee.r_frame_rate
        var fps = 0.0
        if avgRate.den != 0 && avgRate.num != 0 {
            fps = Double(avgRate.num) / Double(avgRate.den)
        } else if rRate.den != 0 && rRate.num != 0 {
            fps = Double(rRate.num) / Double(rRate.den)
        }
        let fieldOrder = codecpar.pointee.field_order
        let fieldOrderText: String
        var topFirst = true
        // Short codes only (v0.8.0 stats rework); topFirst carries
        // the display-order meaning.
        switch fieldOrder {
        case AV_FIELD_TT:
            fieldOrderText = "tt"
        case AV_FIELD_TB:
            fieldOrderText = "tb"
            topFirst = false
        case AV_FIELD_BB:
            fieldOrderText = "bb"
            topFirst = false
        case AV_FIELD_BT:
            fieldOrderText = "bt"
        case AV_FIELD_PROGRESSIVE:
            fieldOrderText = "prog"
        default:
            fieldOrderText = "fo?"
        }
        let pixFmt = decoder.pointee.pix_fmt
        let pixFmtName: String
        if let namePtr = av_get_pix_fmt_name(pixFmt) {
            pixFmtName = String(cString: namePtr)
        } else {
            pixFmtName = "unknown(\(pixFmt.rawValue))"
        }
        // Color metadata (v0.7.0): BT.601 family spaces map to the
        // 601 matrix, everything else (709, unspecified, 2020) to
        // 709; JPEG range or yuvj pix_fmt means full range.
        let colorSpace = codecpar.pointee.color_space
        let is601 = colorSpace == AVCOL_SPC_BT470BG
            || colorSpace == AVCOL_SPC_SMPTE170M
            || colorSpace == AVCOL_SPC_FCC
        let isFull = codecpar.pointee.color_range == AVCOL_RANGE_JPEG
            || pixFmt == AV_PIX_FMT_YUVJ420P
            || pixFmt == AV_PIX_FMT_YUVJ422P
            || pixFmt == AV_PIX_FMT_YUVJ444P
        let colorMode = (is601 ? 1 : 0) + (isFull ? 2 : 0)
        let colorText = (is601 ? "601" : "709")
            + (isFull ? "full" : "lim")
        // Container timing for loop epoch offsets. AVFormatContext
        // start_time / duration are in AV_TIME_BASE (microseconds)
        // units; AV_NOPTS_VALUE means unknown.
        var startSeconds = 0.0
        var durationSeconds = 0.0
        if format.pointee.start_time != Int64.min {
            startSeconds = Double(format.pointee.start_time)
                / 1_000_000.0
        }
        if format.pointee.duration != Int64.min
            && format.pointee.duration > 0 {
            durationSeconds = Double(format.pointee.duration)
                / 1_000_000.0
        }
        info = TSStreamInfo(
            codecName: codecName,
            width: Int(decoder.pointee.width),
            height: Int(decoder.pointee.height),
            fps: fps,
            fieldOrderText: fieldOrderText,
            topFieldFirst: topFirst,
            pixFmtName: pixFmtName,
            colorMode: colorMode,
            colorText: colorText,
            audio: audioInfo,
            startSeconds: startSeconds,
            durationSeconds: durationSeconds)
    }

    private static func timeBaseSeconds(_ tb: AVRational) -> Double {
        guard tb.den != 0 else { return 0 }
        return Double(tb.num) / Double(tb.den)
    }

    /// Timestamp to seconds; NaN for AV_NOPTS_VALUE or a missing
    /// time base.
    private static func ptsSeconds(_ ts: Int64,
                                   timeBase: Double) -> Double {
        guard ts != Int64.min, timeBase > 0 else { return .nan }
        return Double(ts) * timeBase
    }

    func close() {
        // The FFmpeg free/close functions take a pointer to an
        // optional pointer and set it to NULL; pass the optional
        // properties directly (an unwrapped local would be
        // UnsafeMutablePointer<UnsafeMutablePointer<T>>, which does
        // not convert to the expected optional-pointer type).
        if packet != nil {
            av_packet_free(&packet)
        }
        if frame != nil {
            av_frame_free(&frame)
        }
        if audioFrame != nil {
            av_frame_free(&audioFrame)
        }
        if codecCtx != nil {
            avcodec_free_context(&codecCtx)
        }
        if audioCtx != nil {
            avcodec_free_context(&audioCtx)
        }
        if formatCtx != nil {
            avformat_close_input(&formatCtx)
        }
        videoIndex = -1
        audioIndex = -1
    }

    private func isSupportedLumaFormat(_ format: Int32) -> Bool {
        // 8-bit formats whose plane 0 is the luma plane at full
        // resolution. Broadcast TS is yuv420p in practice.
        let supported: [AVPixelFormat] = [
            AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUVJ420P,
            AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUVJ422P,
            AV_PIX_FMT_YUV444P, AV_PIX_FMT_YUVJ444P,
            AV_PIX_FMT_NV12, AV_PIX_FMT_NV21,
            AV_PIX_FMT_GRAY8,
        ]
        return supported.contains { $0.rawValue == format }
    }

    /// Tight-packed copy of one plane; neutral 128 fill when the
    /// plane pointer is missing or the stride is too small.
    private func copyPlane(_ plane: UnsafeMutablePointer<UInt8>?,
                           linesize: Int, width: Int,
                           height: Int) -> [UInt8] {
        var out = [UInt8](repeating: 128, count: width * height)
        guard let plane = plane, linesize >= width else {
            return out
        }
        out.withUnsafeMutableBufferPointer { dst in
            guard let dstBase = dst.baseAddress else { return }
            for row in 0..<height {
                memcpy(dstBase + row * width,
                       plane + row * linesize, width)
            }
        }
        return out
    }

    /// Plane pointer of an AVFrame by index (data is an 8-tuple
    /// in the Swift import).
    private func planePointer(
        _ frame: UnsafeMutablePointer<AVFrame>,
        _ index: Int) -> UnsafeMutablePointer<UInt8>? {
        switch index {
        case 0: return frame.pointee.data.0
        case 1: return frame.pointee.data.1
        case 2: return frame.pointee.data.2
        case 3: return frame.pointee.data.3
        case 4: return frame.pointee.data.4
        case 5: return frame.pointee.data.5
        case 6: return frame.pointee.data.6
        case 7: return frame.pointee.data.7
        default: return nil
        }
    }

    /// Convert one decoded audio frame to interleaved Float32
    /// (mono or stereo-from-first-two-channels) and emit it.
    /// Unsupported sample formats are dropped silently; AAC from
    /// broadcast TS decodes to float planar in practice.
    private func emitAudioFrame(
        _ audioFrame: UnsafeMutablePointer<AVFrame>) {
        guard let onAudioChunk = onAudioChunk else { return }
        let sampleCount = Int(audioFrame.pointee.nb_samples)
        let channels = Int(audioFrame.pointee.ch_layout.nb_channels)
        let sampleRate = Int(audioFrame.pointee.sample_rate)
        guard sampleCount > 0, channels > 0, sampleRate > 0 else {
            return
        }
        let outChannels = channels == 1 ? 1 : 2
        let format = AVSampleFormat(
            rawValue: audioFrame.pointee.format)
        // Planar formats keep one plane per channel; packed
        // formats interleave in plane 0.
        let planar: Bool
        switch format {
        case AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16P,
             AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_U8P,
             AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_S64P:
            planar = true
        case AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16,
             AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_U8,
             AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_S64:
            planar = false
        default:
            return
        }
        func sample(channel: Int, index: Int) -> Float {
            let planeIndex = planar ? channel : 0
            guard let plane = planePointer(audioFrame, planeIndex)
            else { return 0 }
            let element = planar ? index : index * channels + channel
            switch format {
            case AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_FLT:
                return UnsafeRawPointer(plane)
                    .bindMemory(to: Float.self,
                                capacity: element + 1)[element]
            case AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_DBL:
                return Float(UnsafeRawPointer(plane)
                    .bindMemory(to: Double.self,
                                capacity: element + 1)[element])
            case AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S16:
                return Float(UnsafeRawPointer(plane)
                    .bindMemory(to: Int16.self,
                                capacity: element + 1)[element])
                    / 32768.0
            case AV_SAMPLE_FMT_S32P, AV_SAMPLE_FMT_S32:
                return Float(UnsafeRawPointer(plane)
                    .bindMemory(to: Int32.self,
                                capacity: element + 1)[element])
                    / 2147483648.0
            case AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_S64:
                return Float(Double(UnsafeRawPointer(plane)
                    .bindMemory(to: Int64.self,
                                capacity: element + 1)[element])
                    / 9223372036854775808.0)
            default: // U8 / U8P
                return (Float(plane[element]) - 128.0) / 128.0
            }
        }
        var samples = [Float](
            repeating: 0, count: sampleCount * outChannels)
        for index in 0..<sampleCount {
            for channel in 0..<outChannels {
                samples[index * outChannels + channel] =
                    sample(channel: channel, index: index)
            }
        }
        let pts = TSDecoder.ptsSeconds(
            audioFrame.pointee.best_effort_timestamp,
            timeBase: audioTimeBase)
        onAudioChunk(TSAudioChunk(pts: pts, sampleRate: sampleRate,
                                  channels: outChannels,
                                  samples: samples))
    }

    /// Send one audio packet (or nil to flush) and emit every
    /// frame the decoder produces. Errors are swallowed: audio
    /// trouble must not break video playback in this prototype.
    private func decodeAudioPacket(
        _ packet: UnsafeMutablePointer<AVPacket>?) {
        guard let audioDecoder = audioCtx,
              let audioFrame = audioFrame else { return }
        let sendRet = avcodec_send_packet(audioDecoder, packet)
        if sendRet < 0 && sendRet != TSDecoder.avErrorAgain {
            return
        }
        while true {
            let receiveRet = avcodec_receive_frame(audioDecoder,
                                                   audioFrame)
            if receiveRet != 0 {
                break
            }
            emitAudioFrame(audioFrame)
            av_frame_unref(audioFrame)
        }
    }

    /// Decode the next video frame. Returns nil at end of stream
    /// (after draining) or on a fatal error (see fatalError).
    /// decodeMs is the wall time spent in this call; averaged over
    /// frames it is the decode-loop cost per frame.
    func nextFrame() -> (frame: TSDecodedFrame, decodeMs: Double)? {
        guard let format = formatCtx, let decoder = codecCtx,
              let packet = packet, let frame = frame else {
            return nil
        }
        let start = Date()
        while true {
            let receiveRet = avcodec_receive_frame(decoder, frame)
            if receiveRet == 0 {
                let width = Int(frame.pointee.width)
                let height = Int(frame.pointee.height)
                let formatValue = frame.pointee.format
                guard width > 0, height > 0,
                      let plane = frame.pointee.data.0 else {
                    av_frame_unref(frame)
                    fatalError = "decoded frame has no luma plane"
                    return nil
                }
                guard isSupportedLumaFormat(formatValue) else {
                    av_frame_unref(frame)
                    fatalError = "unsupported pix_fmt \(formatValue) "
                        + "(8-bit luma-first formats only)"
                    return nil
                }
                let linesize = Int(frame.pointee.linesize.0)
                guard linesize >= width else {
                    av_frame_unref(frame)
                    fatalError = "luma linesize \(linesize) < width \(width)"
                    return nil
                }
                var luma = [UInt8](repeating: 0, count: width * height)
                luma.withUnsafeMutableBufferPointer { dst in
                    guard let dstBase = dst.baseAddress else { return }
                    for row in 0..<height {
                        memcpy(dstBase + row * width,
                               plane + row * linesize, width)
                    }
                }
                // Chroma planes (v0.7.0). Native chroma size per
                // format; the GPU extract scales to 960x270 fields.
                let halfW = (width + 1) / 2
                let halfH = (height + 1) / 2
                var chromaWidth = halfW
                var chromaHeight = halfH
                var cb = [UInt8](repeating: 128,
                                 count: halfW * halfH)
                var cr = [UInt8](repeating: 128,
                                 count: halfW * halfH)
                let fmt = AVPixelFormat(rawValue: formatValue)
                if fmt == AV_PIX_FMT_YUV420P
                    || fmt == AV_PIX_FMT_YUVJ420P
                    || fmt == AV_PIX_FMT_YUV422P
                    || fmt == AV_PIX_FMT_YUVJ422P
                    || fmt == AV_PIX_FMT_YUV444P
                    || fmt == AV_PIX_FMT_YUVJ444P {
                    if fmt == AV_PIX_FMT_YUV422P
                        || fmt == AV_PIX_FMT_YUVJ422P {
                        chromaHeight = height
                    }
                    if fmt == AV_PIX_FMT_YUV444P
                        || fmt == AV_PIX_FMT_YUVJ444P {
                        chromaWidth = width
                        chromaHeight = height
                    }
                    cb = copyPlane(frame.pointee.data.1,
                                   linesize: Int(frame.pointee.linesize.1),
                                   width: chromaWidth,
                                   height: chromaHeight)
                    cr = copyPlane(frame.pointee.data.2,
                                   linesize: Int(frame.pointee.linesize.2),
                                   width: chromaWidth,
                                   height: chromaHeight)
                } else if fmt == AV_PIX_FMT_NV12
                    || fmt == AV_PIX_FMT_NV21 {
                    // Interleaved CbCr (NV12) or CrCb (NV21).
                    if let uv = frame.pointee.data.1 {
                        let uvStride = Int(frame.pointee.linesize.1)
                        let cbFirst = fmt == AV_PIX_FMT_NV12
                        for row in 0..<halfH {
                            for col in 0..<halfW {
                                let pair = uv + row * uvStride + col * 2
                                let first = pair[0]
                                let second = pair[1]
                                cb[row * halfW + col] =
                                    cbFirst ? first : second
                                cr[row * halfW + col] =
                                    cbFirst ? second : first
                            }
                        }
                    }
                }
                // GRAY8 keeps the neutral chroma filled above.
                let framePts = TSDecoder.ptsSeconds(
                    frame.pointee.best_effort_timestamp,
                    timeBase: videoTimeBase)
                av_frame_unref(frame)
                let ms = Date().timeIntervalSince(start) * 1000.0
                return (TSDecodedFrame(luma: luma, width: width,
                                       height: height,
                                       cb: cb, cr: cr,
                                       chromaWidth: chromaWidth,
                                       chromaHeight: chromaHeight,
                                       pts: framePts), ms)
            }
            if receiveRet == TSDecoder.avErrorEOF {
                return nil
            }
            guard receiveRet == TSDecoder.avErrorAgain else {
                fatalError = "avcodec_receive_frame failed (\(receiveRet))"
                return nil
            }
            // Decoder needs more input.
            if flushSent {
                return nil
            }
            let readRet = av_read_frame(format, packet)
            if readRet < 0 {
                // End of stream: flush audio first, then the video
                // decoder, and drain.
                if audioIndex >= 0 && !audioFlushSent {
                    decodeAudioPacket(nil)
                    audioFlushSent = true
                }
                avcodec_send_packet(decoder, nil)
                flushSent = true
                continue
            }
            if packet.pointee.stream_index == audioIndex
                && audioIndex >= 0 {
                decodeAudioPacket(packet)
                av_packet_unref(packet)
                continue
            }
            if packet.pointee.stream_index != videoIndex {
                av_packet_unref(packet)
                continue
            }
            let sendRet = avcodec_send_packet(decoder, packet)
            av_packet_unref(packet)
            if sendRet < 0 && sendRet != TSDecoder.avErrorAgain {
                fatalError = "avcodec_send_packet failed (\(sendRet))"
                return nil
            }
        }
    }
}
