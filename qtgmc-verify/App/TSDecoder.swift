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
/// error instead of silently misreading the plane. Chroma and
/// audio are intentionally not handled in this prototype.
struct TSStreamInfo {
    var codecName: String
    var width: Int
    var height: Int
    var fps: Double
    var fieldOrderText: String
    var topFieldFirst: Bool
    var pixFmtName: String

    var summary: String {
        let fpsText = fps > 0 ? String(format: "%.3f fps", fps) : "fps不明"
        return "\(codecName) \(width)x\(height) \(fpsText) "
            + "field_order=\(fieldOrderText) pix_fmt=\(pixFmtName)"
    }
}

struct TSDecodedFrame {
    /// Tight-packed luma plane, width * height bytes, 0...255.
    var luma: [UInt8]
    var width: Int
    var height: Int
}

final class TSDecoder {
    // AVERROR_EOF / AVERROR(EAGAIN) are macros and are not imported
    // into Swift; spell out their values.
    private static let avErrorEOF: Int32 = -541478725
    private static let avErrorAgain: Int32 = -35 // -EAGAIN on Darwin

    private let path: String
    private var formatCtx: UnsafeMutablePointer<AVFormatContext>?
    private var codecCtx: UnsafeMutablePointer<AVCodecContext>?
    private var packet: UnsafeMutablePointer<AVPacket>?
    private var frame: UnsafeMutablePointer<AVFrame>?
    private var videoIndex: Int32 = -1
    private var flushSent = false
    private(set) var info: TSStreamInfo?
    private(set) var fatalError: String?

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
        guard packet != nil, frame != nil else {
            throw NNEDIWeightsError.unsupported("packet/frame alloc")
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
        switch fieldOrder {
        case AV_FIELD_TT:
            fieldOrderText = "tt (top coded first, top displayed first)"
        case AV_FIELD_TB:
            fieldOrderText = "tb (top coded first, bottom displayed first)"
            topFirst = false
        case AV_FIELD_BB:
            fieldOrderText = "bb (bottom coded first, bottom displayed first)"
            topFirst = false
        case AV_FIELD_BT:
            fieldOrderText = "bt (bottom coded first, top displayed first)"
        case AV_FIELD_PROGRESSIVE:
            fieldOrderText = "progressive"
        default:
            fieldOrderText = "unknown"
        }
        let pixFmt = decoder.pointee.pix_fmt
        let pixFmtName: String
        if let namePtr = av_get_pix_fmt_name(pixFmt) {
            pixFmtName = String(cString: namePtr)
        } else {
            pixFmtName = "unknown(\(pixFmt.rawValue))"
        }
        info = TSStreamInfo(
            codecName: codecName,
            width: Int(decoder.pointee.width),
            height: Int(decoder.pointee.height),
            fps: fps,
            fieldOrderText: fieldOrderText,
            topFieldFirst: topFirst,
            pixFmtName: pixFmtName)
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
        if codecCtx != nil {
            avcodec_free_context(&codecCtx)
        }
        if formatCtx != nil {
            avformat_close_input(&formatCtx)
        }
        videoIndex = -1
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
                av_frame_unref(frame)
                let ms = Date().timeIntervalSince(start) * 1000.0
                return (TSDecodedFrame(luma: luma, width: width,
                                       height: height), ms)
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
                // End of stream: flush the decoder and drain.
                avcodec_send_packet(decoder, nil)
                flushSent = true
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
