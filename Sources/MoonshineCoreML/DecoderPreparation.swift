import Accelerate
import CoreML
import CoreVideo

/// What the decoder needs once per clip, before its loop: the clip's encoder frames with their positions added, padded
/// to 750, and the cross-attention mask that hides the padding. Nothing here depends on the tokens picked later.
struct DecoderPreparation {
    struct PreparedInputs {
        /// float16 [1, 750, 320]: the clip's frames plus their positions, then zeros.
        let positionedEncoderFrames: MLMultiArray
        /// float16 [1, 1, 1, 750]: 0 for each of the clip's frames, disallowedScore for the padding.
        let crossAttentionMask: MLMultiArray
    }

    /// One row of 320 per frame, 750 rows, one after another.
    private let audioPositions: [Float]

    init(modelsDirectory: URL) throws {
        audioPositions = try DecoderTable.audioPositions.load(fromModelsDirectory: modelsDirectory)
    }

    /// - Parameter encoderFrames: the clip's frames and no padding, 320 values each, one frame after another.
    func prepare(encoderFrames: [Float]) throws -> PreparedInputs {
        let channelCount = ModelShape.encoderChannelCount
        let (realFrameCount, extraValueCount) = encoderFrames.count.quotientAndRemainder(dividingBy: channelCount)
        guard extraValueCount == 0, (1 ... ModelShape.decoderFrameCount).contains(realFrameCount) else {
            throw Moonshine.Error("\(encoderFrames.count) values isn't 1 to \(ModelShape.decoderFrameCount) encoder "
                + "frames of \(channelCount)")
        }
        let positionedFrames = [Float](unsafeUninitializedCapacity: encoderFrames.count) { buffer, initializedCount in
            vDSP_vadd(encoderFrames, 1, audioPositions, 1, buffer.baseAddress!, 1, vDSP_Length(encoderFrames.count))
            initializedCount = encoderFrames.count
        }
        return PreparedInputs(
            positionedEncoderFrames: try Self.paddedFloat16Frames(positionedFrames, realFrameCount: realFrameCount),
            crossAttentionMask: try Self.crossAttentionMask(realFrameCount: realFrameCount))
    }

    /// In an IOSurface, memory the CPU and the Neural Engine share, so Core ML can hand the same frames to every decoder
    /// step without copying them each time. Its rows may be padded, so it's written through its strides.
    private static func paddedFloat16Frames(_ positionedFrames: [Float], realFrameCount: Int) throws -> MLMultiArray {
        let channelCount = ModelShape.encoderChannelCount
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()] as CFDictionary
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, channelCount, ModelShape.decoderFrameCount, kCVPixelFormatType_OneComponent16Half,
            attributes, &pixelBuffer)
        guard status == kCVReturnSuccess, let pixelBuffer else {
            throw Moonshine.Error("couldn't make a float16 pixel buffer for the decoder's frames: CVReturn \(status)")
        }
        let paddedFrames = MLMultiArray(
            pixelBuffer: pixelBuffer, shape: [1, NSNumber(value: ModelShape.decoderFrameCount), NSNumber(value: channelCount)])
        // Every byte, row padding included: a new pixel buffer's memory isn't zeroed.
        paddedFrames.withUnsafeMutableBytes { bytes, _ in
            _ = bytes.initializeMemory(as: UInt8.self, repeating: 0)
        }
        paddedFrames.withUnsafeMutableBufferPointer(ofType: Float16.self) { destination, strides in
            positionedFrames.withUnsafeBufferPointer { frames in
                convertRowsToFloat16(
                    from: frames.baseAddress!, sourceRowStride: channelCount,
                    to: destination.baseAddress!, destinationRowStride: strides[1],
                    rowCount: realFrameCount, rowWidth: channelCount)
            }
        }
        return paddedFrames
    }

    private static func crossAttentionMask(realFrameCount: Int) throws -> MLMultiArray {
        let mask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: ModelShape.decoderFrameCount)], dataType: .float16)
        mask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
            for frame in 0 ..< ModelShape.decoderFrameCount {
                buffer[frame * strides[3]] = frame < realFrameCount ? 0 : ModelShape.disallowedScore
            }
        }
        return mask
    }
}
