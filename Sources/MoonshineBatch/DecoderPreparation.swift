import Accelerate
import CoreML

/// What the text decoder needs once per recording, before its loop: the recording's encoder frames with their positions
/// added, padded to 750, and the cross-attention mask that hides the padding. Nothing here depends on the tokens picked
/// later, so every decoder step reuses it.
struct DecoderPreparation {
    struct PreparedInputs {
        /// float16 [1, 750, 320]: the recording's frames plus their positions, then zeros. Surface-backed, so Core ML
        /// hands the same memory to every decoder step without copying it.
        let positionedEncoderFrames: MLMultiArray
        /// float16 [1, 1, 1, 750]: 0 for each of the recording's frames, disallowedScore for the padding.
        let crossAttentionMask: MLMultiArray
    }

    /// One row of 320 per frame, 750 rows, one after another.
    private let audioPositions: [Float]

    init(modelsDirectory: URL) throws {
        audioPositions = try DecoderTable.audioPositions.load(fromModelsDirectory: modelsDirectory)
    }

    /// - Parameter encoderFrames: the recording's frames and no padding, 320 values each, one frame after another.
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

    private static func paddedFloat16Frames(_ positionedFrames: [Float], realFrameCount: Int) throws -> MLMultiArray {
        let channelCount = ModelShape.encoderChannelCount
        let paddedFrames = try MLMultiArray.makeZeroedSurfaceBackedFloat16(
            shape: [1, ModelShape.decoderFrameCount, channelCount])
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
        let mask = try MLMultiArray.makeZeroed(shape: [1, 1, 1, ModelShape.decoderFrameCount], dataType: .float16)
        mask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            buffer[realFrameCount...].update(repeating: ModelShape.disallowedScore)
        }
        return mask
    }
}
