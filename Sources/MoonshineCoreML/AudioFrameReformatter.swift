import Accelerate

/// Puts EmbedderAccelerate's frames into the order and type the encoder takes, channels first in float16: value 0 of
/// every frame, then value 1 of every frame, and so on. Changes no value beyond rounding it to float16.
enum AudioFrameReformatter {
    /// - Parameter frames: frames of 80 values, one frame after another.
    /// - Returns: 80 rows, one per value position, each as long as the number of frames.
    static func channelsFirstFloat16Frames(from frames: [Float]) -> [Float16] {
        let channelCount = ModelShape.samplesPerAudioFrame
        let frameCount = frames.count / channelCount
        precondition(frames.count == channelCount * frameCount, "expected whole frames of \(channelCount) values")

        // A transpose, not a reshape: a reshape would keep the order and mix frames together.
        let channelsFirstFrames = [Float](unsafeUninitializedCapacity: frames.count) { buffer, initializedCount in
            vDSP_mtrans(frames, 1, buffer.baseAddress!, 1, vDSP_Length(channelCount), vDSP_Length(frameCount))
            initializedCount = frames.count
        }
        return [Float16](unsafeUninitializedCapacity: frames.count) { buffer, initializedCount in
            channelsFirstFrames.withUnsafeBufferPointer { channelsFirstBuffer in
                convertRowsToFloat16(
                    from: channelsFirstBuffer.baseAddress!, sourceRowStride: frameCount,
                    to: buffer.baseAddress!, destinationRowStride: frameCount,
                    rowCount: channelCount, rowWidth: frameCount)
            }
            initializedCount = frames.count
        }
    }
}

/// Rows of float32 rounded to float16, as numpy rounds them. Each stride is how many values apart two rows start.
func convertRowsToFloat16(
    from source: UnsafePointer<Float>, sourceRowStride: Int,
    to destination: UnsafeMutablePointer<Float16>, destinationRowStride: Int,
    rowCount: Int, rowWidth: Int
) {
    var float32Image = vImage_Buffer(
        data: UnsafeMutableRawPointer(mutating: source),
        height: vImagePixelCount(rowCount), width: vImagePixelCount(rowWidth),
        rowBytes: sourceRowStride * MemoryLayout<Float>.stride)
    var float16Image = vImage_Buffer(
        data: destination,
        height: vImagePixelCount(rowCount), width: vImagePixelCount(rowWidth),
        rowBytes: destinationRowStride * MemoryLayout<Float16>.stride)
    let status = vImageConvert_PlanarFtoPlanar16F(&float32Image, &float16Image, vImage_Flags(kvImageNoFlags))
    precondition(status == kvImageNoError, "float16 conversion failed with vImage error \(status)")
}
