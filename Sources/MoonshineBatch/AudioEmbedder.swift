import Accelerate

/// The model's embedder, on the CPU: a recording in, normalized 5 ms frames out, in the layout the audio encoder takes.
/// Each frame is normalized to zero mean and unit RMS, scaled by the model's learned k, and passed through asinh.
enum AudioEmbedder {
    /// The model's learned k: exp(encoder.embedder.comp.log_k).
    static let asinhInputScale: Float = 0.6448327898979187
    /// Added to each frame's mean square, inside the square root, so a silent frame isn't divided by zero.
    static let meanSquareEpsilon: Float = 1e-6

    /// - Parameter samples: 16 kHz mono.
    /// - Returns: the recording's frames of 80 values, one frame after another. A recording that ends partway through a
    ///   frame is zero-padded to the end of it.
    static func normalizedFrames(from samples: [Float]) -> [Float] {
        let samplesPerFrame = ModelShape.samplesPerAudioFrame
        let frameCount = (samples.count + samplesPerFrame - 1) / samplesPerFrame
        // Zeros, then the samples over them: what's left is the last frame's padding.
        var frames = [Float](repeating: 0, count: frameCount * samplesPerFrame)
        frames.withUnsafeMutableBufferPointer { buffer in
            _ = buffer.update(fromContentsOf: samples)
            let firstSample = buffer.baseAddress!
            for frameIndex in 0 ..< frameCount {
                normalizeAndScaleFrame(firstSample + frameIndex * samplesPerFrame)
            }
            var valueCount = Int32(buffer.count)
            vvasinhf(firstSample, firstSample, &valueCount)
        }
        return frames
    }

    /// The frames channels first, in float16: value 0 of every frame, then value 1 of every frame, and so on. Changes no
    /// value beyond rounding it to float16.
    /// - Parameter frames: normalizedFrames(from:)'s, one frame of 80 values after another.
    /// - Returns: 80 rows, one per value position, each as long as the number of frames.
    static func channelsFirstFloat16(_ frames: [Float]) -> [Float16] {
        let channelCount = ModelShape.samplesPerAudioFrame
        let frameCount = frames.count / channelCount
        precondition(frames.count == channelCount * frameCount, "expected whole frames of \(channelCount) values")

        // A transpose, not a reshape: a reshape would keep the order and mix frames together.
        let channelsFirstFrames = [Float](unsafeUninitializedCapacity: frames.count) { buffer, initializedCount in
            vDSP_mtrans(frames, 1, buffer.baseAddress!, 1, vDSP_Length(channelCount), vDSP_Length(frameCount))
            initializedCount = frames.count
        }
        return [Float16](unsafeUninitializedCapacity: frames.count) { buffer, initializedCount in
            channelsFirstFrames.withUnsafeBufferPointer { source in
                convertRowsToFloat16(
                    from: source.baseAddress!, sourceRowStride: frameCount,
                    to: buffer.baseAddress!, destinationRowStride: frameCount,
                    rowCount: channelCount, rowWidth: frameCount)
            }
            initializedCount = frames.count
        }
    }

    /// Replaces a frame x by k * (x - mean) / sqrt(mean((x - mean)^2) + epsilon).
    private static func normalizeAndScaleFrame(_ frame: UnsafeMutablePointer<Float>) {
        let length = vDSP_Length(ModelShape.samplesPerAudioFrame)

        var mean: Float = 0
        vDSP_meanv(frame, 1, &mean, length)
        var negativeMean = -mean
        vDSP_vsadd(frame, 1, &negativeMean, frame, 1, length)

        var meanSquare: Float = 0
        vDSP_measqv(frame, 1, &meanSquare, length)
        var scale = asinhInputScale / (meanSquare + meanSquareEpsilon).squareRoot()
        vDSP_vsmul(frame, 1, &scale, frame, 1, length)
    }
}

/// Rows of float32 rounded to float16, as numpy rounds them. Each stride is how many values apart two rows start, so
/// either side can have padded rows.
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
