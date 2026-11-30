import Accelerate

/// The model's embedder, on the CPU: audio in, normalized 5 ms frames out. Each frame of the clip is normalized to zero
/// mean and unit RMS, scaled by the model's learned k, and passed through asinh.
enum EmbedderAccelerate {
    /// The model's learned k: exp(encoder.embedder.comp.log_k).
    static let asinhInputScale: Float = 0.6448327898979187
    /// Added to each frame's mean square, inside the square root, so a silent frame isn't divided by zero.
    static let meanSquareEpsilon: Float = 1e-6

    /// - Parameter audioSamples: 16 kHz mono.
    /// - Returns: the clip's frames of 80 values, one frame after another. A clip that ends partway through a frame is
    ///   zero-padded to the end of it.
    static func normalizedAudioFrames(from audioSamples: [Float]) -> [Float] {
        let samplesPerFrame = ModelShape.samplesPerAudioFrame
        let frameCount = (audioSamples.count + samplesPerFrame - 1) / samplesPerFrame
        var frames = audioSamples + [Float](repeating: 0, count: frameCount * samplesPerFrame - audioSamples.count)
        frames.withUnsafeMutableBufferPointer { buffer in
            let firstSample = buffer.baseAddress!
            for frameIndex in 0 ..< frameCount {
                normalizeAndScaleFrame(firstSample + frameIndex * samplesPerFrame)
            }
            var valueCount = Int32(buffer.count)
            vvasinhf(firstSample, firstSample, &valueCount)
        }
        return frames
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
