import CoreML

/// The AudioEncoder model, with the CPU steps before and after it. The audio becomes 5 ms frames (EmbedderAccelerate)
/// in the encoder's layout (AudioFrameReformatter). Then the encoder takes them 256 encoder frames at a time, handing
/// each chunk's cache to the next, and the frames each chunk keeps are joined into one row of 320 per encoder frame.
struct ChunkedEncoder {
    /// One call's chunk: 256 encoder frames from firstFrame, of which the first keptFrameCount are kept.
    struct Chunk: Equatable {
        let firstFrame: Int
        let keptFrameCount: Int
    }

    static let chunkFrameCount = 256
    /// A chunk's last frames can't see as far ahead as the encoder's lookahead layers look, so they're dropped, and the
    /// next chunk starts at the first of them.
    static let lookaheadFrameCount = 16
    /// The keys and values each chunk gets from the one before it.
    static let pastFrameCount = 16
    static let audioFramesPerChunk = chunkFrameCount * ModelShape.audioFramesPerEncoderFrame
    /// The encoder's cache: what each call hands the next, as "new_" + the name.
    private static let cacheInputNames = [
        "first_convolution_inputs", "second_convolution_inputs", "past_keys", "past_values",
    ]

    private let model: MLModel
    /// The first chunk's cache: zeros. The convolutions' zeros are the model's own padding; the keys and values are
    /// hidden by the first chunk's key mask, so any values would do.
    private let emptyCache: [MLFeatureValue]

    init(compiledModelURL: URL, configuration: MLModelConfiguration) throws {
        let model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        try model.requireShape(
            [1, ModelShape.samplesPerAudioFrame, 1, Self.audioFramesPerChunk], ofInput: "channels_first_audio_frames")
        try model.requireShape([1, Self.pastFrameCount + Self.chunkFrameCount, 1, 1], ofInput: "key_mask")
        try model.requireShape([1, ModelShape.encoderChannelCount, 1, Self.chunkFrameCount], ofOutput: "encoder_frames")
        emptyCache = try Self.cacheInputNames.map { name in
            guard let constraint = model.modelDescription.inputDescriptionsByName[name]?.multiArrayConstraint,
                  constraint.dataType == .float16
            else {
                throw Moonshine.Error("the audio encoder has no float16 \(name) input")
            }
            let array = try MLMultiArray(shape: constraint.shape, dataType: .float16)
            array.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in buffer.update(repeating: 0) }
            return MLFeatureValue(multiArray: array)
        }
        self.model = model
    }

    /// The calls that cover a clip of realEncoderFrameCount frames. Each but the last keeps all but its lookahead frames
    /// and the next starts where they end; the last keeps the rest.
    static func plan(realEncoderFrameCount: Int) -> [Chunk] {
        precondition(realEncoderFrameCount >= 1, "a clip has at least 1 encoder frame")
        var chunks: [Chunk] = []
        var firstFrame = 0
        while firstFrame < realEncoderFrameCount {
            let isLast = firstFrame + chunkFrameCount >= realEncoderFrameCount
            let keptFrameCount = isLast ? realEncoderFrameCount - firstFrame : chunkFrameCount - lookaheadFrameCount
            chunks.append(Chunk(firstFrame: firstFrame, keptFrameCount: keptFrameCount))
            firstFrame += keptFrameCount
        }
        return chunks
    }

    /// - Returns: the clip's encoder frames and no padding, 320 values each, one frame after another.
    func encode(_ audioSamples: [Float], realEncoderFrameCount: Int) throws -> [Float] {
        let channelsFirstFrames = AudioFrameReformatter.channelsFirstFloat16Frames(
            from: EmbedderAccelerate.normalizedAudioFrames(from: audioSamples))
        let channelCount = ModelShape.encoderChannelCount
        var encoderFrames = [Float](repeating: 0, count: realEncoderFrameCount * channelCount)
        var cache = emptyCache
        for (chunkIndex, chunk) in Self.plan(realEncoderFrameCount: realEncoderFrameCount).enumerated() {
            var inputs = Dictionary(uniqueKeysWithValues: zip(Self.cacheInputNames, cache))
            inputs["channels_first_audio_frames"] = try Self.audioChunk(
                from: channelsFirstFrames, firstEncoderFrame: chunk.firstFrame)
            inputs["key_mask"] = try Self.keyMask(
                remainingFrameCount: realEncoderFrameCount - chunk.firstFrame, isFirst: chunkIndex == 0)
            let outputs = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))

            guard let chunkFrames = outputs.featureValue(for: "encoder_frames")?.multiArrayValue,
                  chunkFrames.dataType == .float16
            else {
                throw Moonshine.Error("the audio encoder returned no float16 encoder_frames")
            }
            encoderFrames.withUnsafeMutableBufferPointer { buffer in
                Self.copy(chunk, from: chunkFrames, into: buffer)
            }
            cache = try Self.cacheInputNames.map { name in
                guard let value = outputs.featureValue(for: "new_\(name)") else {
                    throw Moonshine.Error("the audio encoder returned no new_\(name)")
                }
                return value
            }
        }
        return encoderFrames
    }

    /// The chunk's 5 ms frames, zero-padded past the end of the clip: float16 [1, 80, 1, 1024], written through its
    /// strides, since Core ML may pad rows.
    private static func audioChunk(from channelsFirstFrames: [Float16], firstEncoderFrame: Int) throws -> MLFeatureValue {
        let channelCount = ModelShape.samplesPerAudioFrame
        let clipAudioFrameCount = channelsFirstFrames.count / channelCount
        let firstAudioFrame = firstEncoderFrame * ModelShape.audioFramesPerEncoderFrame
        let copiedFrameCount = max(0, min(audioFramesPerChunk, clipAudioFrameCount - firstAudioFrame))
        let chunk = try MLMultiArray(
            shape: [1, NSNumber(value: channelCount), 1, NSNumber(value: audioFramesPerChunk)], dataType: .float16)
        chunk.withUnsafeMutableBufferPointer(ofType: Float16.self) { destination, strides in
            destination.update(repeating: 0)
            channelsFirstFrames.withUnsafeBufferPointer { source in
                for channel in 0 ..< channelCount {
                    let sourceStart = channel * clipAudioFrameCount + firstAudioFrame
                    let destinationStart = channel * strides[1]
                    for frame in 0 ..< copiedFrameCount {
                        destination[destinationStart + frame * strides[3]] = source[sourceStart + frame]
                    }
                }
            }
        }
        return MLFeatureValue(multiArray: chunk)
    }

    /// float16 [1, 16 + 256, 1, 1]: 0 for each frame a query may look at, disallowedScore for the rest. The first chunk
    /// has no past frames, and a chunk's frames past the end of the clip are masked too.
    private static func keyMask(remainingFrameCount: Int, isFirst: Bool) throws -> MLFeatureValue {
        let keyMask = try MLMultiArray(
            shape: [1, NSNumber(value: pastFrameCount + chunkFrameCount), 1, 1], dataType: .float16)
        keyMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
            let keyStride = strides[1]
            for past in 0 ..< pastFrameCount {
                buffer[past * keyStride] = isFirst ? ModelShape.disallowedScore : 0
            }
            for frame in 0 ..< chunkFrameCount {
                buffer[(pastFrameCount + frame) * keyStride] = frame < remainingFrameCount ? 0 : ModelShape.disallowedScore
            }
        }
        return MLFeatureValue(multiArray: keyMask)
    }

    /// Copies the kept frames from a chunk's output, float16 [1, 320, 1, 256] read through its strides, into float32
    /// rows of 320, one per encoder frame of the clip.
    private static func copy(_ chunk: Chunk, from chunkFrames: MLMultiArray, into destination: UnsafeMutableBufferPointer<Float>) {
        let channelCount = ModelShape.encoderChannelCount
        chunkFrames.withUnsafeBufferPointer(ofType: Float16.self) { source in
            let sourceStrides = chunkFrames.strides.map(\.intValue)
            for frame in 0 ..< chunk.keptFrameCount {
                let destinationRow = (chunk.firstFrame + frame) * channelCount
                for channel in 0 ..< channelCount {
                    destination[destinationRow + channel] = Float(source[channel * sourceStrides[1] + frame * sourceStrides[3]])
                }
            }
        }
    }
}
