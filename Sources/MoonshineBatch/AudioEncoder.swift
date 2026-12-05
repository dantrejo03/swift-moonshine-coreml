import CoreML

/// The AudioEncoder model, with the CPU steps before and after it. The recording becomes 5 ms frames in the encoder's
/// layout (AudioEmbedder). Then the encoder takes them 256 encoder frames at a time, handing each chunk's cache to the
/// next, and the frames each chunk keeps are joined into one row of 320 per encoder frame.
struct AudioEncoder {
    /// One prediction's chunk: 256 encoder frames from firstFrame, of which the first keptFrameCount are kept.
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
    /// The encoder's transformer layers, each of which keeps past keys and values.
    private static let layerCount = 6
    /// Each of the encoder's two convolutions needs its last 4 inputs from the chunk before.
    private static let convolutionInputsKeptFrameCount = 4
    /// The encoder's cache: what each prediction hands the next, as "new_" + the name, all float16. The second
    /// convolution works on twice the channels of the first.
    private static let cacheInputs: [(name: String, shape: [Int])] = [
        ("first_convolution_inputs", [1, ModelShape.encoderChannelCount, 1, convolutionInputsKeptFrameCount]),
        ("second_convolution_inputs", [1, 2 * ModelShape.encoderChannelCount, 1, convolutionInputsKeptFrameCount]),
        ("past_keys", [layerCount, ModelShape.encoderChannelCount, 1, pastFrameCount]),
        ("past_values", [layerCount, ModelShape.encoderChannelCount, 1, pastFrameCount]),
    ]
    private static let cacheInputNames = cacheInputs.map(\.name)

    /// Every input and output the AudioEncoder model has.
    static let expectedFeatures = Set([
        ModelFeature(
            .input, "channels_first_audio_frames", shape: [1, ModelShape.samplesPerAudioFrame, 1, audioFramesPerChunk],
            .float16),
        ModelFeature(.input, "key_mask", shape: [1, pastFrameCount + chunkFrameCount, 1, 1], .float16),
        ModelFeature(.output, "encoder_frames", shape: [1, ModelShape.encoderChannelCount, 1, chunkFrameCount], .float16),
    ] + cacheInputs.flatMap { cacheInput in [
        ModelFeature(.input, cacheInput.name, shape: cacheInput.shape, .float16),
        ModelFeature(.output, "new_\(cacheInput.name)", shape: cacheInput.shape, .float16),
    ] })

    private let model: MLModel
    /// The first chunk's cache: zeros. The convolutions' zeros are the model's own padding; the keys and values are
    /// hidden by the first chunk's key mask, so any values would do.
    private let emptyCache: [MLFeatureValue]

    init(compiledModelURL: URL, configuration: MLModelConfiguration) throws {
        let model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        try model.verifyInterface(Self.expectedFeatures, modelName: ModelsDirectory.audioEncoderName)
        emptyCache = try Self.cacheInputs.map { cacheInput in
            MLFeatureValue(multiArray: try .makeZeroed(shape: cacheInput.shape, dataType: .float16))
        }
        self.model = model
    }

    /// The predictions that cover a recording of realEncoderFrameCount frames. Each but the last keeps all but its
    /// lookahead frames and the next starts where they end; the last keeps the rest.
    static func plan(realEncoderFrameCount: Int) -> [Chunk] {
        precondition(realEncoderFrameCount >= 1, "a recording has at least 1 encoder frame")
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

    /// - Returns: the recording's encoder frames and no padding, 320 values each, one frame after another.
    func encode(_ samples: [Float], realEncoderFrameCount: Int, timer: inout EncodingPartTimer) throws -> [Float] {
        let audioFrames = timer.measure(.embedding) {
            AudioEmbedder.normalizedFrames(from: samples)
        }
        let channelsFirstFrames = timer.measure(.reformatting) {
            AudioEmbedder.channelsFirstFloat16(audioFrames)
        }
        var encoderFrames = timer.measure(.joiningFrames) {
            [Float](repeating: 0, count: realEncoderFrameCount * ModelShape.encoderChannelCount)
        }
        var cache = emptyCache
        for (chunkIndex, chunk) in Self.plan(realEncoderFrameCount: realEncoderFrameCount).enumerated() {
            let chunkNumber = chunkIndex + 1
            let inputs = try timer.measure(.encoderInputs, chunkNumber: chunkNumber) {
                var inputs = Dictionary(uniqueKeysWithValues: zip(Self.cacheInputNames, cache))
                inputs["channels_first_audio_frames"] = try Self.audioChunk(
                    from: channelsFirstFrames, firstEncoderFrame: chunk.firstFrame)
                inputs["key_mask"] = try Self.keyMask(
                    remainingFrameCount: realEncoderFrameCount - chunk.firstFrame, isFirst: chunkIndex == 0)
                return try MLDictionaryFeatureProvider(dictionary: inputs)
            }
            let outputs = try timer.measure(.encoderPrediction, chunkNumber: chunkNumber) {
                try model.prediction(from: inputs)
            }
            try timer.measure(.joiningFrames, chunkNumber: chunkNumber) {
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
        }
        return encoderFrames
    }

    /// The chunk's 5 ms frames, zero-padded past the end of the recording: float16 [1, 80, 1, 1024].
    private static func audioChunk(from channelsFirstFrames: [Float16], firstEncoderFrame: Int) throws -> MLFeatureValue {
        let channelCount = ModelShape.samplesPerAudioFrame
        let recordingAudioFrameCount = channelsFirstFrames.count / channelCount
        let firstAudioFrame = firstEncoderFrame * ModelShape.audioFramesPerEncoderFrame
        let copiedFrameCount = max(0, min(audioFramesPerChunk, recordingAudioFrameCount - firstAudioFrame))
        let chunk = try MLMultiArray.makeZeroed(shape: [1, channelCount, 1, audioFramesPerChunk], dataType: .float16)
        chunk.withUnsafeMutableBufferPointer(ofType: Float16.self) { destination, strides in
            channelsFirstFrames.withUnsafeBufferPointer { source in
                for channel in 0 ..< channelCount {
                    let sourceStart = channel * recordingAudioFrameCount + firstAudioFrame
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
    /// has no past frames, and a chunk's frames past the end of the recording are masked too.
    private static func keyMask(remainingFrameCount: Int, isFirst: Bool) throws -> MLFeatureValue {
        let keyMask = try MLMultiArray.makeZeroed(shape: [1, pastFrameCount + chunkFrameCount, 1, 1], dataType: .float16)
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

    /// Copies the kept frames from a chunk's output, float16 [1, 320, 1, 256] read through its strides since Core ML may
    /// pad its rows, into float32 rows of 320, one per encoder frame of the recording.
    private static func copy(_ chunk: Chunk, from chunkFrames: MLMultiArray, into destination: UnsafeMutableBufferPointer<Float>) {
        let channelCount = ModelShape.encoderChannelCount
        chunkFrames.withUnsafeBufferPointer(ofType: Float16.self) { source in
            let sourceStrides = chunkFrames.integerStrides
            for frame in 0 ..< chunk.keptFrameCount {
                let destinationRow = (chunk.firstFrame + frame) * channelCount
                for channel in 0 ..< channelCount {
                    destination[destinationRow + channel] = Float(source[channel * sourceStrides[1] + frame * sourceStrides[3]])
                }
            }
        }
    }
}
