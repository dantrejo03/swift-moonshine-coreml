import CoreML

/// The fixed numbers of Moonshine Streaming Tiny and of this conversion of it. Every Core ML shape is fixed, so a model
/// converted with other sizes fails its shape check when it's loaded rather than in the middle of a transcription.
enum ModelShape {
    static let sampleRateHz = 16_000
    /// 5 ms: the embedder's frames.
    static let samplesPerAudioFrame = 80
    /// The encoder's two stride-2 convolutions halve the audio frames twice: one encoder frame per 20 ms.
    static let audioFramesPerEncoderFrame = 4
    static let encoderChannelCount = 320
    /// The decoder is sized for 750 encoder frames, which is 15 s: the longest recording.
    static let decoderFrameCount = 750
    static let maximumSampleCount = decoderFrameCount * audioFramesPerEncoderFrame * samplesPerAudioFrame
    /// The longest transcript is 97 tokens, start token included, and its last one is never fed back.
    static let decoderStepCount = 96
    static let decoderHeadDimension = 40
    static let vocabularySize = 32_768
    static let startOfTranscriptTokenID: Int32 = 1
    static let endOfTranscriptTokenID: Int32 = 2
    static let maximumTokensPerSecondOfAudio = 6.5
    /// Added to an attention score that isn't allowed.
    static let disallowedScore: Float16 = -1e4

    /// How many encoder frames a clip of this many samples makes: rounded up to whole 5 ms frames, then halved twice,
    /// rounding up, by the encoder's two stride-2 convolutions.
    static func countRealEncoderFrames(sampleCount: Int) -> Int {
        let audioFrameCount = (sampleCount + samplesPerAudioFrame - 1) / samplesPerAudioFrame
        let halvedOnce = (audioFrameCount - 1) / 2 + 1
        return (halvedOnce - 1) / 2 + 1
    }

    /// The transcript length cap, start token included, counted the way Hugging Face's generate() counts max_length.
    static func maximumTokenCount(sampleCount: Int) -> Int {
        Int(Double(sampleCount) / Double(sampleRateHz) * maximumTokensPerSecondOfAudio)
    }
}

/// The decoder's tables, raw little-endian float32, which sit beside the models.
enum DecoderTable: String, CaseIterable {
    /// [750, 320]: the position added to each encoder frame before the decoder.
    case audioPositions = "audio_positions"
    /// [96, 40] each: the decoder's rotary cosines and sines, one row per token position.
    case rotaryCos = "rotary_cos"
    case rotarySin = "rotary_sin"

    var fileName: String { "\(rawValue).f32" }

    private var valueCount: Int {
        switch self {
        case .audioPositions: ModelShape.decoderFrameCount * ModelShape.encoderChannelCount
        case .rotaryCos, .rotarySin: ModelShape.decoderStepCount * ModelShape.decoderHeadDimension
        }
    }

    /// - Throws: if the file has another size, as tables exported for other shapes would.
    func load(fromModelsDirectory modelsDirectory: URL) throws -> [Float] {
        let data = try Data(contentsOf: modelsDirectory.appending(path: fileName))
        guard data.count == valueCount * MemoryLayout<Float>.stride else {
            throw Moonshine.Error(
                "\(fileName) has \(data.count) bytes; this version of MoonshineCoreML expects \(valueCount) float32 values")
        }
        return [Float](unsafeUninitializedCapacity: valueCount) { buffer, initializedCount in
            initializedCount = data.copyBytes(to: buffer) / MemoryLayout<Float>.stride
        }
    }
}

extension MLModel {
    func requireShape(_ expectedShape: [Int], ofInput name: String) throws {
        try requireShape(expectedShape, name: name, description: modelDescription.inputDescriptionsByName[name])
    }

    func requireShape(_ expectedShape: [Int], ofOutput name: String) throws {
        try requireShape(expectedShape, name: name, description: modelDescription.outputDescriptionsByName[name])
    }

    private func requireShape(_ expectedShape: [Int], name: String, description: MLFeatureDescription?) throws {
        let shape = description?.multiArrayConstraint?.shape.map(\.intValue)
        guard shape == expectedShape else {
            throw Moonshine.Error("the model's \(name) is \(shape.map { "\($0)" } ?? "missing"); this version of "
                + "MoonshineCoreML expects \(expectedShape). Are the models from the release it works with?")
        }
    }
}
