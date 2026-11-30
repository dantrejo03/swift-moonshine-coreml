import CoreML

/// The TextDecoder model in a greedy loop, as Hugging Face's generate() runs it: one token per step, the highest-scoring
/// one fed back as the next, with the self-attention cache kept in Core ML state.
struct StatefulDecoder {
    private let model: MLModel
    /// [96, 40] each: a row per token position.
    private let rotaryCos: [Float16]
    private let rotarySin: [Float16]

    init(compiledModelURL: URL, configuration: MLModelConfiguration, modelsDirectory: URL) throws {
        let model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        try model.requireShape([1, 1, 1, ModelShape.decoderStepCount], ofInput: "self_attention_mask")
        try model.requireShape([1, 1, 1, ModelShape.decoderFrameCount], ofInput: "cross_attention_mask")
        try model.requireShape(
            [1, ModelShape.decoderFrameCount, ModelShape.encoderChannelCount], ofInput: "positioned_encoder_frames")
        try model.requireShape([1, ModelShape.decoderHeadDimension], ofInput: "rotary_cos")
        try model.requireShape([1, ModelShape.vocabularySize], ofOutput: "logits")
        self.model = model
        rotaryCos = try DecoderTable.rotaryCos.load(fromModelsDirectory: modelsDirectory).map { Float16($0) }
        rotarySin = try DecoderTable.rotarySin.load(fromModelsDirectory: modelsDirectory).map { Float16($0) }
    }

    /// - Parameter maximumTokenCount: the length cap, start token included, at most 97.
    /// - Returns: the token ids, from the start token to the end token, or as far as the cap allowed.
    func decode(_ prepared: DecoderPreparation.PreparedInputs, maximumTokenCount: Int) throws -> [Int32] {
        guard maximumTokenCount <= ModelShape.decoderStepCount + 1 else {
            throw Moonshine.Error("a transcript of \(maximumTokenCount) tokens; the decoder has "
                + "\(ModelShape.decoderStepCount) steps")
        }
        // A new state per clip, so nothing is left from the last one.
        let state = model.makeState()
        let stepInputs = try StepInputs(rotaryCos: rotaryCos, rotarySin: rotarySin)
        let inputs = try MLDictionaryFeatureProvider(dictionary: stepInputs.inputs.merging([
            "positioned_encoder_frames": MLFeatureValue(multiArray: prepared.positionedEncoderFrames),
            "cross_attention_mask": MLFeatureValue(multiArray: prepared.crossAttentionMask),
        ]) { _, _ in preconditionFailure("two decoder inputs have the same name") })

        var tokenIDs = [ModelShape.startOfTranscriptTokenID]
        while tokenIDs.count < maximumTokenCount {
            let position = tokenIDs.count - 1
            stepInputs.set(tokenID: tokenIDs[position], position: position)
            let outputs = try model.prediction(from: inputs, using: state)
            let nextTokenID = try Self.indexOfHighestScore(in: Self.logits(from: outputs))
            tokenIDs.append(nextTokenID)
            if nextTokenID == ModelShape.endOfTranscriptTokenID {
                break
            }
        }
        return tokenIDs
    }

    private static func logits(from outputs: MLFeatureProvider) throws -> MLMultiArray {
        guard let logits = outputs.featureValue(for: "logits")?.multiArrayValue, logits.dataType == .float32 else {
            throw Moonshine.Error("the text decoder returned no float32 logits")
        }
        return logits
    }

    /// The first of equal highest scores, as torch.argmax picks.
    private static func indexOfHighestScore(in logits: MLMultiArray) throws -> Int32 {
        try logits.withUnsafeBufferPointer(ofType: Float.self) { scores in
            guard scores.count == logits.count, !scores.isEmpty else {
                throw Moonshine.Error("the logits have \(scores.count) stored values for \(logits.count) scores")
            }
            var bestIndex = 0
            var bestScore = scores[0]
            for index in 1 ..< scores.count where scores[index] > bestScore {
                bestIndex = index
                bestScore = scores[index]
            }
            return Int32(bestIndex)
        }
    }
}

/// What changes with every step: made once per clip, then updated in place. Positions go up from 0.
private struct StepInputs {
    private let tokenID: MLMultiArray
    private let position: MLMultiArray
    private let rotaryCosRow: MLMultiArray
    private let rotarySinRow: MLMultiArray
    private let selfAttentionMask: MLMultiArray
    private let rotaryCos: [Float16]
    private let rotarySin: [Float16]

    init(rotaryCos: [Float16], rotarySin: [Float16]) throws {
        self.rotaryCos = rotaryCos
        self.rotarySin = rotarySin
        tokenID = try MLMultiArray(shape: [1, 1], dataType: .int32)
        position = try MLMultiArray(shape: [1], dataType: .int32)
        let rowShape = [1, NSNumber(value: ModelShape.decoderHeadDimension)]
        rotaryCosRow = try MLMultiArray(shape: rowShape, dataType: .float16)
        rotarySinRow = try MLMultiArray(shape: rowShape, dataType: .float16)
        selfAttentionMask = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: ModelShape.decoderStepCount)], dataType: .float16)
        selfAttentionMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            buffer.update(repeating: ModelShape.disallowedScore)
        }
    }

    var inputs: [String: MLFeatureValue] {
        [
            "token_id": MLFeatureValue(multiArray: tokenID),
            "position": MLFeatureValue(multiArray: position),
            "rotary_cos": MLFeatureValue(multiArray: rotaryCosRow),
            "rotary_sin": MLFeatureValue(multiArray: rotarySinRow),
            "self_attention_mask": MLFeatureValue(multiArray: selfAttentionMask),
        ]
    }

    /// The positions this token may look at are those before it, which earlier steps opened, and its own.
    func set(tokenID newTokenID: Int32, position newPosition: Int) {
        tokenID.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in buffer[0] = newTokenID }
        position.withUnsafeMutableBufferPointer(ofType: Int32.self) { buffer, _ in buffer[0] = Int32(newPosition) }
        selfAttentionMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
            buffer[newPosition * strides[3]] = 0
        }
        let width = ModelShape.decoderHeadDimension
        let row = (newPosition * width) ..< ((newPosition + 1) * width)
        for (array, table) in [(rotaryCosRow, rotaryCos), (rotarySinRow, rotarySin)] {
            array.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
                _ = buffer.update(fromContentsOf: table[row])
            }
        }
    }
}
