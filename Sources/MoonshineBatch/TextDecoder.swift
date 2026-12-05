import Accelerate
import CoreML

/// The TextDecoder model in a greedy loop, as Hugging Face's generate() runs it: one token per step, the highest-scoring
/// one fed back as the next, with the self-attention cache kept in Core ML state.
struct TextDecoder {
    private static let layerCount = 6
    private static let headCount = 8
    /// The self-attention cache stores each head's 40 numbers padded to 64.
    private static let paddedHeadDimension = 64

    /// Every input, output and state the TextDecoder model has. The self-attention cache is its state: [layer, head,
    /// token position, number].
    static let expectedFeatures: Set<ModelFeature> = {
        let selfAttentionCacheShape = [layerCount, headCount, ModelShape.decoderStepCount, paddedHeadDimension]
        return [
            ModelFeature(.input, "token_id", shape: [1, 1], .int32),
            ModelFeature(.input, "position", shape: [1], .int32),
            ModelFeature(.input, "rotary_cos", shape: [1, ModelShape.decoderHeadDimension], .float16),
            ModelFeature(.input, "rotary_sin", shape: [1, ModelShape.decoderHeadDimension], .float16),
            ModelFeature(.input, "self_attention_mask", shape: [1, 1, 1, ModelShape.decoderStepCount], .float16),
            ModelFeature(.input, "cross_attention_mask", shape: [1, 1, 1, ModelShape.decoderFrameCount], .float16),
            ModelFeature(
                .input, "positioned_encoder_frames",
                shape: [1, ModelShape.decoderFrameCount, ModelShape.encoderChannelCount], .float16),
            ModelFeature(.output, "logits", shape: [1, ModelShape.vocabularySize], .float32),
            ModelFeature(.state, "self_attention_keys", shape: selfAttentionCacheShape, .float16),
            ModelFeature(.state, "self_attention_values", shape: selfAttentionCacheShape, .float16),
        ]
    }()

    private let model: MLModel
    /// [96, 40] each: a row per token position.
    private let rotaryCos: [Float16]
    private let rotarySin: [Float16]

    init(compiledModelURL: URL, configuration: MLModelConfiguration, modelsDirectory: URL) throws {
        let model = try MLModel(contentsOf: compiledModelURL, configuration: configuration)
        try model.verifyInterface(Self.expectedFeatures, modelName: ModelsDirectory.textDecoderName)
        self.model = model
        rotaryCos = try DecoderTable.rotaryCos.load(fromModelsDirectory: modelsDirectory).map { Float16($0) }
        rotarySin = try DecoderTable.rotarySin.load(fromModelsDirectory: modelsDirectory).map { Float16($0) }
    }

    /// - Parameter maximumTokenCount: the length cap, start token included, at most 97.
    /// - Returns: the token ids, from the start token to the end token or as far as the cap allowed, and each step's
    ///   time.
    func decode(
        _ prepared: DecoderPreparation.PreparedInputs, maximumTokenCount: Int
    ) throws -> (tokenIDs: [Int32], steps: [Timing.DecoderStep]) {
        guard maximumTokenCount <= ModelShape.decoderStepCount + 1 else {
            throw Moonshine.Error("a transcript of \(maximumTokenCount) tokens; the decoder has "
                + "\(ModelShape.decoderStepCount) steps")
        }
        // A new state per recording, so nothing is left from the last one.
        let state = model.makeState()
        // One set of inputs for the whole loop: each step changes the step inputs' values in place.
        let stepInputs = try StepInputs(rotaryCos: rotaryCos, rotarySin: rotarySin)
        let inputs = try MLDictionaryFeatureProvider(dictionary: stepInputs.inputs.merging([
            "positioned_encoder_frames": MLFeatureValue(multiArray: prepared.positionedEncoderFrames),
            "cross_attention_mask": MLFeatureValue(multiArray: prepared.crossAttentionMask),
        ]) { _, _ in preconditionFailure("two decoder inputs have the same name") })

        var tokenIDs = [ModelShape.startOfTranscriptTokenID]
        tokenIDs.reserveCapacity(maximumTokenCount)
        var steps: [Timing.DecoderStep] = []
        steps.reserveCapacity(maximumTokenCount - 1)
        while tokenIDs.count < maximumTokenCount {
            let position = tokenIDs.count - 1
            let stepNumber = position + 1
            let (_, buildingInputsDuration) = PartTimer.measure("decoder inputs", number: stepNumber) {
                stepInputs.set(tokenID: tokenIDs[position], position: position)
            }
            let (outputs, predictionDuration) = try PartTimer.measure("decoder prediction", number: stepNumber) {
                try model.prediction(from: inputs, using: state)
            }
            let (nextTokenID, choosingTokenDuration) = try PartTimer.measure("choosing token", number: stepNumber) {
                try Self.indexOfHighestScore(in: Self.logits(from: outputs))
            }
            steps.append(Timing.DecoderStep(
                buildingInputs: buildingInputsDuration, prediction: predictionDuration,
                choosingToken: choosingTokenDuration))
            tokenIDs.append(nextTokenID)
            if nextTokenID == ModelShape.endOfTranscriptTokenID {
                break
            }
        }
        return (tokenIDs, steps)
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
            // The scores must be one run with no row padding, for vDSP to read them in one pass.
            guard scores.count == logits.count, !scores.isEmpty else {
                throw Moonshine.Error("the logits have \(scores.count) stored values for \(logits.count) scores")
            }
            var highestScore: Float = 0
            var highestScoreIndex: vDSP_Length = 0
            vDSP_maxvi(scores.baseAddress!, 1, &highestScore, &highestScoreIndex, vDSP_Length(scores.count))
            return Int32(highestScoreIndex)
        }
    }
}

/// What changes with every step: made once per recording, then updated in place. Positions go up from 0.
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
        tokenID = try .makeZeroed(shape: [1, 1], dataType: .int32)
        position = try .makeZeroed(shape: [1], dataType: .int32)
        let rowShape = [1, ModelShape.decoderHeadDimension]
        rotaryCosRow = try .makeZeroed(shape: rowShape, dataType: .float16)
        rotarySinRow = try .makeZeroed(shape: rowShape, dataType: .float16)
        selfAttentionMask = try .makeZeroed(shape: [1, 1, 1, ModelShape.decoderStepCount], dataType: .float16)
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
        selfAttentionMask.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, _ in
            buffer[newPosition] = 0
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
