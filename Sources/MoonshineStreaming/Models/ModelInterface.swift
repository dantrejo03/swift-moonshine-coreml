import CoreML

extension ModelName {
    /// Every input, output and state this model must have. The cross-attention keys and values go into the decoder as
    /// float16, and the decoder's state and cross-attention rows are padded from 40 numbers to 64 (see TinyModel.Decoder).
    var expectedFeatures: Set<ModelFeature> {
        typealias Shape = TinyModel
        let fourFrameShape = [1, Shape.Adapter.memoryFramesPerCall, Shape.Encoder.frameWidth]
        let memoryFrameShape = [1, Shape.Adapter.memoryFramesPerCall, Shape.Adapter.memoryFrameWidth]
        let encoderWindowLength = Shape.Encoder.windowFrameCount
        let crossAttentionShape = Shape.Decoder.attentionCacheShape(
            rowCount: Shape.Decoder.maximumMemoryFrameCount, numbersPerRow: Shape.Decoder.paddedHeadWidth)
        let selfAttentionShape = Shape.Decoder.attentionCacheShape(
            rowCount: Shape.Decoder.maximumTokenCount, numbersPerRow: Shape.Decoder.paddedHeadWidth)
        let newCrossAttentionRowsShape = Shape.Decoder.attentionCacheShape(rowCount: Shape.Adapter.memoryFramesPerCall)

        let features: [ModelFeature] = switch self {
        case .frontend: [
            ModelFeature(.input, FeatureName.Frontend.audioChunk, shape: [1, Shape.Audio.samplesPerChunk], .float32),
            ModelFeature(.input, FeatureName.Frontend.conv1Buffer, shape: Shape.Frontend.conv1BufferShape, .float32),
            ModelFeature(.input, FeatureName.Frontend.conv2Buffer, shape: Shape.Frontend.conv2BufferShape, .float32),
            ModelFeature(.output, FeatureName.Frontend.featureFrames, shape: fourFrameShape, .float32),
            ModelFeature(.output, FeatureName.Frontend.conv1BufferOut, shape: Shape.Frontend.conv1BufferShape, .float32),
            ModelFeature(.output, FeatureName.Frontend.conv2BufferOut, shape: Shape.Frontend.conv2BufferShape, .float32),
        ]
        case .encoder: [
            ModelFeature(.input, FeatureName.Encoder.featureFrames, shape: [1, encoderWindowLength, Shape.Encoder.frameWidth], .float32),
            ModelFeature(.input, FeatureName.Encoder.featureFrameIsReal, shape: [1, encoderWindowLength], .float32),
            ModelFeature(.output, FeatureName.Encoder.encodedFrames, shape: [1, encoderWindowLength, Shape.Encoder.frameWidth], .float32),
        ]
        case .adapter: [
            ModelFeature(.input, FeatureName.Adapter.encodedFrames, shape: fourFrameShape, .float32),
            ModelFeature(.input, FeatureName.Adapter.positionOffset, shape: [1], .int32),
            ModelFeature(.output, FeatureName.Adapter.memoryFrames, shape: memoryFrameShape, .float32),
        ]
        case .crossKeyValue: [
            ModelFeature(.input, FeatureName.CrossKeyValue.memoryFrames, shape: memoryFrameShape, .float32),
            ModelFeature(.output, FeatureName.CrossKeyValue.newKeys, shape: newCrossAttentionRowsShape, .float32),
            ModelFeature(.output, FeatureName.CrossKeyValue.newValues, shape: newCrossAttentionRowsShape, .float32),
        ]
        case .decoderStep: [
            ModelFeature(.input, FeatureName.DecoderStep.token, shape: [1, 1], .int32),
            ModelFeature(.input, FeatureName.DecoderStep.position, shape: [1], .int32),
            ModelFeature(.input, FeatureName.DecoderStep.crossAttentionKeys, shape: crossAttentionShape, .float16),
            ModelFeature(.input, FeatureName.DecoderStep.crossAttentionValues, shape: crossAttentionShape, .float16),
            ModelFeature(.input, FeatureName.DecoderStep.memoryFrameIsReal, shape: [1, Shape.Decoder.maximumMemoryFrameCount], .float32),
            ModelFeature(.output, FeatureName.DecoderStep.logits, shape: [1, 1, Shape.Tokens.vocabularySize], .float32),
            ModelFeature(.state, FeatureName.DecoderStep.selfAttentionKeys, shape: selfAttentionShape, .float16),
            ModelFeature(.state, FeatureName.DecoderStep.selfAttentionValues, shape: selfAttentionShape, .float16),
        ]
        }
        return Set(features)
    }
}

extension MLFeatureProvider {
    /// One float32 output of a prediction, checked against the shape the caller expects.
    func float32Output(named outputName: String, of modelName: ModelName, shape: [Int]) throws -> MLMultiArray {
        guard let array = featureValue(for: outputName)?.multiArrayValue else {
            throw Moonshine.Error("\(modelName.rawValue) returned no \(outputName)")
        }
        guard array.dataType == .float32, array.integerShape == shape else {
            throw Moonshine.Error(
                "\(modelName.rawValue)'s \(outputName) is \(array.integerShape) \(array.dataType.name), "
                    + "expected \(shape) float32")
        }
        return array
    }
}
