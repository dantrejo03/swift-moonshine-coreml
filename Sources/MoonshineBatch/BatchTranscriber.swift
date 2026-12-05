import CoreML
import Dispatch
import Foundation

extension Moonshine {
    /// Speech-to-text for a whole recording at a time, push-to-talk style: record, then transcribe.
    ///
    /// An actor, so its work never runs on the caller's thread. Calls run one at a time on the transcriber's own serial
    /// queue, which keeps Core ML predictions off Swift's shared concurrency threads.
    public actor BatchTranscriber {
        /// How long loading each model took. The first load after an install includes Core ML preparing the model for
        /// this device's Neural Engine, so it takes far longer than later ones.
        public struct ModelLoadDurations: Sendable {
            public let audioEncoder: Duration
            public let textDecoder: Duration
            public var total: Duration { audioEncoder + textDecoder }
        }

        /// What `transcribe(_:)` expects: 16 kHz mono samples in [-1, 1].
        public static let sampleRateHz = ModelShape.sampleRateHz
        /// The longest recording, 15 s. Split longer audio into several.
        public static let maximumRecordingDuration = Duration.milliseconds(
            ModelShape.maximumSampleCount * 1000 / ModelShape.sampleRateHz)

        private let executorQueue = DispatchSerialQueue(label: "Moonshine.BatchTranscriber")
        public nonisolated var unownedExecutor: UnownedSerialExecutor { executorQueue.asUnownedSerialExecutor() }

        public nonisolated let modelLoadDurations: ModelLoadDurations
        nonisolated let tokenizer: Tokenizer
        private let audioEncoder: AudioEncoder
        private let decoderPreparation: DecoderPreparation
        private let textDecoder: TextDecoder

        /// Loads and checks the models from modelsDirectory: AudioEncoder.mlmodelc, TextDecoder.mlmodelc, the decoder's
        /// three tables (audio_positions.f32, rotary_cos.f32, rotary_sin.f32) and tokenizer.json, side by side. In an
        /// app that bundles them, that's `Bundle.main.resourceURL`. They aren't part of this package: the README's
        /// Models section says how to get them.
        public init(modelsDirectory: URL) async throws {
            try ModelsDirectory.verifyEveryFileIsPresent(in: modelsDirectory)
            tokenizer = Tokenizer(tokens: try loadTokenTable(
                from: modelsDirectory.appending(path: ModelsDirectory.tokenizerFileName),
                vocabularySize: ModelShape.vocabularySize, isCompiledTokensFile: false))
            let configuration = MLModelConfiguration()
            configuration.computeUnits = .cpuAndNeuralEngine

            let audioEncoderLoadStart = ContinuousClock.now
            audioEncoder = try AudioEncoder(
                compiledModelURL: ModelsDirectory.compiledModelURL(named: ModelsDirectory.audioEncoderName, in: modelsDirectory),
                configuration: configuration)
            let textDecoderLoadStart = ContinuousClock.now
            textDecoder = try TextDecoder(
                compiledModelURL: ModelsDirectory.compiledModelURL(named: ModelsDirectory.textDecoderName, in: modelsDirectory),
                configuration: configuration, modelsDirectory: modelsDirectory)
            modelLoadDurations = ModelLoadDurations(
                audioEncoder: textDecoderLoadStart - audioEncoderLoadStart,
                textDecoder: ContinuousClock.now - textDecoderLoadStart)

            decoderPreparation = try DecoderPreparation(modelsDirectory: modelsDirectory)
        }

        /// The transcript of a whole recording.
        /// - Parameter samples: 16 kHz mono, in [-1, 1], at most `maximumRecordingDuration` (15 s).
        public func transcribe(_ samples: [Float]) throws -> String {
            try tokenizer.text(fromTokenIDs: transcribeToTokenIDs(samples).tokenIDs)
        }

        /// The transcript, and how long each part of getting it took, for measuring on a device.
        public func transcribeWithTiming(_ samples: [Float]) throws -> (text: String, timing: Timing) {
            let (tokenIDs, timing) = try transcribeToTokenIDs(samples)
            return (try tokenizer.text(fromTokenIDs: tokenIDs), timing)
        }

        /// The token ids, from the start token to the end token, and how long each part took. The clock stops when the
        /// decoder's loop ends; what the encoder made is released after that.
        func transcribeToTokenIDs(_ samples: [Float]) throws -> (tokenIDs: [Int], timing: Timing) {
            try Self.checkRecordingLength(sampleCount: samples.count)
            let (tokenIDs, timing) = try PartTimer.markTranscription {
                let start = ContinuousClock.now
                var encodingTimer = EncodingPartTimer()
                let realEncoderFrameCount = ModelShape.countRealEncoderFrames(sampleCount: samples.count)
                let encoderFrames = try audioEncoder.encode(
                    samples, realEncoderFrameCount: realEncoderFrameCount, timer: &encodingTimer)
                let prepared = try encodingTimer.measure(.decoderPreparation) {
                    try decoderPreparation.prepare(encoderFrames: encoderFrames)
                }
                let encodingEnd = ContinuousClock.now

                let (tokenIDs, decoderSteps) = try textDecoder.decode(
                    prepared, maximumTokenCount: ModelShape.maximumTokenCount(sampleCount: samples.count))
                let end = ContinuousClock.now

                return (tokenIDs, Timing(
                    total: end - start, encoding: encodingEnd - start,
                    encodingParts: encodingTimer.partDurations, decoderSteps: decoderSteps))
            }
            return (tokenIDs.map(Int.init), timing)
        }

        static func checkRecordingLength(sampleCount: Int) throws {
            guard sampleCount > 0 else {
                throw Moonshine.Error("there's no audio to transcribe")
            }
            guard sampleCount <= ModelShape.maximumSampleCount else {
                throw Moonshine.Error("the recording has \(sampleCount) samples; the transcriber takes at most "
                    + "\(ModelShape.maximumSampleCount) (\(maximumRecordingDuration)). Split it into several.")
            }
        }
    }
}
