import CoreML
import Dispatch
import Foundation

extension Moonshine {
    /// Speech-to-text for a whole recording at a time, push-to-talk style: record, then transcribe.
    ///
    /// An actor, so its work never runs on the caller's thread. Calls run one at a time on the transcriber's own serial
    /// queue, which keeps Core ML predictions off Swift's shared concurrency threads.
    public actor Transcriber {
        /// What `transcribe(_:)` expects: 16 kHz mono samples in [-1, 1].
        public static let sampleRateHz = ModelShape.sampleRateHz
        /// The longest recording, 15 s. Split longer audio into several.
        public static let maximumRecordingDuration = Duration.milliseconds(
            ModelShape.maximumSampleCount * 1000 / ModelShape.sampleRateHz)

        private let executorQueue = DispatchSerialQueue(label: "Moonshine.Transcriber")
        public nonisolated var unownedExecutor: UnownedSerialExecutor { executorQueue.asUnownedSerialExecutor() }

        nonisolated let tokenizer: Tokenizer
        private let encoder: ChunkedEncoder
        private let decoderPreparation: DecoderPreparation
        private let decoder: StatefulDecoder

        /// Loads and checks the models from modelsDirectory: AudioEncoder.mlmodelc, TextDecoder.mlmodelc, the decoder's
        /// three tables (audio_positions.f32, rotary_cos.f32, rotary_sin.f32) and tokenizer.json, side by side. In an
        /// app that bundles them, that's `Bundle.main.resourceURL`. They aren't part of this package: the README's
        /// Models section says how to get them. The first load on a device takes seconds while Core ML prepares the
        /// models for its Neural Engine; later loads are faster.
        public init(modelsDirectory: URL) async throws {
            try ModelsDirectory.verifyEveryFileIsPresent(in: modelsDirectory)
            let configuration = MLModelConfiguration()
            configuration.computeUnits = .cpuAndNeuralEngine
            tokenizer = try Tokenizer(contentsOf: modelsDirectory.appending(path: ModelsDirectory.tokenizerFileName))
            encoder = try ChunkedEncoder(
                compiledModelURL: ModelsDirectory.compiledModelURL(named: ModelsDirectory.audioEncoderName, in: modelsDirectory),
                configuration: configuration)
            decoderPreparation = try DecoderPreparation(modelsDirectory: modelsDirectory)
            decoder = try StatefulDecoder(
                compiledModelURL: ModelsDirectory.compiledModelURL(named: ModelsDirectory.textDecoderName, in: modelsDirectory),
                configuration: configuration, modelsDirectory: modelsDirectory)
        }

        /// The transcript of a whole recording.
        /// - Parameter samples: 16 kHz mono, in [-1, 1], at most `maximumRecordingDuration` (15 s).
        public func transcribe(_ samples: [Float]) throws -> String {
            try tokenizer.text(forTokenIDs: transcribeToTokenIDs(samples))
        }

        /// The token ids, from the start token to the end token.
        func transcribeToTokenIDs(_ samples: [Float]) throws -> [Int] {
            try Self.checkRecordingLength(sampleCount: samples.count)
            let realEncoderFrameCount = ModelShape.countRealEncoderFrames(sampleCount: samples.count)
            let encoderFrames = try encoder.encode(samples, realEncoderFrameCount: realEncoderFrameCount)
            let prepared = try decoderPreparation.prepare(encoderFrames: encoderFrames)
            let tokenIDs = try decoder.decode(
                prepared, maximumTokenCount: ModelShape.maximumTokenCount(sampleCount: samples.count))
            return tokenIDs.map(Int.init)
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
