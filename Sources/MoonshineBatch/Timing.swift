import os

extension Moonshine.BatchTranscriber {
    /// How long one transcription took, part by part: from having the recording to having its last token, which is what
    /// a person waits after releasing the button. Turning the tokens into text comes after and isn't counted.
    ///
    /// Every transcription is timed: a clock read costs tens of nanoseconds, so the timed path is the one that ships.
    public struct Timing: Sendable {
        /// What runs between having the recording and the decoder's first step, in the order it runs.
        public enum EncodingPart: CaseIterable, Sendable {
            /// AudioEmbedder: the recording as normalized 5 ms frames.
            case embedding
            /// AudioEmbedder: those frames channels first, in float16, as the audio encoder takes them.
            case reformatting
            /// One chunk's encoder inputs: its audio frames, its key mask and the cache from the chunk before.
            case encoderInputs
            /// The audio encoder's Core ML prediction, once per chunk.
            case encoderPrediction
            /// Making the decoder's frames, then once per chunk copying in the frames it keeps and handing its cache on.
            case joiningFrames
            /// DecoderPreparation: positions added, padded to 750 frames in float16, and the cross-attention mask.
            case decoderPreparation

            /// Also the part's interval name in Instruments (Points of Interest).
            public var name: StaticString {
                switch self {
                case .embedding: "embedding"
                case .reformatting: "reformatting"
                case .encoderInputs: "encoder inputs"
                case .encoderPrediction: "encoder prediction"
                case .joiningFrames: "joining frames"
                case .decoderPreparation: "decoder preparation"
                }
            }
        }

        /// One run of an encoding part. A part that runs once per chunk has one per chunk.
        public struct EncodingPartDuration: Sendable {
            public let part: EncodingPart
            public let duration: Duration
        }

        /// One decoder step, which picks one token.
        public struct DecoderStep: Sendable {
            /// Setting the token, position, rotary rows and self-attention mask, in place.
            public let buildingInputs: Duration
            /// The text decoder's Core ML prediction.
            public let prediction: Duration
            /// Reading the logits and finding the highest score.
            public let choosingToken: Duration

            public var total: Duration { buildingInputs + prediction + choosingToken }
        }

        /// Everything, start to end.
        public let total: Duration
        /// Until the decoder's first step can start.
        public let encoding: Duration
        public let encodingParts: [EncodingPartDuration]
        public let decoderSteps: [DecoderStep]

        /// The decoder's loop: every step and the loop around them.
        public var decoding: Duration { total - encoding }
        public var encoderPredictionTotal: Duration { total(of: .encoderPrediction) }
        public var decoderPredictionTotal: Duration { decoderSteps.map(\.prediction).reduce(.zero, +) }
        /// Everything outside the two models' predictions: the Swift around them.
        public var outsidePredictions: Duration { total - encoderPredictionTotal - decoderPredictionTotal }
        /// What no part covers, before the decoder's first step and in its loop.
        public var encodingNotInAnyPart: Duration { encoding - encodingParts.map(\.duration).reduce(.zero, +) }
        public var decodingNotInAnyStep: Duration { decoding - decoderSteps.map(\.total).reduce(.zero, +) }

        /// A part's runs added up.
        public func total(of part: EncodingPart) -> Duration {
            encodingParts.filter { $0.part == part }.map(\.duration).reduce(.zero, +)
        }
    }
}

typealias Timing = Moonshine.BatchTranscriber.Timing

/// Times a part of a transcription and marks it as an interval in Instruments (Points of Interest), under the same name.
///
/// The signpost is outside the two clock reads, so its cost isn't counted in any part; it lands in what no part covers.
/// When Instruments isn't recording, a signpost does almost nothing.
enum PartTimer {
    private static let signposter = OSSignposter(subsystem: "com.dantrejo03.MoonshineBatch", category: .pointsOfInterest)

    /// - Parameter number: which chunk or decoder step this is, from 1; shown on the interval.
    static func measure<Result>(
        _ name: StaticString, number: Int = 1, _ work: () throws -> Result
    ) rethrows -> (result: Result, duration: Duration) {
        let interval = signposter.beginInterval(name, "\(number)")
        defer { signposter.endInterval(name, interval) }
        let start = ContinuousClock.now
        let result = try work()
        return (result, ContinuousClock.now - start)
    }

    /// The whole transcription as one interval around all the others, to find each one in a recording.
    static func markTranscription<Result>(_ work: () throws -> Result) rethrows -> Result {
        let interval = signposter.beginInterval("transcription")
        defer { signposter.endInterval("transcription", interval) }
        return try work()
    }
}

/// Collects the encoding parts' durations, in the order they run.
struct EncodingPartTimer {
    private(set) var partDurations: [Timing.EncodingPartDuration] = []

    mutating func measure<Result>(
        _ part: Timing.EncodingPart, chunkNumber: Int = 1, _ work: () throws -> Result
    ) rethrows -> Result {
        let (result, duration) = try PartTimer.measure(part.name, number: chunkNumber, work)
        partDurations.append(Timing.EncodingPartDuration(part: part, duration: duration))
        return result
    }
}
