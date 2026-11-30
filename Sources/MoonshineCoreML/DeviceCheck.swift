import Foundation

extension Moonshine {
    /// A passed on-device check (`Transcriber.checkOnThisDevice()`): how long the recording was and how fast it ran.
    public struct DeviceCheckResult: Sendable {
        /// The test recording's length.
        public let recordingDuration: Duration
        /// How long transcribing it took.
        public let checkDuration: Duration

        /// Seconds of work per second of audio: below 1 is faster than real time.
        public var realTimeFactor: Double { checkDuration / recordingDuration }
    }
}

extension Moonshine.Transcriber {
    /// Transcribes a 9.6 s test recording that ships with the package and checks that the tokens are exactly the ones
    /// Hugging Face's original model gives for it. Throws, naming the first difference, if they aren't.
    ///
    /// Core ML can compute wrong numbers on a particular device without any error: a model that's correct on a Mac can
    /// turn speech into something else on a watch. The checks at load can't see that; only running the models can. Run
    /// this once per device model, OS version and package version before trusting the transcripts, and remember a
    /// pass. In the benchmark, transcribing this recording took 354 ms on an Apple Watch Series 9.
    public func checkOnThisDevice() throws -> Moonshine.DeviceCheckResult {
        let samples = try loadFloat32Samples(at: DeviceCheck.recordingURL())
        let clock = ContinuousClock()
        let checkStart = clock.now
        let tokenIDs = try transcribeToTokenIDs(samples)
        let checkDuration = checkStart.duration(to: clock.now)

        if let firstDifference = describeFirstDifference(
            between: tokenIDs, and: DeviceCheck.referenceTokenIDs, tokenizer: tokenizer
        ) {
            throw Moonshine.Error(
                "This device transcribes the check recording differently from the original model: \(firstDifference). "
                    + "Core ML computes the models differently here, so transcripts on this device can't be trusted.")
        }
        return Moonshine.DeviceCheckResult(
            recordingDuration: .milliseconds(samples.count * 1000 / ModelShape.sampleRateHz),
            checkDuration: checkDuration)
    }
}

/// The on-device check's recording and the tokens the models must produce for it.
enum DeviceCheck {
    /// LibriSpeech test-clean 7729-102255-0028: 9.6 s, raw little-endian float32, 16 kHz mono.
    static let recordingFileName = "7729-102255-0028.f32"

    /// Hugging Face's generate() on the original PyTorch model for the whole recording: "Private persons who at least
    /// the Free State Hotel vainly besought the various authorities to present the destruction of their property." The
    /// tests check these against Tests/MoonshineCoreMLTests/Fixtures/clips.json.
    static let referenceTokenIDs = [
        1, 12230, 12407, 1058, 472, 3203, 278, 12362, 4306, 16923, 15722, 368, 3008, 1774, 278, 5164, 21142, 304, 2198,
        278, 22104, 310, 1009, 2875, 29889, 2,
    ]

    static func recordingURL() throws -> URL {
        guard let url = Bundle.module.url(forResource: recordingFileName, withExtension: nil) else {
            throw Moonshine.Error("\(recordingFileName) is missing from the package's resources")
        }
        return url
    }
}

/// Raw little-endian float32 samples, the format the test recordings are exported in.
func loadFloat32Samples(at url: URL) throws -> [Float] {
    let data = try Data(contentsOf: url)
    guard data.count % MemoryLayout<Float>.stride == 0 else {
        throw Moonshine.Error("\(url.lastPathComponent) has \(data.count) bytes, which isn't whole float32 samples")
    }
    return [Float](unsafeUninitializedCapacity: data.count / MemoryLayout<Float>.stride) { buffer, initializedCount in
        initializedCount = data.copyBytes(to: buffer) / MemoryLayout<Float>.stride
    }
}

/// nil when the token ids are identical; otherwise where they first differ, with each side's token and its text.
func describeFirstDifference(between tokenIDs: [Int], and referenceTokenIDs: [Int], tokenizer: Tokenizer) -> String? {
    guard tokenIDs != referenceTokenIDs else { return nil }
    let position = zip(tokenIDs, referenceTokenIDs).enumerated().first { $0.element.0 != $0.element.1 }?.offset
        ?? min(tokenIDs.count, referenceTokenIDs.count)
    func describeToken(at position: Int, of tokenIDs: [Int]) -> String {
        guard position < tokenIDs.count else { return "(none: the decode had stopped)" }
        return "\(tokenIDs[position]) \((try? tokenizer.text(forTokenIDs: [tokenIDs[position]])).debugDescription)"
    }
    return "first difference at position \(position) of \(tokenIDs.count) tokens (reference \(referenceTokenIDs.count)): "
        + "this run \(describeToken(at: position, of: tokenIDs)), reference \(describeToken(at: position, of: referenceTokenIDs))"
}
