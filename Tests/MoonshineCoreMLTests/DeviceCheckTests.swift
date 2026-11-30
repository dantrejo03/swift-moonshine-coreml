import Testing
@testable import MoonshineCoreML

/// The on-device check's data, without the models. DownloadedModelsTests runs the check itself.
struct DeviceCheckTests {
    @Test func referenceTokensAreHuggingFaces() throws {
        let clip = try #require(try BenchmarkClip.loadAll().first { $0.audioFileName == DeviceCheck.recordingFileName })
        #expect(DeviceCheck.referenceTokenIDs == clip.huggingFaceTokenIDs)
    }

    /// What the check loads from the package's resources is the whole clip the reference tokens are for.
    @Test func bundledRecordingIsTheWholeClip() throws {
        let clip = try #require(try BenchmarkClip.loadAll().first { $0.audioFileName == DeviceCheck.recordingFileName })
        #expect(try loadFloat32Samples(at: DeviceCheck.recordingURL()).count == clip.sampleCount)
    }
}
