import Foundation
import Testing
@testable import MoonshineBatch

struct BatchTranscriberTests {
    @Test func missingModelsSayWhereToGetThem() async throws {
        let error = await #expect(throws: Moonshine.Error.self) {
            try await Moonshine.BatchTranscriber(modelsDirectory: URL(filePath: "/nonexistent"))
        }
        #expect(error?.description.contains(Moonshine.modelsDownloadInstructionsURL) == true)
        #expect(error?.description.contains("AudioEncoder.mlmodelc, TextDecoder.mlmodelc, audio_positions.f32") == true)
    }

    @Test func downloadInstructionsLinkToTheReadmesModelsSection() throws {
        #expect(Moonshine.modelsDownloadInstructionsURL.hasSuffix("#models"))
        let readme = try String(contentsOf: RepositoryPaths.root.appending(path: "README.md"), encoding: .utf8)
        #expect(readme.contains("\n## Models\n"))
    }

    /// Models/batch as downloaded holds .mlpackage files, which the transcriber can't load.
    @Test(.enabled(if: FileManager.default.fileExists(atPath: RepositoryPaths.downloadedModels.path)))
    func uncompiledModelsSayToCompileThem() async throws {
        let error = await #expect(throws: Moonshine.Error.self) {
            try await Moonshine.BatchTranscriber(modelsDirectory: RepositoryPaths.downloadedModels)
        }
        #expect(error?.description.contains("AudioEncoder.mlpackage and TextDecoder.mlpackage") == true)
    }

    @Test func emptyAudioIsAnError() {
        #expect(throws: Moonshine.Error.self) { try Moonshine.BatchTranscriber.checkRecordingLength(sampleCount: 0) }
    }

    @Test func audioOver15SecondsIsAnError() throws {
        try Moonshine.BatchTranscriber.checkRecordingLength(sampleCount: 240_000)
        let error = #expect(throws: Moonshine.Error.self) {
            try Moonshine.BatchTranscriber.checkRecordingLength(sampleCount: 240_001)
        }
        #expect(error?.description.contains("Split it") == true)
    }
}
