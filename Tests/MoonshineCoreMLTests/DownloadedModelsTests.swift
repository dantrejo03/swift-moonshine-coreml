import CoreML
import Foundation
import Testing
@testable import MoonshineCoreML

/// Checks against the real models, which aren't in the repo, end to end: they load and pass every check, the tokenizer
/// gives Hugging Face's text, and every clip transcribes to exactly Hugging Face's tokens. They run once
/// scripts/download_models.sh has put the models in Models/, and are skipped until then.
@Suite(.enabled(
    if: FileManager.default.fileExists(atPath: RepositoryPaths.downloadedModels.path),
    "needs the models: run scripts/download_models.sh"))
struct DownloadedModelsTests {
    /// Compiled once per test run and shared, since compiling both takes seconds.
    static let compiledModelsDirectory = Task { try await compileDownloadedModels() }

    @Test func downloadedModelsPassEveryLoadCheck() async throws {
        _ = try await Moonshine.Transcriber(modelsDirectory: Self.compiledModelsDirectory.value)
    }

    @Test func tokenizerGivesHuggingFacesText() throws {
        let tokenizer = try Tokenizer(
            contentsOf: RepositoryPaths.downloadedModels.appending(path: ModelsDirectory.tokenizerFileName))
        for clip in try BenchmarkClip.loadAll() {
            #expect(try tokenizer.text(forTokenIDs: clip.huggingFaceTokenIDs) == clip.huggingFaceTranscript, "\(clip.utteranceID)")
        }
    }

    /// Every clip through one transcriber, shortest to longest and then again, as an app would run them: what a longer
    /// clip leaves behind must change nothing.
    @Test func everyClipTranscribesToHuggingFacesTokens() async throws {
        let transcriber = try await Moonshine.Transcriber(modelsDirectory: Self.compiledModelsDirectory.value)
        let clips = try BenchmarkClip.loadTranscribable()
        #expect(clips.count == 5)
        for pass in 1 ... 2 {
            for clip in clips {
                let samples = try clip.loadSamples()
                #expect(samples.count == clip.sampleCount, "\(clip.utteranceID)")
                let tokenIDs = try await transcriber.transcribeToTokenIDs(samples)
                let firstDifference = describeFirstDifference(
                    between: tokenIDs, and: clip.huggingFaceTokenIDs, tokenizer: transcriber.tokenizer)
                #expect(firstDifference == nil, "\(clip.utteranceID), pass \(pass): \(firstDifference ?? "")")
                #expect(try await transcriber.transcribe(samples) == clip.huggingFaceTranscript, "\(clip.utteranceID)")
            }
        }
    }

    @Test func onDeviceCheckPassesOnThisMac() async throws {
        let transcriber = try await Moonshine.Transcriber(modelsDirectory: Self.compiledModelsDirectory.value)
        let result = try await transcriber.checkOnThisDevice()
        #expect(result.recordingDuration == .milliseconds(9_600))
    }

    /// Compiles each downloaded .mlpackage into <name>.mlmodelc, with the tables and the tokenizer beside them, the way
    /// Xcode lays them out in an app bundle. Always the same temporary folder, replaced each run, so runs don't pile up
    /// copies.
    static func compileDownloadedModels() async throws -> URL {
        let fileManager = FileManager.default
        let compiledModelsDirectory = fileManager.temporaryDirectory.appending(path: "MoonshineCoreMLTests-CompiledModels")
        try? fileManager.removeItem(at: compiledModelsDirectory)
        try fileManager.createDirectory(at: compiledModelsDirectory, withIntermediateDirectories: true)
        for name in [ModelsDirectory.audioEncoderName, ModelsDirectory.textDecoderName] {
            let compiledModelURL = try await MLModel.compileModel(
                at: RepositoryPaths.downloadedModels.appending(path: "\(name).mlpackage"))
            try fileManager.moveItem(
                at: compiledModelURL, to: ModelsDirectory.compiledModelURL(named: name, in: compiledModelsDirectory))
        }
        for fileName in DecoderTable.allCases.map(\.fileName) + [ModelsDirectory.tokenizerFileName] {
            try fileManager.copyItem(
                at: RepositoryPaths.downloadedModels.appending(path: fileName),
                to: compiledModelsDirectory.appending(path: fileName))
        }
        return compiledModelsDirectory
    }
}
