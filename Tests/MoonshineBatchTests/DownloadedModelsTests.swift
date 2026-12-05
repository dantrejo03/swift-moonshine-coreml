import CoreML
import Foundation
import Testing
@testable import MoonshineBatch

/// Checks against the real models, which aren't in the repo, end to end: they load and pass every check, the tokenizer
/// gives Hugging Face's text, and every clip transcribes to exactly Hugging Face's tokens. They run once
/// scripts/download_models.sh has put the batch models in Models/batch, and are skipped until then.
@Suite(.enabled(
    if: FileManager.default.fileExists(atPath: RepositoryPaths.downloadedModels.path),
    "needs the models: run scripts/download_models.sh batch"))
struct DownloadedModelsTests {
    /// Compiled once per test run and shared, since compiling both takes seconds.
    static let compiledModelsDirectory = Task { try await compileDownloadedModels() }

    @Test func downloadedModelsPassEveryLoadCheck() async throws {
        _ = try await Moonshine.BatchTranscriber(modelsDirectory: Self.compiledModelsDirectory.value)
    }

    /// The interface check on a real model that isn't the one expected: the text decoder checked as the audio encoder.
    @Test func aModelWithAnotherInterfaceIsRefusedNamingTheDifferences() async throws {
        let textDecoder = try MLModel(contentsOf: ModelsDirectory.compiledModelURL(
            named: ModelsDirectory.textDecoderName, in: await Self.compiledModelsDirectory.value))
        let error = #expect(throws: Moonshine.Error.self) {
            try textDecoder.verifyInterface(AudioEncoder.expectedFeatures, modelName: "TextDecoder")
        }
        let description = try #require(error?.description)
        #expect(description.contains("Expected but missing: [") && description.contains("input key_mask [1, 272, 1, 1] float16"))
        #expect(description.contains("present but not expected: [") && description.contains("state self_attention_keys"))
    }

    @Test func tokenizerGivesHuggingFacesText() throws {
        let tokenizer = Moonshine.Tokenizer(tokens: try loadTokenTable(
            from: RepositoryPaths.downloadedTokenizer, vocabularySize: ModelShape.vocabularySize, isCompiledTokensFile: false))
        for clip in try BenchmarkClip.loadAll() {
            #expect(try tokenizer.text(fromTokenIDs: clip.huggingFaceTokenIDs) == clip.huggingFaceTranscript, "\(clip.utteranceID)")
        }
    }

    /// The committed tokens.bin, compiled from tokenizer.json, decodes as tokenizer.json does: catches a stale tokens.bin.
    @Test func tokensBinGivesHuggingFacesText() throws {
        let tokenizer = Moonshine.Tokenizer(tokens: try loadTokenTable(
            from: RepositoryPaths.committedTokensBin, vocabularySize: ModelShape.vocabularySize, isCompiledTokensFile: true))
        for clip in try BenchmarkClip.loadAll() {
            #expect(try tokenizer.text(fromTokenIDs: clip.huggingFaceTokenIDs) == clip.huggingFaceTranscript, "\(clip.utteranceID)")
        }
    }

    /// Every clip through one transcriber, shortest to longest and then again, as an app would run them: what a longer
    /// clip leaves behind must change nothing.
    @Test func everyClipTranscribesToHuggingFacesTokens() async throws {
        let transcriber = try await Moonshine.BatchTranscriber(modelsDirectory: Self.compiledModelsDirectory.value)
        let clips = try BenchmarkClip.loadTranscribable()
        #expect(clips.count == 5)
        for pass in 1 ... 2 {
            for clip in clips {
                let samples = try clip.loadSamples()
                #expect(samples.count == clip.sampleCount, "\(clip.utteranceID)")
                let tokenIDs = try await transcriber.transcribeToTokenIDs(samples).tokenIDs
                let firstDifference = describeFirstDifference(
                    between: tokenIDs, and: clip.huggingFaceTokenIDs, tokenizer: transcriber.tokenizer)
                #expect(firstDifference == nil, "\(clip.utteranceID), pass \(pass): \(firstDifference ?? "")")
                #expect(try await transcriber.transcribe(samples) == clip.huggingFaceTranscript, "\(clip.utteranceID)")
            }
        }
    }

    /// Every part is counted once: one encoder prediction per chunk, one decoder step per token after the start token,
    /// and the parts never add up to more than the whole.
    @Test func timingCoversEachPartOnce() async throws {
        let transcriber = try await Moonshine.BatchTranscriber(modelsDirectory: Self.compiledModelsDirectory.value)
        for clip in try BenchmarkClip.loadTranscribable() {
            let (tokenIDs, timing) = try await transcriber.transcribeToTokenIDs(try clip.loadSamples())
            let chunkCount = AudioEncoder.plan(realEncoderFrameCount: clip.realEncoderFrameCount).count
            #expect(timing.encodingParts.filter { $0.part == .encoderPrediction }.count == chunkCount, "\(clip.utteranceID)")
            #expect(timing.decoderSteps.count == tokenIDs.count - 1, "\(clip.utteranceID)")
            #expect(timing.encodingNotInAnyPart >= .zero, "\(clip.utteranceID)")
            #expect(timing.decodingNotInAnyStep >= .zero, "\(clip.utteranceID)")
        }
    }

    @Test func onDeviceCheckPassesOnThisMac() async throws {
        let transcriber = try await Moonshine.BatchTranscriber(modelsDirectory: Self.compiledModelsDirectory.value)
        let result = try await transcriber.checkOnThisDevice()
        #expect(result.recordingDuration == .milliseconds(9_600))
    }

    /// Compiles each downloaded .mlpackage into <name>.mlmodelc, with the tables and the tokenizer beside them, the way
    /// Xcode lays them out in an app bundle. Always the same temporary folder, replaced each run, so runs don't pile up
    /// copies.
    static func compileDownloadedModels() async throws -> URL {
        let fileManager = FileManager.default
        let compiledModelsDirectory = fileManager.temporaryDirectory.appending(path: "MoonshineBatchTests-CompiledModels")
        try? fileManager.removeItem(at: compiledModelsDirectory)
        try fileManager.createDirectory(at: compiledModelsDirectory, withIntermediateDirectories: true)
        for name in [ModelsDirectory.audioEncoderName, ModelsDirectory.textDecoderName] {
            let compiledModelURL = try await MLModel.compileModel(
                at: RepositoryPaths.downloadedModels.appending(path: "\(name).mlpackage"))
            try fileManager.moveItem(
                at: compiledModelURL, to: ModelsDirectory.compiledModelURL(named: name, in: compiledModelsDirectory))
        }
        for fileName in DecoderTable.allCases.map(\.fileName) {
            try fileManager.copyItem(
                at: RepositoryPaths.downloadedModels.appending(path: fileName),
                to: compiledModelsDirectory.appending(path: fileName))
        }
        try fileManager.copyItem(
            at: RepositoryPaths.downloadedTokenizer,
            to: compiledModelsDirectory.appending(path: ModelsDirectory.tokenizerFileName))
        return compiledModelsDirectory
    }
}
