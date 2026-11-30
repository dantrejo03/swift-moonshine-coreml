import Foundation
@testable import MoonshineCoreML

/// One clip of Fixtures/clips.json: LibriSpeech audio and what Hugging Face's original model makes of it.
struct BenchmarkClip: Decodable {
    let utteranceID: String
    let audioFileName: String
    let sampleCount: Int
    let realEncoderFrameCount: Int
    /// generate()'s output, from the start token to the end token.
    let huggingFaceTokenIDs: [Int]
    /// tokenizer.decode(huggingFaceTokenIDs, skip_special_tokens=True).
    let huggingFaceTranscript: String

    enum CodingKeys: String, CodingKey {
        case utteranceID = "utterance_id"
        case audioFileName = "audio_file_name"
        case sampleCount = "sample_count"
        case realEncoderFrameCount = "real_encoder_frame_count"
        case huggingFaceTokenIDs = "hugging_face_token_ids"
        case huggingFaceTranscript = "hugging_face_transcript"
    }

    /// Every clip in clips.json, shortest first. The one over 15 s has no audio here: the transcriber can't take it.
    static func loadAll() throws -> [BenchmarkClip] {
        struct ClipList: Decodable { let clips: [BenchmarkClip] }
        let data = try Data(contentsOf: RepositoryPaths.fixtures.appending(path: "clips.json"))
        return try JSONDecoder().decode(ClipList.self, from: data).clips.sorted { $0.sampleCount < $1.sampleCount }
    }

    /// The clips the transcriber takes, shortest first.
    static func loadTranscribable() throws -> [BenchmarkClip] {
        try loadAll().filter { $0.sampleCount <= ModelShape.maximumSampleCount }
    }

    func loadSamples() throws -> [Float] {
        try loadFloat32Samples(at: RepositoryPaths.clipAudio(named: audioFileName))
    }
}
