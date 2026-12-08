import Foundation
import Testing
@testable import MoonshineCore

/// The tokenizer on a small hand-written tokenizer.json with the real one's structure. The expected texts are what
/// Hugging Face's tokenizer.decode(ids, skip_special_tokens=True) gives for the same pieces in the real tokenizer.
/// DownloadedModelsTests checks the real tokenizer against Hugging Face's transcripts.
struct TokenizerTests {
    static let moonshineDecoderChain = #"""
        {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]}
        """#

    static func tokenizerFile(decoderChain: String = moonshineDecoderChain) -> Data {
        Data(#"""
            {
                "added_tokens": [
                    {"id": 0, "content": "<unk>", "special": true},
                    {"id": 1, "content": "<s>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 13, "content": "<<ST_0>>", "special": true}
                ],
                "model": {
                    "type": "BPE", "byte_fallback": true,
                    "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "<0x20>": 3, "<0x80>": 4, "<0x99>": 5, "<0xE2>": 6,
                              "▁don": 7, "t": 8, "▁": 9, ".": 10, "▁a": 11, "▁hi": 12, "\u03af": 14, "\u1f77": 15}
                },
                "decoder": \#(decoderChain)
            }
            """#.utf8)
    }

    static func makeTokenizer() throws -> Moonshine.Tokenizer {
        Moonshine.Tokenizer(tokens: try loadTokenTable(fromTokenizerFileData: tokenizerFile(), vocabularySize: 16))
    }

    @Test(arguments: [
        // Specials dropped; <0xE2><0x80><0x99> is ’; a lone <0xE2> is U+FFFD; one leading space stripped.
        ([1, 7, 6, 4, 5, 8, 9, 10, 6, 11, 2, 13], "don’t .\u{FFFD} a"),
        // Only one leading space is stripped, whether it came from ▁ or from a byte.
        ([9, 12], " hi"),
        ([3, 12], " hi"),
        // A run of bytes that isn't valid UTF-8 as a whole becomes one U+FFFD per byte, the valid ’ in it included.
        ([6, 6, 4, 5], "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"),
        ([1, 2], ""),
    ])
    func decodesAsHuggingFaceDoes(example: (tokenIDs: [Int], expectedText: String)) throws {
        #expect(try Self.makeTokenizer().text(fromTokenIDs: example.tokenIDs) == example.expectedText)
    }

    /// ί with tonos and with oxia are canonically equivalent, so Swift's == can't tell them apart: compare scalars.
    @Test func canonicallyEquivalentPiecesStayDistinct() throws {
        let tokenizer = try Self.makeTokenizer()
        #expect(try tokenizer.text(fromTokenIDs: [14]).unicodeScalars.map(\.value) == [0x03AF])
        #expect(try tokenizer.text(fromTokenIDs: [15]).unicodeScalars.map(\.value) == [0x1F77])
    }

    @Test func tokenOutsideTheVocabularyIsAnError() throws {
        let tokenizer = try Self.makeTokenizer()
        #expect(throws: Moonshine.Error.self) { try tokenizer.text(fromTokenIDs: [16]) }
    }

    @Test func anotherDecoderChainIsAnError() {
        let withoutStrip = #"{"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]}"#
        let error = #expect(throws: Moonshine.Error.self) {
            try loadTokenTable(fromTokenizerFileData: Self.tokenizerFile(decoderChain: withoutStrip), vocabularySize: 16)
        }
        #expect(error?.description.contains("decoder chain") == true)
    }

    @Test func aVocabularyThatDoesntCoverTheModelsIsAnError() {
        let error = #expect(throws: Moonshine.Error.self) {
            try loadTokenTable(fromTokenizerFileData: Self.tokenizerFile(), vocabularySize: 17)
        }
        #expect(error?.description.contains("no text for 1 of the model's 17 token ids, starting with 16") == true)
    }
}
